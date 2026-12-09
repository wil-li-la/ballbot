import os
import json
import time
import math
import logging
from pathlib import Path
from adafruit_servokit import ServoKit


# =============================
# Paths / Config
# =============================

def _repo_root() -> Path:
    # controller.py is in src/ballbot/runtime/
    return Path(__file__).resolve().parents[3]

def _cfg_path(env_key: str, default_rel: str) -> Path:
    return Path(os.getenv(env_key, str(_repo_root() / default_rel)))

CAL_PATH = _cfg_path("BALLBOT_CAL", "config/calibration.json")


# =============================
# Calibration
# =============================

SERVO_RANGE_DEG = 180


def default_calibration() -> dict:
    """Defaults are SIM-ONLY. HW mode must use a real file."""
    return {
        "s1": {"neutral": 36.0, "gain": 1.0, "offset": 0.0, "zero": 0.0, "min": 6.67, "max": 66.67},
        "s2": {"neutral": 36.0, "gain": 1.0, "offset": 0.0, "zero": 0.0, "min": 6.67, "max": 66.67},
        "s3": {"neutral": 36.0, "gain": 1.0, "offset": 0.0, "zero": 0.0, "min": 6.67, "max": 66.67},
    }

def load_calibration(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"Calibration file not found: {p}")
    try:
        return json.loads(p.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to parse calibration file {p}: {e}")

BACKLASH_EPS = 0.2     # deg the command must come back before the take-up changes side

def _ensure_fields(cal: dict) -> dict:
    """Ensure required keys exist and coerce numeric types."""
    for s in ("s1", "s2", "s3"):
        cal.setdefault(s, {})
        c = cal[s]
        c.setdefault("neutral", 36.0)
        c.setdefault("gain", 1.0)
        c.setdefault("offset", 0.0)
        c.setdefault("zero", 0.0)
        c.setdefault("min", 0.0)
        c.setdefault("max", 180.0)
        c.setdefault("backlash", 0.0)

        # Coerce types
        for k in ("neutral", "gain", "offset", "zero", "min", "max", "backlash"):
            c[k] = float(c.get(k, 0.0))
    return cal

def apply_cal(angle_cmd: float, cal: dict) -> float:
    """
    angle_cmd: angle from kinematics (MODEL space)
    cal: per-servo calibration dict

    Mapping:
      servo = neutral + gain * (model - zero) + offset
    """
    neutral = float(cal.get("neutral", 36.0))
    gain = float(cal.get("gain", 1.0))
    offset = float(cal.get("offset", 0.0))
    amin = float(cal.get("min", 0.0))
    amax = float(cal.get("max", 180.0))
    zero = float(cal.get("zero", 0.0))

    a = neutral + gain * (angle_cmd - zero) + offset
    if a < amin: a = amin
    if a > amax: a = amax
    return a

def servo_home(cal: dict) -> float:
    """
    A safe-ish servo-space home used for explicit HOME commands (not required on ARM).
    Uses neutral+offset and clamps.
    """
    neutral = float(cal.get("neutral", 36.0))
    offset = float(cal.get("offset", 0.0))
    amin = float(cal.get("min", 0.0))
    amax = float(cal.get("max", 180.0))
    a = neutral + offset
    return max(amin, min(amax, a))


# =============================
# Controller
# =============================

class RobotController:
    def __init__(self, model, calibration_file=None):
        self.robot = model

        # Logging (HMI should capture stdout/stderr; logging still helps)
        self.log = logging.getLogger("ballbot.controller")

        # Hardware enable
        self.hw_enabled = os.getenv("BALLBOT_HW", "1") == "1"
        self.armed = False

        # Setup hardware (if enabled)
        self.kit = None
        self.s1 = self.s2 = self.s3 = None
        if self.hw_enabled:
            self.kit = ServoKit(channels=16)
            self.s1 = self.kit.servo[13]
            # s2 = the leg the comments and docs call "ch15". Since 2026-12-08 it is plugged into board
            # output 11: output 15 stopped driving it (its PWM register still followed the commands, the leg
            # did not move; the same servo on output 11 moved the ring 10 px on a 5 deg wiggle).
            self.s2 = self.kit.servo[11]
            self.s3 = self.kit.servo[14]
            for s in (self.s1, self.s2, self.s3):
                # MG995: 180 deg over 500-2500 us. (Until 2026-12-07 this said 270, so every servo turned
                # 2/3 of the commanded angle; calibration.json and pid.json were rescaled with the fix.)
                s.actuation_range = SERVO_RANGE_DEG
                s.set_pulse_width_range(500, 2500)

        # Extra per-servo model-angle offsets (deg) on top of calibration.json, e.g. levelling at another height
        self.extra_offsets = (0.0, 0.0, 0.0)
        self._lash = {}                      # per servo: see _take_up
        # How a leg's lost motion is taken out of the command: "take_up" = half the leg's "backlash" added
        # in the direction of motion (_take_up; what balance and circle were tuned with), "model" = the
        # inverse of the measured hysteresis (_invert; calibration.json "lost_motion"), None = raw angles
        self.lash_mode = "take_up"
        self._plays = {}                     # per servo: see _invert
        self.last_servo = None

        # Debug / bookkeeping
        self.debug = False
        self._last_cmd = None
        self._last_print_t = 0.0

        # Select calibration source
        cal_mode = os.getenv("BALLBOT_CAL_MODE", "").strip().lower()

        if calibration_file is None:
            calibration_file = "default" if cal_mode in ("default", "none") else CAL_PATH

        if isinstance(calibration_file, str) and calibration_file.strip().lower() in ("default", "none"):
            self.calibration_file = "<defaults>"
            if self.hw_enabled:
                # Hard fail: never allow guessed calibration on real hardware
                raise RuntimeError("Refusing to run with default calibration while BALLBOT_HW=1")
            self.cal = _ensure_fields(default_calibration())
        else:
            self.calibration_file = str(calibration_file)
            self.cal = _ensure_fields(load_calibration(self.calibration_file))
        # PWM frame rate: how often a servo is told its position. 50 Hz is the standard; 100 Hz halves the
        # wait for the next pulse and holds stiffer, and an analog MG995 runs warmer (user's go-ahead
        # 2026-12-08).
        self.pwm_hz = int(os.getenv("BALLBOT_PWM_HZ") or self.cal.get("pwm_hz", 50))
        if self.kit is not None:
            self.kit._pca.frequency = self.pwm_hz
            for s in (self.s1, self.s2, self.s3):
                # the library turns the pulse range into duty cycles once, at the frame rate of that
                # moment: without this the pulses keep their old duty and come out half as long at 100 Hz
                # (2026-12-08: that drove the legs past their range and one came off)
                s.set_pulse_width_range(500, 2500)
        self._pulse_checks = 5
        print(f"[SERVO] PWM {self.pwm_hz} Hz", flush=True)

        # Basic print for visibility (HMI may not show; logs should capture)
        print(
            f"RobotController ready. HW={'ON' if self.hw_enabled else 'OFF'} "
            f"Calibration={self.calibration_file}",
            flush=True,
        )
        print(
            f"[CAL] neutrals: "
            f"s1={self.cal['s1'].get('neutral')} "
            f"s2={self.cal['s2'].get('neutral')} "
            f"s3={self.cal['s3'].get('neutral')}",
            flush=True,
        )

    # -----------------------------
    # Servo lifecycle
    # -----------------------------
    def arm(self):
        """
        Arm should NOT move the robot. It simply enables motion commands.
        Make HOME an explicit user action (or ramp-to-home elsewhere).
        """
        if self.armed:
            return
        self.armed = True
        print("Servos armed (no motion)", flush=True)

    def disarm(self, go_home: bool = False):
        if not self.armed:
            return
        print("Disarming servos", flush=True)
        try:
            if self.hw_enabled and go_home:
                # Explicit HOME on disarm if requested (clamped)
                h1 = servo_home(self.cal["s1"])
                h2 = servo_home(self.cal["s2"])
                h3 = servo_home(self.cal["s3"])
                self._force_servo_angles(h1, h2, h3)
                time.sleep(0.25)

            if self.hw_enabled:
                for s in (self.s1, self.s2, self.s3):
                    s.angle = None
        except Exception as e:
            print("Disarm error:", e, flush=True)
        self.armed = False

    # Optional explicit HOME action (safe-ish)
    def home_servos(self, hold_s: float = 0.25):
        if not self.armed or not self.hw_enabled:
            return
        h1 = servo_home(self.cal["s1"])
        h2 = servo_home(self.cal["s2"])
        h3 = servo_home(self.cal["s3"])
        self._force_servo_angles(h1, h2, h3)
        time.sleep(hold_s)

    # -----------------------------
    # Low-level setters
    # -----------------------------
    def _force_angles(self, a1, a2, a3):
        """Input is MODEL space angles."""
        if not self.hw_enabled:
            return

        fix = {"take_up": self._take_up, "model": self._invert}.get(self.lash_mode)
        if fix is not None:
            a1, a2, a3 = (fix(n, a) for n, a in (("s1", a1), ("s2", a2), ("s3", a3)))
        cal = self.cal
        if getattr(self, "open_clamps", False):     # jog: the servo's whole range, to find the real end stops
            cal = {n: {**self.cal[n], "min": 0.0, "max": float(SERVO_RANGE_DEG)} for n in ("s1", "s2", "s3")}
        c1 = apply_cal(a1, cal["s1"])
        c2 = apply_cal(a2, cal["s2"])
        c3 = apply_cal(a3, cal["s3"])

        self.s1.angle = c1
        self.s2.angle = c2
        self.s3.angle = c3
        self.last_servo = (c1, c2, c3)        # what was sent, deg (the servos give no feedback)
        if getattr(self, "_pulse_checks", 0) > 0:
            # read back what the board will really send, for the first commands of a run: the pulse must be
            # 500 us + angle * 2000 / 180, whatever the frame rate
            self._pulse_checks -= 1
            for name, s, c in (("s1", self.s1, c1), ("s2", self.s2, c2), ("s3", self.s3, c3)):
                got = s._pwm_out.duty_cycle / 65535.0 / self.kit._pca.frequency * 1e6
                want = 500.0 + c * 2000.0 / SERVO_RANGE_DEG
                if abs(got - want) > 40.0:
                    self.s1.angle = self.s2.angle = self.s3.angle = None      # stop driving the servos
                    self.armed = False
                    raise RuntimeError(f"servo {name}: pulse read back {got:.0f} us, commanded {want:.0f} us "
                                       f"(PWM {self.kit._pca.frequency:.1f} Hz). Servos released.")
            if self._pulse_checks == 0:
                print(f"[SERVO] pulses read back as commanded at {self.kit._pca.frequency:.1f} Hz", flush=True)

        if self.debug:
            now = time.time()
            cmd = (round(c1, 3), round(c2, 3), round(c3, 3))
            if cmd != self._last_cmd and (now - self._last_print_t) > 0.2:
                print(f"CMD servo: {cmd[0]:.3f}, {cmd[1]:.3f}, {cmd[2]:.3f}", flush=True)
                self._last_cmd = cmd
                self._last_print_t = now

    def _take_up(self, name, a):
        """Lost motion of one leg, taken up in the command. calibration.json "backlash" (deg) = how far that
        servo's command must turn back before the leg follows (measured with the camera, tools/legsweep.py:
        leg s2 ignored the first ~3 deg after every reversal, so one commanded angle left the plate in two
        attitudes ~3 deg apart). The command leads by half of it in the direction it is moving; the
        direction flips only after the command has come back BACKLASH_EPS deg, so noise does not toggle it."""
        w = self.cal[name].get("backlash", 0.0)
        if not w:
            return a
        st = self._lash.setdefault(name, [a, 0.0])           # [command at the last turn or so far, direction]
        if a > st[0] + (BACKLASH_EPS if st[1] < 0 else 0.0):
            st[0], st[1] = a, 1.0
        elif a < st[0] - (BACKLASH_EPS if st[1] > 0 else 0.0):
            st[0], st[1] = a, -1.0
        return a + st[1] * w / 2.0

    def _invert(self, name, a):
        """The command that makes the leg act as if it had turned to a, by the measured hysteresis.

        Measured 2026-12-08 (act test, all legs swept together, plate height from the ring): after a
        reversal the plate does not follow at once and not all at once either; it picks the motion up
        gradually over the next ~4-20 deg, so the loop between the rising and the falling branch is
        lens-shaped and a small reversal loses less than a large one. That is a sum of plays ("lost_motion":
        half-widths r deg and weights w): each play's output z follows the command only once the command
        is r away from it, and the leg's effective angle is the weighted mean of the z. This returns the
        nearest command whose effective angle is a, and commits the plays to it. A request closer than
        BACKLASH_EPS to the present effective angle changes nothing, so noise does not swing the command
        through the dead zone."""
        m = self.cal[name].get("lost_motion") or self.cal.get("lost_motion")    # the leg's own fit, else the common one
        if not m:
            return self._take_up(name, a)
        r, w = m["r"], m["w"]
        tot = sum(w)
        st = self._plays.get(name)
        if st is None:
            st = self._plays[name] = {"z": [a] * len(r), "cmd": a}

        def eff(c):
            return sum(wi * min(max(zi, c - ri), c + ri) for wi, ri, zi in zip(w, r, st["z"])) / tot

        now = eff(st["cmd"])
        if abs(a - now) >= BACKLASH_EPS:
            span = 2.0 * max(r) + abs(a - now) + 1.0
            lo, hi = (st["cmd"], st["cmd"] + span) if a > now else (st["cmd"] - span, st["cmd"])
            for _ in range(24):                      # eff rises with the command: bisect
                mid = 0.5 * (lo + hi)
                if eff(mid) < a:
                    lo = mid
                else:
                    hi = mid
            c = hi if a > now else lo                # the end that has reached a
            st["z"] = [min(max(zi, c - ri), c + ri) for ri, zi in zip(r, st["z"])]
            st["cmd"] = c
        return st["cmd"]

    def wipe_lash(self, angles, down=24.0, ramp_s=0.8, hold_s=0.3):
        """Put the legs' lost motion in a known state: lower all three by `down` deg from the model angles
        given (slowly: a ball may be on the plate) and tell the model. More than twice the widest play, so
        whatever state the legs were left in is wiped out; without it the model starts from a guess that
        can be ~5 deg off per leg, i.e. the same command gives a plate tilted several degrees differently
        from one start to the next (2026-12-08: a ball rested at the centre at 1.2 deg of command in one
        run and 8.4 deg in the next)."""
        if not (self.armed and self.hw_enabled and (self.cal.get("lost_motion") or self.cal["s1"].get("lost_motion"))):
            return
        names = ("s1", "s2", "s3")
        steps = max(1, int(ramp_s / 0.02))
        for i in range(1, steps + 1):
            c = [a + e + down * i / steps for a, e in zip(angles, self.extra_offsets)]
            self._force_servo_angles(*(apply_cal(v, self.cal[n]) for v, n in zip(c, names)))
            time.sleep(ramp_s / steps)
        time.sleep(hold_s)
        for n, v in zip(names, c):               # every play has been dragged to the rising side
            m = self.cal[n].get("lost_motion") or self.cal["lost_motion"]
            self._plays[n] = {"z": [v - r for r in m["r"]], "cmd": v}

    def _force_servo_angles(self, s1, s2, s3):
        """Input is SERVO space angles."""
        if not self.hw_enabled:
            return
        self.s1.angle = s1
        self.s2.angle = s2
        self.s3.angle = s3

    def set_motor_angles(self, a1, a2, a3):
        if not self.armed:
            return
        e1, e2, e3 = self.extra_offsets
        self._force_angles(a1 + e1, a2 + e2, a3 + e3)
        
    def set_servo_angle_raw(self, idx: int, angle: float):
        """idx: 1..3 for s1..s3. Requires armed."""
        if not self.armed or not self.hw_enabled:
            return
        if idx == 1:
            self.s1.angle = angle
        elif idx == 2:
            self.s2.angle = angle
        elif idx == 3:
            self.s3.angle = angle


    # -----------------------------
    # Motion commands
    # -----------------------------
    def Goto_N_time_spherical(self, theta, phi, h):
        if not self.armed:
            return
        self.robot.solve_inverse_kinematics_spherical(theta, phi, h)
        angles = [
            math.degrees(math.pi * 0.5 - self.robot.theta1),
            math.degrees(math.pi * 0.5 - self.robot.theta2),
            math.degrees(math.pi * 0.5 - self.robot.theta3),
        ]
        self.set_motor_angles(*angles)

    def Goto_time_spherical(self, theta, phi, h, t=0.5):
        if not self.armed:
            return
        self.robot.solve_inverse_kinematics_spherical(theta, phi, h)
        angles = [
            math.degrees(math.pi * 0.5 - self.robot.theta1),
            math.degrees(math.pi * 0.5 - self.robot.theta2),
            math.degrees(math.pi * 0.5 - self.robot.theta3),
        ]
        self.interpolate_time(angles, duration=t)

    def interpolate_time(self, target_angles, duration=0.3):
        if not self.armed:
            return
        if not self.hw_enabled:
            return

        current = [self.s1.angle or 0.0, self.s2.angle or 0.0, self.s3.angle or 0.0]
        steps = max(1, int(duration / 0.01))
        for i in range(steps + 1):
            u = i / steps
            angles = [c + (ta - c) * u for c, ta in zip(current, target_angles)]
            self._force_angles(*angles)
            time.sleep(duration / steps)
