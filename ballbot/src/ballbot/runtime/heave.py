"""Act test (BALLBOT_MODE=heave): the level, empty plate is moved up and down on command, with the whole
runtime running, so the dashboard shows what was sent (plate height, the three legs) next to what the
plate really did (ring radius). No ball, no PID.

config/heave.json, read again whenever it changes:
  wave      "hold"      stay at h_cm
            "triangle"  lo_cm -> hi_cm -> lo_cm at steady speed, one round trip per period_s
                        (slow, e.g. 20 s: where does the plate stop following = its real travel)
            "sine"      the same span as a sine
            "square"    jump between lo_cm and hi_cm, half a period each (step response)
  unit      "cm" (default): h_cm / lo_cm / hi_cm are plate heights and go through the kinematics.
            "deg": h_deg / lo_deg / hi_deg are the model angle sent to all three legs alike (61.9 = 8.26 cm,
            larger = lower), past the heights the kinematics solve; calibration.json still clamps each servo.
            The trace and the dashboard then show the height the model gives that angle.
  leg       unit "deg" only: 0 = all three legs follow the wave (default); 1, 2 or 3 = only that leg does,
            the other two stay at h_deg (one leg's own lost motion, read from the ring centre's shift)
  lash      how the legs' lost motion is taken out of the command (controller.py): "model" = inverse of
            the measured hysteresis (default), "take_up" = the fixed take-up balance and circle use,
            "none" = raw angles, to measure the lost motion itself
  balance   true = a ball is balanced at the centre meanwhile (unit "cm" only): the wave runs only while
            the ball is seen and stands still while it is not. The tilt the controller has to hold at each
            height is how far off level the legs carry the plate there (trace: theta, phi against h).
  level     true = add the levelling the other modes add (level map, level from the ball); false = the
            bare kinematics, all three legs at the same model angle

Heights are the kinematics' plate height in cm (ring plane above the servo axes), limited to H_MIN..H_MAX:
outside it the linkage has no solution. The servo clamps in calibration.json cut in earlier for some legs.
The run starts with REF_S s at H0: the ring radius there is the dashboard's "0 mm".
"""
import json
import math
import os
import time

from .robotKinematics import RobotKinematics

H0 = 8.26                    # the height balance and circle run at, cm
H_MIN, H_MAX = 6.5, 10.0     # the linkage solves 6.496-10.03 cm
REF_S = 3.0
DEFAULTS = {"wave": "hold", "h_cm": H0, "lo_cm": 7.4, "hi_cm": 9.2, "period_s": 4.0, "level": True,
            "unit": "cm", "h_deg": 61.92, "lo_deg": 50.0, "hi_deg": 75.0, "lash": "model", "balance": False, "leg": 0,
            # jog (tools/dashboard /jog, finding the mechanism's own end stops by hand): "legs_deg" = one
            # model angle per leg, held; "clamp": False lets the servos use their whole 0-180 deg instead of
            # calibration.json's min / max
            "legs_deg": None, "clamp": True,
            # "servo": True = each leg's height is held by feedback from its sticker (runtime/stickers.py):
            # the leg's angle is corrected at servo_gain deg/s per mm that its corner is off the height asked
            "servo": False, "servo_gain": 2.0,
            # "map": True (unit "cm") = each leg's angle comes from its own measured map of corner height
            # against servo angle (config/leg_map.json, runtime/legmap.py) in place of the kinematics; "linear" =
            # that map's straight line per leg (no up / down branches). "servo" then corrects on top of it
            "map": False,
            # "drive": True = through the drive layer every mode can use (main.drive_pose: the legs' lines,
            # the same speed for every corner, sticker feedback while still); "tilt": [deg, image direction
            # of the side to lower] then holds that tilt; drive_v_max_mm_s 0 = no speed limit
            "drive": False, "tilt": None, "drive_v_max_mm_s": 0.0, "drive_feedback": True}


def _angle_table():
    """(heights cm, model angle deg of a level plate at each): the angle falls as the plate rises."""
    k, hs, ang = RobotKinematics(), [], []
    for i in range(int(round((H_MAX - H_MIN) / 0.05)) + 1):
        h = H_MIN + 0.05 * i
        k.solve_inverse_kinematics_spherical(0.0, 0.0, h)
        hs.append(h)
        ang.append(math.degrees(math.pi / 2 - k.theta1))
    return hs, ang


_HS, _ANG = _angle_table()


def angle_of(h):
    """Model angle of the level plate at height h cm; beyond the table, its end slope carried on."""
    if h <= _HS[0]:
        return _ANG[0] + (h - _HS[0]) * (_ANG[1] - _ANG[0]) / (_HS[1] - _HS[0])
    for i in range(1, len(_HS)):
        if h <= _HS[i]:
            u = (h - _HS[i - 1]) / (_HS[i] - _HS[i - 1])
            return _ANG[i - 1] + u * (_ANG[i] - _ANG[i - 1])
    return _ANG[-1] + (h - _HS[-1]) * (_ANG[-1] - _ANG[-2]) / (_HS[-1] - _HS[-2])


def height_of(a):
    """The inverse of angle_of."""
    if a >= _ANG[0]:
        return _HS[0] + (a - _ANG[0]) * (_HS[1] - _HS[0]) / (_ANG[1] - _ANG[0])
    for i in range(1, len(_ANG)):
        if a >= _ANG[i]:
            u = (a - _ANG[i - 1]) / (_ANG[i] - _ANG[i - 1])
            return _HS[i - 1] + u * (_HS[i] - _HS[i - 1])
    return _HS[-1] + (a - _ANG[-1]) * (_HS[-1] - _HS[-2]) / (_ANG[-1] - _ANG[-2])


class Heaver:
    def __init__(self, path, log=print):
        self.path, self.log = str(path), log
        self.cfg = dict(DEFAULTS)
        self._mtime = None
        self._checked = 0.0
        self.t_start = time.perf_counter()
        self.t0 = self.t_start           # start of the current wave
        self._h = H0
        self.angle = None                # unit "deg": the model angles to send to the three legs, else None
        self._h_since = self.t_start     # since when the commanded height has not changed
        self._last = self.t_start
        self.waiting = False             # balance: no ball seen, the wave stands still
        self._read()

    def _read(self):
        try:
            m = os.stat(self.path).st_mtime
        except OSError:
            return
        if m == self._mtime:
            return
        self._mtime = m
        try:
            new = {**DEFAULTS, **json.loads(open(self.path).read())}
        except ValueError as e:              # half-written file: keep the old values, read again next time
            self.log(f"[HEAVE] {self.path}: {e}")
            self._mtime = None
            return
        if new["wave"] not in ("hold", "triangle", "sine", "square"):
            self.log(f"[HEAVE] unknown wave {new['wave']!r}: holding")
            new["wave"] = "hold"
        if new["lash"] not in ("model", "take_up", "none"):
            self.log(f"[HEAVE] unknown lash {new['lash']!r}: model")
            new["lash"] = "model"
        self.cfg = new
        self.t0 = time.perf_counter()
        self.log("[HEAVE] " + json.dumps(new))

    def height(self, now, valid=True):
        if now - self._checked > 0.3:
            self._checked = now
            self._read()
        c = self.cfg
        deg = c["unit"] == "deg" and not c["balance"]
        self.waiting = bool(c["balance"]) and not valid
        if self.waiting:
            self.t0 += now - self._last          # the wave's clock stops while there is no ball
        self._last = now
        lo, hi = sorted((float(c["lo_deg"]), float(c["hi_deg"])) if deg else (float(c["lo_cm"]), float(c["hi_cm"])))
        self.angle = None
        if now - self.t_start < REF_S:
            h, deg = H0, False
        elif c["wave"] == "hold":
            h = float(c["h_deg"] if deg else c["h_cm"])
        else:
            u = ((now - self.t0) / max(float(c["period_s"]), 0.05)) % 1.0      # the wave starts at lo
            if c["wave"] == "square":
                k = 0.0 if u < 0.5 else 1.0
            elif c["wave"] == "triangle":
                k = 2.0 * u if u < 0.5 else 2.0 * (1.0 - u)
            else:
                k = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
            h = lo + k * (hi - lo)
        if deg:
            a, leg = min(max(h, 0.0), 130.0), int(c["leg"])
            self.angle = [a if leg in (0, k + 1) else float(c["h_deg"]) for k in range(3)]
            if c["legs_deg"] and c["wave"] == "hold" and now - self.t_start >= REF_S:
                self.angle = [min(max(float(v), -60.0), 240.0) for v in c["legs_deg"]]
                a = sum(self.angle) / 3.0
            h = height_of(a)
        else:
            h = min(max(h, H_MIN), H_MAX)
        if h != self._h:
            self._h, self._h_since = h, now
        return h

    def at_ref(self, now):
        """The plate has been commanded to H0 long enough to have arrived: its ring radius is the reference."""
        return self._h == H0 and now - self._h_since > 1.0
