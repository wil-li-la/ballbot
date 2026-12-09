# runtime/main.py (rewrite: fixed imports, correct init order, PID JSON only, live debug toggles)

import math
from collections import deque
import threading
import time
import cv2
import signal
import numpy as np
import os
import json
import pickle
from pathlib import Path
from dataclasses import dataclass

from .camera import Camera
from .controller import RobotController, apply_cal
from .robotKinematics import RobotKinematics
from .kick import Kicker, watch as watch_kick
from .bounce import Bouncer, watch as watch_bounce
from .heave import Heaver, H0 as HEAVE_H0, angle_of as heave_angle_of, height_of as heave_height_of
from .PID import PIDcontroller
from .debug_overlay import draw_legend
from . import autocal
from .trajectory import Trajectory
from .sense import SenseMonitor
from .panel import RING_PX_PER_MM, RING_Z0_MM
from .stickers import StickerTracker, LEGS as STICKER_LEGS
from .legmap import LegMap
from .bounce import DEFAULTS as BOUNCE_DEFAULTS

#-----------------------------
# FOR HEADLESS
#-----------------------------
HEADLESS = (os.environ.get("DISPLAY") is None) or (os.environ.get("SSH_CONNECTION") is not None)
# Optional override:
# export BALLBOT_HEADLESS=0 to force GUI
if os.environ.get("BALLBOT_HEADLESS") == "0":
    HEADLESS = False
if os.environ.get("BALLBOT_HEADLESS") == "1":
    HEADLESS = True

# ----------------------------
# Debug flags + monitor
# ----------------------------

@dataclass
class DebugFlags:
    master: bool = False
    cam: bool = False
    cam_mask: bool = False
    ctrl: bool = False
    pid: bool = False
    help: bool = False
    overlay: bool = True


class DebugMonitor:
    def __init__(self):
        self.last_loop_print = 0.0
        self.last_pid_print = 0.0
        self.last_valid = None

    def loop_update(self, *, valid, x, y, elapsed_ms, sleep_ms, period_s=2.0):
        now = time.time()

        # Print immediately on validity changes
        if self.last_valid is None or valid != self.last_valid:
            print(f"[VISION] valid={valid} x={x} y={y}", flush=True)
            self.last_valid = valid
            self.last_loop_print = now
            return

        # Periodic heartbeat
        if now - self.last_loop_print >= period_s:
            print(
                f"[LOOP] valid={valid} x={x} y={y} elapsed={elapsed_ms:.1f}ms sleep={sleep_ms:.1f}ms",
                flush=True,
            )
            self.last_loop_print = now

    def pid_update(self, *, theta, phi, valid, period_s=0.5):
        now = time.time()
        if now - self.last_pid_print >= period_s:
            print(f"[PID] theta={theta:.2f} phi={phi:.1f} valid={valid}", flush=True)
            self.last_pid_print = now


dbg = DebugFlags()
mon = DebugMonitor()

# Headless runs have no key presses to turn the debug prints on: BALLBOT_DEBUG=1 starts with
# the vision heartbeat and PID prints enabled.
if os.environ.get("BALLBOT_DEBUG") == "1":
    dbg.master = dbg.cam = dbg.pid = True


# ----------------------------
# PID config (JSON) loader
# ----------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
# latency_s: camera exposure + readout + processing + servo response. The ball keeps rolling meanwhile, so the
# controller acts on where the Kalman filter says the ball will be latency_s from now, not where it was seen.
# pred_gain / plant_accel_mm_s2: the predictor also integrates the tilt commands already sent but not yet acting
# (see predict()). plant_accel_mm_s2 = ball acceleration per unit sin(tilt) as measured on this rig (well below
# g*5/7); pred_gain scales that term, 0 = ball velocity extrapolation only.
PID_DEFAULTS = {"kp": 0.0042, "ki": 0.000033, "kd": 0.004017, "alpha": 0.65, "beta": 0.3, "latency_s": 0.08,
                "pred_gain": 0.0, "plant_accel_mm_s2": 1800.0}
PID_PATH = os.getenv("BALLBOT_PID", str(REPO_ROOT / "config" / "pid.json"))


def load_pid(path: str, defaults: dict) -> dict:
    p = Path(path)
    if not p.exists():
        print(f"[PID] file not found: {p} — using defaults", flush=True)
        return defaults.copy()
    try:
        data = json.loads(p.read_text())
        out = defaults.copy()
        for k in defaults.keys():
            if k in data:
                out[k] = float(data[k])
        return out
    except Exception as e:
        print(f"[PID] failed to read {p}: {e} — using defaults", flush=True)
        return defaults.copy()


# ----------------------------
# Initialize subsystems (order matters)
# ----------------------------

# One way of finding the ball for all three tasks (balance, circle, bounce): by its colour (config/camera.json
# ball_hsv), tracked with a constant-velocity filter that carries the report over missed frames (camera.coast_s).
# BALLBOT_DETECTOR=shape finds it by its round outline instead (any colour of ball), with the same tracking.
# Until 2026-12-08 balance and circle used shape and bounce used colour: shape took 28-40 ms a frame (25 loops/s
# against 54), missed 6 % of frames at rest and lost the ball on the first circle run of the day.
cam = Camera(detector=os.environ.get("BALLBOT_DETECTOR", "color"))
model = RobotKinematics()
robot = RobotController(model)   # calibration.json auto-loads inside controller
robot.arm()

pid_cfg = load_pid(PID_PATH, PID_DEFAULTS)
kp, ki, kd = pid_cfg["kp"], pid_cfg["ki"], pid_cfg["kd"]
alpha, beta = pid_cfg["alpha"], pid_cfg["beta"]

print(f"[PID] kp={kp} ki={ki} kd={kd} alpha={alpha} beta={beta}", flush=True)

PID = PIDcontroller(kp, ki, kd, alpha, beta, max_theta=model.maxtheta, conversion="tanh")


latency = {"s": pid_cfg["latency_s"]}
predictor = {"gain": pid_cfg["pred_gain"], "accel": pid_cfg["plant_accel_mm_s2"]}
print(f"[PID] predictor gain {predictor['gain']} plant accel {predictor['accel']:.0f} mm/s^2", flush=True)
print(f"[PID] latency compensation {latency['s'] * 1000:.0f} ms", flush=True)


def _watch_pid_file(period_s=1.0):
    """Apply edits to config/pid.json while running, so gains can be tuned without a restart."""
    p = Path(PID_PATH)
    last = p.stat().st_mtime if p.exists() else None
    while True:
        time.sleep(period_s)
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if m == last:
            continue
        last = m
        cfg = load_pid(PID_PATH, PID_DEFAULTS)
        PID.kp, PID.ki, PID.kd = cfg["kp"], cfg["ki"], cfg["kd"]
        PID.alpha, PID.beta = cfg["alpha"], cfg["beta"]
        latency["s"] = cfg["latency_s"]
        predictor["gain"], predictor["accel"] = cfg["pred_gain"], cfg["plant_accel_mm_s2"]
        print(f"[PID] reloaded kp={PID.kp} ki={PID.ki} kd={PID.kd} alpha={PID.alpha} beta={PID.beta} "
              f"latency_s={latency['s']} pred_gain={predictor['gain']} plant_accel={predictor['accel']}", flush=True)


threading.Thread(target=_watch_pid_file, daemon=True).start()


def _watch_calibration_file(period_s=1.0):
    """Apply edits to config/calibration.json while running, so the plate can be levelled (servo offsets)
    without a restart. A file that fails to parse is reported and the current calibration is kept."""
    from .controller import load_calibration, _ensure_fields
    p = Path(robot.calibration_file)
    if not p.exists():
        return
    last = p.stat().st_mtime
    while True:
        time.sleep(period_s)
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if m == last:
            continue
        last = m
        try:
            cal = _ensure_fields(load_calibration(p))
        except Exception as e:
            print(f"[CAL] reload failed, keeping the current calibration: {e}", flush=True)
            continue
        robot.cal = cal          # read on every servo command
        print("[CAL] reloaded offsets: " + " ".join(f"{k}={cal[k]['offset']}" for k in ("s1", "s2", "s3")), flush=True)


threading.Thread(target=_watch_calibration_file, daemon=True).start()

# Ensure subsystems start quiet (foreground keys toggle these)
cam.debug = False
cam.debug_mask = False
robot.debug = False


# ----------------------------
# Shared state / threads
# ----------------------------

latest_frame = None
frame_lock = threading.Condition()   # the control loop sleeps on it until the camera has a new frame

preview_frame = None
preview_lock = threading.Lock()

running = True
mask_windows_open = False

# Startup calibration from the plate ring (setpoint, scale, rotation, latency); BALLBOT_AUTOCAL=0 skips it.
# It needs an empty plate; with a ball on it only the setpoint and scale are measured.
if os.environ.get("BALLBOT_AUTOCAL", "1") == "1":
    print("[AUTOCAL] measuring the plate ring (keep the plate empty, ~6 s)", flush=True)
    _acal = autocal.run(cam, robot, latency, log=lambda m: print(m, flush=True))

# State
x, y = cam.center
x_t, y_t = cam.center   # plate centre in the camera frame
bounce_centre = [float(x_t), float(y_t)]     # bounce mode: the ring's centre now, lightly smoothed
# Live levelling (bounce mode, plate empty and waiting): the ring's centre is held on the centre the
# calibration measured, by tilting. The plate's rest attitude is not repeatable (lost motion in each
# leg: level-commanded, its ring centre landed anywhere within +-4 px = +-1.4 deg from one start to the
# next even when always arriving from below, and 15 px without that), so no stored offset can level it.
# (the rest centre the calibration measured, not the tracker's last fit: that one is from the tilt probe)
LEVEL_REF = tuple(globals().get("_acal", {}).get("rest_center_px") or cam.center)
print(f"[LEVEL] live levelling holds the ring centre at {LEVEL_REF}", flush=True)
LEVEL_PX_PER_UNIT = 165.0   # ring centre px per unit sin(tilt): 154-172 measured by the startup calibration
level_live = [0.0, 0.0]


def level_servo(valid):
    """One step of the levelling loop; returns the tilt (ux, uy) it holds."""
    p = cam.plate
    # Also with the lost-motion model (2026-12-08): the level map learned from the ball before the legs
    # had their own models tilted the plate 7-11 deg at the waiting height (ring 15-25 px off centre);
    # without it the ring stays within ~5 px in x and ~10 px in y over 7.7-9.0 cm, and this loop takes
    # out that rest while the plate waits.
    if (bouncer is not None and bouncer.state in ("WAIT", "END") and not valid
            and p is not None and p.valid):
        ex, ey = p.cx - LEVEL_REF[0], p.cy - LEVEL_REF[1]
        if math.hypot(ex, ey) < 30.0:                   # a tilt towards image u moves the ring by +gain * u
            level_live[0] -= 0.1 * ex / LEVEL_PX_PER_UNIT
            level_live[1] -= 0.1 * ey / LEVEL_PX_PER_UNIT
            n = math.hypot(*level_live)
            if n > 0.12:
                level_live[0], level_live[1] = level_live[0] * 0.12 / n, level_live[1] * 0.12 / n
    return level_live

# Moving setpoint (centre hold / circle runs), driven by config/trajectory.json or GET /circle
traj = Trajectory(os.getenv("BALLBOT_TRAJ", str(REPO_ROOT / "config" / "trajectory.json")),
                  log=lambda m: print(m, flush=True))
# BALLBOT_MODE: what this run demonstrates. balance = hold the ball at the centre (default); circle = balance
# until the ball is still, count down 3, 2, 1, then roll it round the circle (config/trajectory.json) and come
# back to the centre. scripts/demo.sh sets it.
RUN_MODE = os.environ.get("BALLBOT_MODE", "balance")
if RUN_MODE == "circle":
    traj.start()
elif RUN_MODE not in ("balance", "bounce", "heave"):
    raise SystemExit(f"[MODE] unknown BALLBOT_MODE={RUN_MODE!r} (balance | circle | bounce | heave)")
bouncer = None
# heave = act test: the empty plate goes up and down as config/heave.json says, no ball control (heave.py)
heaver = None
if RUN_MODE == "heave":
    robot.wipe_lash([heave_angle_of(HEAVE_H0)] * 3)           # known lost-motion state, then up to the reference height
    heaver = Heaver(os.getenv("BALLBOT_HEAVE", str(REPO_ROOT / "config" / "heave.json")),
                    log=lambda m: print(m, flush=True))
if RUN_MODE == "bounce":
    bouncer = Bouncer(os.getenv("BALLBOT_BOUNCE", str(REPO_ROOT / "config" / "bounce.json")))
    # the legs' lost motion in a known state (all legs down, then up to the waiting height), see wipe_lash
    robot.lash_mode = {"none": None}.get(bouncer.cfg["lash"], bouncer.cfg["lash"])
    robot.wipe_lash([heave_angle_of(bouncer._h_idle())] * 3)
    threading.Thread(target=watch_bounce, args=(bouncer,), daemon=True).start()
    cam.on_plate_only = False                                # the ball is held, dropped and flies: no fixed size
    cam.radius_gate, cam.radius_ref = (0.75, 1.35), "last"   # frame to frame: a 1.7 m/s fall grows r <15 %
    # tuned 2026-12-07 on 10 recorded drops scored against an offline-only colour oracle
    # (scratchpad evalset): flight recall 0.60 -> 0.72, false detections in flight 75 -> 0
    cam.r_tol_px, cam.r_tol_rel, cam.r_pred_slope = 2.5, 0.25, False
    cam.interior_std_max, cam.interior_edge_max = 24.0, 0.2
    cam.max_candidates, cam.min_hits = 6, 4
print(f"[MODE] {RUN_MODE}", flush=True)

# Sense telemetry for the panel under the live view, in every mode (see sense.py). The height scale is
# bounce mode's (config/bounce.json); in bounce mode the height itself comes from the bouncer.
_bcfg = bouncer.cfg if bouncer is not None else BOUNCE_DEFAULTS
sense = SenseMonitor(_bcfg["D_mm"], _bcfg["r_rest_px"], _bcfg["optical_center_px"])


# Heave kicks while balancing (config/kick.json, hot-reloaded; off unless enabled there)
kicker = Kicker(os.getenv("BALLBOT_KICK", str(REPO_ROOT / "config" / "kick.json")))
threading.Thread(target=watch_kick, args=(kicker,), daemon=True).start()


_level_model = RobotKinematics()


def _model_angles(m, theta, phi, h):
    m.solve_inverse_kinematics_spherical(theta, phi, h)
    return [math.degrees(math.pi * 0.5 - t) for t in (m.theta1, m.theta2, m.theta3)]


def level_deviation(theta, phi, h):
    """Model-angle deviation per servo of the commanded pose from the level pose at the same height."""
    a = _model_angles(_level_model, theta, phi, h)
    b = _model_angles(_level_model, 0.0, 0.0, h)
    return [x - y for x, y in zip(a, b)]


# BALLBOT_TRACE=path.csv: one line per control step (time, valid, measured x/y, predicted x/y, velocity, tilt)
trace_file = None
if os.environ.get("BALLBOT_TRACE"):
    trace_file = open(os.environ["BALLBOT_TRACE"], "w", buffering=1)
    trace_file.write("t,valid,x,y,xp,yp,vx,vy,theta,phi,plate_ok,plate_x,plate_y,plate_r,h,ball_r,t_frame\n")


def plate_cols():
    p = cam.plate
    if p is None:
        return "0,,,"
    return f"{int(p.valid)},{p.cx:.2f},{p.cy:.2f},{p.r:.2f}"


# The tilt that levels the plate at each height (tools/levelmap.py; the servo offsets do it at 8.26 cm only).
LEVEL_MAP_PATH = REPO_ROOT / "config" / "level_map.json"
level_rows = []
if LEVEL_MAP_PATH.exists():
    level_rows = sorted(list(r) for r in json.loads(LEVEL_MAP_PATH.read_text())["rows"])
    print(f"[LEVEL] {len(level_rows)} heights from {LEVEL_MAP_PATH.name}", flush=True)


def level_at(h):
    """(ux, uy) to add to a command at plate height h cm: linear between the measured heights."""
    if not level_rows:
        return 0.0, 0.0
    if h <= level_rows[0][0]:
        return level_rows[0][1], level_rows[0][2]
    for a, b in zip(level_rows, level_rows[1:]):
        if h <= b[0]:
            k = (h - a[0]) / (b[0] - a[0])
            return a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2])
    return level_rows[-1][1], level_rows[-1][2]


# Level per height, from the ball (act test with "balance": true, "level": true): while the ball is balanced
# and the plate is moved through its heights, the tilt the PID still has to hold is moved into the level
# map at that height (shared between the two nearest rows), so the map becomes what keeps the ball at the
# centre at every height. The legs do not rise alike: without it the ball's rest point wandered 34 mm and
# the held tilt grew from 1.2 to 4.5 deg between 8.26 and 9.3 cm (2026-12-08). Saved to level_map.json.
LEVEL_GRID = [round(6.6 + 0.2 * i, 2) for i in range(18)]      # 6.6 .. 10.0 cm
_ll = {"saved": 0.0, "dirty": False}


def level_learn(now, h, dux, duy):
    global level_rows
    if [r[0] for r in level_rows] != LEVEL_GRID:               # first use: the old map on the learning grid
        level_rows = [[g, *level_at(g)] for g in LEVEL_GRID]
    h = min(max(h, LEVEL_GRID[0]), LEVEL_GRID[-1])
    i = min(int((h - LEVEL_GRID[0]) / 0.2), len(LEVEL_GRID) - 2)
    k = (h - LEVEL_GRID[i]) / 0.2
    for j, wgt in ((i, 1.0 - k), (i + 1, k)):
        level_rows[j][1] += wgt * dux
        level_rows[j][2] += wgt * duy
    _ll["dirty"] = True
    if now - _ll["saved"] > 10.0:
        _ll["saved"], _ll["dirty"] = now, False
        doc = {"measured": time.strftime("%Y-%m-%d %H:%M"), "rows": [[r[0], round(r[1], 5), round(r[2], 5)] for r in level_rows],
               "note": "learned with a ball balanced while the plate moved through its heights (demo.sh heave, balance + level); "
                       "tilt (ux, uy) in image axes, added to every command at that height"}
        tmp = LEVEL_MAP_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        tmp.replace(LEVEL_MAP_PATH)


# Level from the ball. The camera cannot see what "level" is (only where the ring is in its picture); a ball
# lying still can: the tilt the controller has to hold to keep it there is how far the plate is off level.
#   ball_level   that tilt, learned while the ball lies still near the centre (balance, or circle before the
#                run) and added to every command; frozen during a circle run. The PID's integral did this in
#                ~50 s and was dragged round by the moving error on a circle.
#   level_ref    config/level_ref.json: where the ring's centre is in the picture when the ball says the plate
#                is level. With it an empty plate is levelled at the start (tilt until the ring is there), the
#                ball's setpoint is that centre, and bounce mode's live levelling holds that centre instead of
#                wherever the plate came to rest. Valid while the camera and the table stay as they were:
#                after either moves, balance a ball once and it is measured again.
LEVEL_REF_PATH = REPO_ROOT / "config" / "level_ref.json"
BALL_LEVEL_RATE = 0.4          # 1/s: share of the held tilt moved into ball_level per second
BALL_LEVEL_MAX = 0.12          # sin(tilt), ~7 deg
ball_level = [0.0, 0.0]
_bl = {"t": None, "since": None, "ema": [0.0, 0.0], "saved": 0.0}
if LEVEL_REF_PATH.exists():
    _ref = json.loads(LEVEL_REF_PATH.read_text())
    _rc, _gain = _ref["ring_center_px"], float(globals().get("_acal", {}).get("ring_px_per_unit_tilt") or LEVEL_PX_PER_UNIT)
    _dx, _dy = _rc[0] - LEVEL_REF[0], _rc[1] - LEVEL_REF[1]
    if math.hypot(_dx, _dy) <= 30.0:
        ball_level[0], ball_level[1] = _dx / _gain, _dy / _gain     # a tilt towards image u moves the ring by +gain * u
        _n = math.hypot(*ball_level)
        if _n > BALL_LEVEL_MAX:
            ball_level[0], ball_level[1] = ball_level[0] * BALL_LEVEL_MAX / _n, ball_level[1] * BALL_LEVEL_MAX / _n
        LEVEL_REF = (float(_rc[0]), float(_rc[1]))
        x_t, y_t = LEVEL_REF
        print(f"[LEVEL] level ring centre ({_rc[0]:.1f}, {_rc[1]:.1f}) measured with the ball {_ref['measured']}: plate came to "
              f"rest {math.hypot(_dx, _dy):.1f} px from it, start tilt {math.degrees(math.asin(math.hypot(*ball_level))):.1f} deg, "
              f"setpoint moved there", flush=True)
    else:
        print(f"[LEVEL] WARN level ring centre {_rc} ({_ref['measured']}) is {math.hypot(_dx, _dy):.0f} px from where the plate "
              f"rests: not used (camera or robot moved?); balance a ball to measure it again", flush=True)
else:
    print("[LEVEL] no level reference yet: balance a ball once and it is measured", flush=True)


def level_from_ball(now, valid, err_mm, speed, ux, uy):
    """One step of learning the level from a ball lying still; (ux, uy) = the PID's tilt this frame."""
    dt = 0.0 if _bl["t"] is None else min(0.05, now - _bl["t"])
    _bl["t"] = now
    still = (bouncer is None and traj.state in ("center", "settle") and valid and err_mm is not None
             and err_mm < 25.0 and speed is not None and speed < 45.0)
    if heaver is not None:                         # act test: the level is learned per height instead
        if (heaver.cfg["balance"] and heaver.cfg["level"] and valid and err_mm is not None and err_mm < 45.0
                and speed is not None and speed < 80.0):
            level_learn(now, tele_state["h"] or HEAVE_H0, BALL_LEVEL_RATE * dt * ux, BALL_LEVEL_RATE * dt * uy)
        return
    if not still:
        _bl["since"] = None
        return
    _bl["since"] = _bl["since"] or now
    k = BALL_LEVEL_RATE * dt
    ball_level[0] += k * ux
    ball_level[1] += k * uy
    n = math.hypot(*ball_level)
    if n > BALL_LEVEL_MAX:
        ball_level[0], ball_level[1] = ball_level[0] * BALL_LEVEL_MAX / n, ball_level[1] * BALL_LEVEL_MAX / n
    a = min(1.0, dt / 1.0)
    _bl["ema"][0] += a * (ux - _bl["ema"][0])
    _bl["ema"][1] += a * (uy - _bl["ema"][1])
    # level found: the ball has lain still 4 s, near the centre, with next to no tilt held by the PID
    p = cam.plate
    if (now - _bl["since"] > 4.0 and err_mm < 10.0 and math.hypot(*_bl["ema"]) < 0.008 and now - _bl["saved"] > 30.0
            and p is not None and p.valid):
        _bl["saved"] = now
        ref = {"ring_center_px": [round(p.cx, 2), round(p.cy, 2)], "ring_radius_px": round(p.r, 2),
               "tilt_held": [round(ball_level[0], 4), round(ball_level[1], 4)],
               "measured": time.strftime("%Y-%m-%d %H:%M")}
        tmp = LEVEL_REF_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(ref, indent=2) + "\n")
        tmp.replace(LEVEL_REF_PATH)
        print(f"[LEVEL] ball lies still at {err_mm:.1f} mm: plate level with the ring centre at ({p.cx:.1f}, {p.cy:.1f}), "
              f"tilt held {math.degrees(math.asin(math.hypot(*ball_level))):.1f} deg -> {LEVEL_REF_PATH.name}", flush=True)


# Tilt commands sent, as (time, ux, uy): sin(tilt) along the commanded downhill direction, image axes.
cmd_hist = []


def predict(x, y, vel, now):
    """Where the ball will be, and how fast, when a command sent now starts acting (latency_s from now).

    The plate obeys the commands latency_s late, so over the next latency_s the ball is driven by the
    commands of the last latency_s, which are known: a(s) = A * u(s - tau). Integrated exactly over the
    piecewise-constant command history:
        v(t+tau) = v + A * sum u_i * d_i
        x(t+tau) = x + v*tau + A * sum u_i * ((t - a_i)^2 - (t - b_i)^2) / 2
    for the command segments [a_i, b_i] inside [t - tau, t]. With A = 0 this is the old constant-velocity
    extrapolation, which only adds damping and cannot cancel the delay. A (plant_accel_mm_s2 * pred_gain) must
    not exceed the real plant gain: an overestimate feeds the commands back too strongly."""
    tau = latency["s"]
    A = predictor["gain"] * predictor["accel"] / cam.mm_per_px         # px/s^2 per unit sin(tilt)
    dvx = dvy = dpx = dpy = 0.0
    if A > 0:
        start = now - tau
        for i, (ti, ux, uy) in enumerate(cmd_hist):
            a = max(ti, start)
            b = cmd_hist[i + 1][0] if i + 1 < len(cmd_hist) else now
            if b <= a:
                continue
            w = ((now - a) ** 2 - (now - b) ** 2) / 2
            dvx += ux * (b - a); dvy += uy * (b - a)
            dpx += ux * w; dpy += uy * w
    vx, vy = vel
    return (x + vx * tau + A * dpx, y + vy * tau + A * dpy), (vx + A * dvx, vy + A * dvy)


# Each leg's height held by feedback from its sticker (act test, heave.json "servo": true). The reference
# (edges of the level plate at 8.26 cm) is taken once, in the first seconds of the run.
# Which way a plate pose becomes servo angles (docs/bounce-spec.md D3): "model" = the kinematics as they
# are, "map" = through each leg's measured line (drive_pose below). bounce.json "drive_layer", or
# BALLBOT_DRIVE for balance / circle; the act test asks per heave.json ("drive": true).
DRIVE_LAYER = os.getenv("BALLBOT_DRIVE") or (bouncer.cfg.get("drive_layer") if bouncer is not None else None) or "model"
stickers = StickerTracker() if (RUN_MODE == "heave" or DRIVE_LAYER == "map") else None
_stk = {"corr": [0.0, 0.0, 0.0], "t": None, "log": None}
STICKER_CORR_MAX = 30.0      # deg
LEG_MODEL_MM_PER_DEG = 0.8
LEG_MAP_PATH = REPO_ROOT / "config" / "leg_map.json"
leg_map = LegMap(LEG_MAP_PATH) if LEG_MAP_PATH.exists() else None
if DRIVE_LAYER == "map" and leg_map is None:
    print(f"[DRIVE] no {LEG_MAP_PATH}: the kinematics are used", flush=True)
    DRIVE_LAYER = "model"
LEG_SHIFT = [apply_cal(0.0, {**robot.cal[n], "min": -1e9, "max": 1e9}) for n in ("s1", "s2", "s3")]
LEG_IO_DELAY_S = 0.12
tele_legs = deque(maxlen=1500)   # (t, servo deg sent to s1 s2 s3, corner height mm of s1 s2 s3): ~80 s


DRIVE_START_LEVEL_S = 6.0    # bounce: the first seconds level at HEAVE_H0, feedback on (spec C2)
DRIVE_SLOW_MM = 1.0          # feedback only while no corner was asked to move more than this in ...
DRIVE_SLOW_S = 0.3           # ... the last DRIVE_SLOW_S
DRIVE_CORR_MAX = 25.0        # deg
DRIVE_FB_RUN = 8             # sticker readings in a row (one per 3 frames, ~0.45 s) ...
DRIVE_FB_SPREAD_MM = 2.0      # ... that agree this well before a leg is corrected from them
_drv = {"corr": [0.0, 0.0, 0.0], "t": None, "cmd": None, "hist": deque(), "log": None, "n": -1, "t0": None,
        "clamp_said": 0.0}


def drive_cfg(key, default):
    c = bouncer.cfg if bouncer is not None else (heaver.cfg if heaver is not None else {})
    return c.get(key, default)


def drive_pose(now, theta, phi, h):
    """The one way from a plate pose to the servos when the drive layer is "map" (docs/bounce-spec.md D1-D5).
    The kinematics give each leg's model angle for the pose; that angle stands for a corner height (the
    height of the level plate with that angle); each leg's own measured line turns the height into the
    servo angle. On top, while the pose is nearly still, each leg is corrected from its sticker."""
    kin = robot.robot
    kin.solve_inverse_kinematics_spherical(theta, phi, h)
    want = [(heave_height_of(math.degrees(math.pi * 0.5 - t)) - HEAVE_H0) * 10.0 for t in (kin.theta1, kin.theta2, kin.theta3)]
    # a tilt asks the legs to move against each other, and there each leg gives less than when all move
    # together (measured 2026-12-08: 0.7 / 0.3-0.6 / ~0.1 of the asked change for s1 / s2 / s3 at 5 deg):
    # the part of each corner's height that differs from the mean is scaled up per leg
    tg = drive_cfg("drive_tilt_gain", None)
    if tg:
        mean = sum(want) / 3.0
        want = [mean + g * (w - mean) for g, w in zip(tg, want)]
    lo, hi = leg_map.range_mm
    # a corner outside what the legs reach: the tilt is kept and the whole plate moves up or down (a ball
    # rolls off a plate that cannot tilt; a few mm of height costs little). Only a tilt wider than the
    # whole range is cut per corner.
    shift = max(0.0, lo - min(want)) - max(0.0, max(want) - hi) if max(want) - min(want) <= hi - lo else 0.0
    want = [w + shift for w in want]
    clamped = any(w < lo - 1e-6 or w > hi + 1e-6 for w in want)
    want = [min(max(w, lo), hi) for w in want]
    if clamped and now - _drv["clamp_said"] > 5.0:
        _drv["clamp_said"] = now
        print(f"[DRIVE] pose h={h:.2f} tilt={theta:.1f} asks corners outside the map's {lo:+.1f}..{hi:+.1f} mm: clamped", flush=True)
    dt = 0.0 if _drv["t"] is None else min(now - _drv["t"], 0.1)
    _drv["t"] = now
    # every corner at the same speed at most: the legs move 0.4-1.2 mm per servo degree, so a step sent to
    # all three tilts the plate while it travels
    vmax = float(drive_cfg("drive_v_max_mm_s", 0.0))
    cmd = _drv["cmd"]
    if cmd is None or vmax <= 0.0:
        cmd = list(want)
    else:
        step = [w - c for w, c in zip(want, cmd)]
        m = max(abs(v) for v in step)
        f = 1.0 if m <= vmax * dt or m == 0.0 else vmax * dt / m
        cmd = [c + f * v for c, v in zip(cmd, step)]
    _drv["cmd"] = cmd
    hist = _drv["hist"]
    hist.append((now, cmd))
    while hist and hist[0][0] < now - DRIVE_SLOW_S:
        hist.popleft()
    slow = max(abs(a - b) for a, b in zip(hist[0][1], cmd)) < DRIVE_SLOW_MM
    s, rise, used = stickers, [math.nan] * 3, 0
    if s is not None and s.axis is not None:
        if s.w0 is None:
            s.d0, s.w0, s.mid0 = [0.0] * 3, list(leg_map.w0), [0.0] * 3
        rise = s.rise_mm(RING_Z0_MM)
        if _stk.get("upd", 0) != _drv["n"]:                # a new reading of the stickers
            dts = 0.0 if _drv["t0"] is None else min(now - _drv["t0"], 0.2)
            _drv["n"], _drv["t0"] = _stk.get("upd", 0), now
            # A reading counts only as part of a steady run: the reader also reports things that are not a
            # sticker (2026-12-09, no stickers on the plate: "sticker 1" seen in 3 % of frames jumped
            # -17 .. +11 mm inside a second after a drop and wound leg 1's correction to 11 deg, where it
            # stayed, the plate tilted for every later drop).
            runs = _drv.setdefault("runs", [deque(maxlen=DRIVE_FB_RUN) for _ in range(3)])
            for i in range(3):
                runs[i].append(rise[i]) if rise[i] == rise[i] else runs[i].clear()
            steady = [len(r) == DRIVE_FB_RUN and max(r) - min(r) < DRIVE_FB_SPREAD_MM for r in runs]
            if not bool(drive_cfg("drive_feedback", True)):
                _drv["corr"] = [0.0, 0.0, 0.0]             # switched off = its correction is gone too
            elif slow:
                for i in range(3):
                    if steady[i]:                          # a sticker not (steadily) seen leaves its leg alone
                        g = float(drive_cfg("servo_gain", 2.0)) * min(LEG_MODEL_MM_PER_DEG / abs(leg_map.line[i][1]), 4.0)
                        c = _drv["corr"][i] - g * (cmd[i] - rise[i]) * dts
                        _drv["corr"][i] = min(max(c, -DRIVE_CORR_MAX), DRIVE_CORR_MAX)
                        used += 1
    # "branch": each leg's two measured curves (going up / going down), so a turn jumps the play; else its line
    servo = leg_map.servo_deg(cmd) if drive_cfg("drive_map", "line") == "branch" else leg_map.servo_deg_line(cmd)
    robot.lash_mode, robot.extra_offsets = None, (0.0, 0.0, 0.0)
    robot.set_motor_angles(*(a - sh + c for a, sh, c in zip(servo, LEG_SHIFT, _drv["corr"])))
    if _drv["log"] is None:
        _drv["log"] = open(os.getenv("BALLBOT_DRIVE_LOG", "/tmp/drive.csv"), "w", buffering=1)
        _drv["log"].write("t,h,theta,phi,w1,w2,w3,c1,c2,c3,z1,z2,z3,k1,k2,k3,slow,fb,clamp\n")
    _drv["log"].write(f"{now:.4f},{h:.3f},{theta:.2f},{phi:.1f}," + ",".join(f"{v:.2f}" for v in (*want, *cmd, *rise, *_drv["corr"]))
                      + f",{int(slow)},{used},{int(clamped)}\n")


def use_drive():
    if leg_map is None:
        return False
    if heaver is not None:
        return bool(heaver.cfg.get("drive")) and heaver.angle is None
    return DRIVE_LAYER == "map" and not _bal["on"]


# Bounce with the map drive: a ball resting on the plate is balanced at 8.26 cm with the balance PID. Once it
# lies still, the servo angles that hold it are the level plate at 8.26 cm: they become each line's angle
# at 0 mm.
_bal = {"on": False, "stamp": 0}
_cal = {"rows": [], "done": False}
CAL_MM_PER_DEG = (-1.6, -0.2)          # a fitted line outside this is not believed


def cal_lines(now):
    """Each leg's line (servo deg -> corner mm, 0 = 8.26 cm) from this start's measurement with the ball
    balanced at a few heights (bounce.py cal_heights). A ball lying still means a level plate, so at each
    height all three corners are at the plate's height (from the ring's radius), and the servo angles sent
    there are the legs' angles for that height."""
    b = bouncer
    if b.cal_collect_i is not None and cam.plate is not None and cam.plate.valid and robot.last_servo is not None:
        _cal["rows"].append((b.cal_collect_i, cam.plate.r) + tuple(robot.last_servo))
    n = len(b.cal_heights())
    if _cal["done"] or n == 0 or b.cal_i < n:
        return
    _cal["done"] = True
    pts = []
    for i in range(n):
        rows = sorted(r[1:] for r in _cal["rows"] if r[0] == i)
        if len(rows) < 20:
            print(f"[CAL] height {i + 1}/{n}: only {len(rows)} frames, lines kept", flush=True)
            return
        med = lambda j: sorted(r[j] for r in rows)[len(rows) // 2]
        pts.append((med(0), [sum(r[j] for r in rows) / len(rows) for j in (1, 2, 3)]))
    r0 = pts[0][0]
    zs = [RING_Z0_MM * (r0 / r - 1.0) for r, _ in pts]
    mz = sum(zs) / n
    szz = sum((z - mz) ** 2 for z in zs)
    new = []
    for j in range(3):
        ds = [p[1][j] for p in pts]
        md = sum(ds) / n
        slope = sum((z - mz) * (d - md) for z, d in zip(zs, ds)) / szz     # deg per mm
        k_ = 1.0 / slope if abs(slope) > 1e-6 else 0.0
        new.append((md - slope * mz, k_))
    print("[CAL] plate mm " + " ".join(f"{z:+.1f}" for z in zs) + " | servo deg per leg: "
          + " / ".join(" ".join(f"{p[1][j]:.1f}" for p in pts) for j in range(3)), flush=True)
    if not all(CAL_MM_PER_DEG[0] <= k_ <= CAL_MM_PER_DEG[1] for _, k_ in new) or zs[-1] > -5.0:
        print(f"[CAL] fit {[(round(a, 1), round(k_, 3)) for a, k_ in new]} not believable: lines kept", flush=True)
        return
    old = leg_map.line
    leg_map.line = new
    _drv["corr"] = [0.0, 0.0, 0.0]
    print("[CAL] lines (deg at 0 mm, mm/deg) " + " ".join(f"({a:.1f}, {k_:.3f})" for a, k_ in old)
          + " -> " + " ".join(f"({a:.1f}, {k_:.3f})" for a, k_ in new), flush=True)
LEVEL_FROM_BALL_S = 1.5
LEVEL_FROM_BALL_MAX_DEG = 12.0


def lines_from_ball(now):
    rows = [r[1:4] for r in tele_servo if r[0] > now - LEVEL_FROM_BALL_S]
    if len(rows) < 20:
        return
    new = [sum(r[i] for r in rows) / len(rows) for i in range(3)]
    old = [a0 for a0, _ in leg_map.line]
    if max(abs(a - b) for a, b in zip(new, old)) > LEVEL_FROM_BALL_MAX_DEG:
        print(f"[DRIVE] level from the ball {[round(v, 1) for v in new]} deg is far from the lines' {[round(v, 1) for v in old]}: not used", flush=True)
        return
    leg_map.line = [(a, k_) for a, (_, k_) in zip(new, leg_map.line)]
    _drv["corr"] = [0.0, 0.0, 0.0]
    print(f"[DRIVE] level from the resting ball: lines' angle at 0 mm {[round(v, 1) for v in old]} -> {[round(v, 1) for v in new]} deg", flush=True)


def sticker_servo(now, h):
    """Model angles for the three legs with the sticker feedback applied, or None when it is off."""
    s = stickers
    if s is None or s.axis is None:
        return None
    if s.d0 is None and leg_map is not None and leg_map.w0:
        # heights are measured from the map's zero (sticker widths are absolute): nothing to wait for
        s.d0, s.w0, s.mid0 = [0.0] * 3, list(leg_map.w0), [0.0] * 3
        print(f"[STICKERS] zero from leg_map.json: widths {leg_map.w0} px", flush=True)
    if s.d0 is None:
        if heaver.at_ref(now) and s.fresh:
            s.fresh = False
            if s.take_reference():
                print(f"[STICKERS] reference at {HEAVE_H0} cm: edges {[round(v, 1) for v in s.d0]} px, widths "
                      f"{[round(v, 1) for v in s.w0]} px (25 mm each)", flush=True)
        return None
    if not s.fresh:                                # no new measurement this frame: hold
        return sticker_angles(h)
    s.fresh = False
    dt = 0.0 if _stk["t"] is None else min(now - _stk["t"], 0.1)
    _stk["t"] = now
    want = (h - HEAVE_H0) * 10.0                     # mm above the reference, the same for every corner
    rise = s.rise_mm(RING_Z0_MM)
    on = bool(heaver.cfg["servo"]) and heaver.angle is None and not heaver.cfg["balance"]
    if on:
        for i in range(3):
            if rise[i] == rise[i]:                 # corner lower than wanted = raise = a smaller model angle
                # servo_gain is for a leg that moves as the model says; one that moves less gets more
                g = float(heaver.cfg["servo_gain"]) * (min(LEG_MODEL_MM_PER_DEG / abs(leg_map.line[i][1]), 4.0) if leg_map is not None else 1.0)
                c = _stk["corr"][i] - g * (want - rise[i]) * dt
                _stk["corr"][i] = min(max(c, -STICKER_CORR_MAX), STICKER_CORR_MAX)
    else:
        _stk["corr"] = [0.0, 0.0, 0.0]
    if _stk["log"] is None:
        _stk["log"] = open(os.getenv("BALLBOT_STICKER_LOG", "/tmp/stickers.csv"), "w", buffering=1)
        _stk["log"].write("t,h,on,z1,z2,z3,c1,c2,c3,cx,cy\n")
    sh = (cam.plate.cx, cam.plate.cy) if (cam.plate is not None and cam.plate.valid) else (math.nan, math.nan)
    _stk["log"].write(f"{now:.4f},{h:.3f},{int(on)}," + ",".join(f"{v:.2f}" for v in (*rise, *_stk["corr"], *sh)) + "\n")
    # Input -> output of each leg, for the dashboard and for fitting the map: the servo angle that was
    # sent LEG_IO_DELAY_S ago (the legs start moving that long after a command) against the corner's
    # height seen now.
    sent = None
    for row in reversed(tele_servo):
        if row[0] <= now - LEG_IO_DELAY_S:
            sent = row[1:]
            break
    if sent is not None:
        tele_legs.append((now, *sent, *rise))
        if _stk.get("io") is None:
            _stk["io"] = open(os.getenv("BALLBOT_LEGS_IO_LOG", "/tmp/legs_io.csv"), "w", buffering=1)
            _stk["io"].write("t,servo1_deg,servo2_deg,servo3_deg,z1_mm,z2_mm,z3_mm\n")
        _stk["io"].write(f"{now:.4f}," + ",".join(f"{v:.2f}" for v in (*sent, *rise)) + "\n")
    _stk["h_corr"] = on
    return sticker_angles(h)


def sticker_angles(h):
    """Model angles for the act test when the legs are not on the bare kinematics, else None."""
    c = heaver.cfg
    if heaver.angle is not None or c["balance"]:
        return None
    if c["map"] and leg_map is not None:
        want = [(h - HEAVE_H0) * 10.0] * 3
        # the map gives servo angles; set_motor_angles takes model angles = servo angle - the leg's own shift
        a = leg_map.servo_deg_line(want) if c["map"] == "linear" else leg_map.servo_deg(want)
        return [v - sh + (k if c["servo"] else 0.0) for v, sh, k in zip(a, LEG_SHIFT, _stk["corr"])]
    return [heave_angle_of(h) + k for k in _stk["corr"]] if c["servo"] else None


def update_robot_pos(x_t, y_t, x, y, valid, t_frame=None):
    raw_x, raw_y = x, y
    now = time.perf_counter()
    if t_frame is None:
        t_frame = now
    vel = cam.ball_velocity if (valid and hasattr(cam, "ball_velocity")) else None   # Kalman velocity, px/s
    if vel is not None:
        (x, y), vel = predict(x, y, vel, now)
    stream_state.update(pred=(x, y) if vel is not None else None)
    # The PID works in mm (config/pid.json gains are per mm), so a new camera scale needs no retuning
    k = cam.mm_per_px
    vel_mm = (vel[0] * k, vel[1] * k) if vel is not None else None
    # Setpoint: the trajectory's reference at the time this command acts (the prediction's time), as an
    # offset from the plate centre. The D term gets the velocity error, so a moving setpoint is not braked.
    ball_r = cam.last_radius * k if (valid and getattr(cam, 'last_radius', None)) else None
    traj.step(now, ((raw_x - x_t) * k, (raw_y - y_t) * k), vel_mm, valid, ball_r)
    (rx, ry), (rvx, rvy), (rax, ray) = traj.reference(now + latency["s"])
    stream_state.update(ref=(x_t + rx / k, y_t + ry / k) if traj.state in ("circle", "exit") else None)
    d_err = (vel_mm[0] - rvx, vel_mm[1] - rvy) if vel_mm is not None else None
    theta, phi_img = PID.pid((x_t * k + rx, y_t * k + ry), (x * k, y * k), valid=valid, velocity=d_err)
    # PID tilt as sin(tilt) along the downhill direction (image axes): phi_img is the image direction of the
    # ball from the setpoint, and the side to lower is opposite it.
    s = math.sin(math.radians(theta))
    ux, uy = -s * math.cos(math.radians(phi_img)), -s * math.sin(math.radians(phi_img))
    # Feedforward: the tilt that gives the reference's acceleration on this plant (ball acceleration per unit
    # sin(tilt) = plant_accel_mm_s2), e.g. the pull towards the centre that keeps the ball on a circle
    if valid:
        g = traj.ff_gain() / predictor["accel"]
        ux, uy = ux + g * rax, uy + g * ray
    if bouncer is not None:
        # while detecting, only a circle the size of the held ball may start a track
        # (or of the ball resting on the plate, so it can still be balanced)
        rr = bouncer.r_rest
        cam.acquire_r = ([bouncer.hand_r_range(), (0.85 * rr, 1.2 * rr)]
                         if bouncer.state == "WAIT" else None)
        # The centre the bounce steers to is the plate's own, where the ring is now: the plate shifts in the
        # picture with its height and tilt (20-30 px between waiting and pushing, 2026-12-08), so a centre
        # fixed at the calibration's was 15-23 mm off the real one and the steering aimed there.
        p = cam.plate
        if p is not None and p.valid:
            bounce_centre[0] += 0.3 * (p.cx - bounce_centre[0])
            bounce_centre[1] += 0.3 * (p.cy - bounce_centre[1])
        ux, uy, h = bouncer.step(now, valid, raw_x, raw_y, getattr(cam, "last_radius", None) if valid else None,
                                 k, tuple(bounce_centre), (ux, uy), t_meas=t_frame)
        cam.set_flight(bouncer.state in ("READY", "FLIGHT"))
        balancing = (bouncer.state in ("WAIT", "END") and bouncer.z is not None
                     and bouncer.z < bouncer.cfg["impact_max_mm"])
        if not balancing:
            PID.sum_err_x = PID.sum_err_y = 0.0     # no integral wind-up while the ball is held or flying
        if DRIVE_LAYER == "map":
            # (tried 2026-12-08: balancing through the kinematics path here, as balance mode does. Its servo
            # offsets and vision level are from before the leg was re-fitted: s2 over-corrected and threw
            # the ball. The resting ball is balanced through the lines, at 8.26 cm.)
            if bouncer.level_stamp != _bal["stamp"]:
                _bal["stamp"] = bouncer.level_stamp
                if bouncer.cal_i == 0:              # (once the legs are being measured the lines are the fit's)
                    lines_from_ball(now)
            cal_lines(now)
            bouncer.level_u = (0.0, 0.0)            # the level is in the lines, not added as a tilt
        if DRIVE_LAYER == "map" and now - _drv.setdefault("start", now) < DRIVE_START_LEVEL_S:
            ux, uy, h = 0.0, 0.0, HEAVE_H0          # level first, where the stickers correct the rest pose
    if bouncer is None:
        err_mm = math.hypot(raw_x - x_t, raw_y - y_t) * k if valid else None
        speed = math.hypot(*vel_mm) if vel_mm is not None else None
        h = kicker.height(now, err_mm, speed)
    servo_angles = None
    if heaver is not None:                         # act test: level plate, height from config/heave.json
        h = heaver.height(now, valid)
        servo_angles = sticker_servo(now, h)
        if not heaver.cfg["balance"]:
            ux = uy = 0.0
            if heaver.cfg.get("tilt"):             # [deg, image direction of the side to lower]: drive test
                td, tp = heaver.cfg["tilt"]
                ux = math.sin(math.radians(td)) * math.cos(math.radians(tp))
                uy = math.sin(math.radians(td)) * math.sin(math.radians(tp))
            PID.sum_err_x = PID.sum_err_y = 0.0
    level_from_ball(now, valid, math.hypot(raw_x - x_t, raw_y - y_t) * k if valid else None,
                    math.hypot(*vel_mm) if vel_mm is not None else None, ux, uy)
    cmd_hist.append((now, ux, uy))                 # the commanded lean of the plate, for the predictor
    while len(cmd_hist) > 2 and cmd_hist[1][0] < now - latency["s"] - 0.05:
        cmd_hist.pop(0)
    lx, ly = level_at(h)                           # ... plus what it takes to be level at this height
    vx_, vy_ = level_servo(valid)                  # ... and what the camera says is still missing
    if (heaver is None or heaver.cfg["level"]) and not use_drive():
        ux, uy = ux + lx + vx_ + ball_level[0], uy + ly + vy_ + ball_level[1]
    s_max = math.sin(math.radians(model.maxtheta))
    s = math.hypot(ux, uy)
    if s > s_max:
        ux, uy, s = ux * s_max / s, uy * s_max / s, s_max
    theta = math.degrees(math.asin(s))
    # The kinematics take phi = the side to lower in their own frame (servo s2 / channel 15 at 0 deg, s1 at 120,
    # s3 at 240), which is the image direction minus rotation_deg.
    phi = (math.degrees(math.atan2(uy, ux)) - cam.rotation_deg) % 360.0 if s > 1e-6 else 0.0
    if trace_file is not None:
        v = vel or (0.0, 0.0)
        trace_file.write(f"{time.perf_counter():.4f},{int(valid)},{raw_x},{raw_y},{x:.2f},{y:.2f},"
                         f"{v[0]:.1f},{v[1]:.1f},{theta:.3f},{phi:.1f},{plate_cols()},{h:.2f},"
                         f"{(getattr(cam, 'last_radius', None) or 0) if valid else 0:.2f},{t_frame:.4f}\n")
    stream_state.update(valid=valid, theta=theta, phi=phi)
    robot.extra_offsets = bouncer.offsets() if bouncer is not None else kicker.offsets()
    if bouncer is not None:
        robot.lash_mode = {"none": None}.get(bouncer.cfg["lash"], bouncer.cfg["lash"])
    if heaver is not None:
        robot.lash_mode = {"none": None}.get(heaver.cfg["lash"], heaver.cfg["lash"])
        robot.open_clamps = not heaver.cfg["clamp"]
    if use_drive():
        drive_pose(now, theta, phi, h)
    elif servo_angles is not None:
        robot.set_motor_angles(*servo_angles)   # act test, each leg held by its sticker
    elif heaver is not None and heaver.angle is not None:
        robot.set_motor_angles(*heaver.angle)   # act test, unit "deg": no kinematics
    else:
        robot.Goto_N_time_spherical(theta, phi, h)
    tele_record(now, t_frame, h, theta, phi)
    if bouncer is None and heaver is None and kicker.state == "BASE":
        kicker.learn(level_deviation(theta, phi, h), now)

    if dbg.master and dbg.pid:
        mon.pid_update(theta=theta, phi=phi, valid=valid)


def capture():
    global latest_frame
    hz = 60
    period = 1.0 / hz

    while running:
        t0 = time.perf_counter()
        frame = cam.take_picture()
        with frame_lock:
            latest_frame = (frame, cam.last_sensor_t, time.perf_counter())
            frame_lock.notify()
        dt = time.perf_counter() - t0
        sleep_time = period - dt
        if sleep_time > 0:
            time.sleep(sleep_time)


# Bounce mode: keep the last few seconds of camera frames in memory and write them to
# ~/ballbot-frames/bounce_frames_<time>.npz when an attempt ends, to see offline what the detector saw.
_bounce_frames = deque(maxlen=400)       # ~8 s at 50 Hz
_bounce_prev_state = [None]
DUMP_TRIGGER = Path("/tmp/dump_frames")
FRAME_DIR = Path(os.getenv("BALLBOT_FRAME_DIR", str(Path.home() / "ballbot-frames")))


def _dump_frames():
    items = list(_bounce_frames)
    _bounce_frames.clear()
    if not items:
        return

    def dump():
        # On disk, newest 40 only: /tmp is RAM on the Pi and 33 attempts (28 MB each) filled it
        # (2026-12-07: "No space left on device", 78 MB of memory free while bouncing).
        FRAME_DIR.mkdir(parents=True, exist_ok=True)
        for old in sorted(FRAME_DIR.glob("bounce_frames_*.npz"))[:-39]:
            old.unlink(missing_ok=True)
        path = str(FRAME_DIR / f"bounce_frames_{int(time.time())}.npz")
        np.savez(path, t=np.array([i[0] for i in items]), frames=np.stack([i[1] for i in items]),
                 x=np.array([i[2] for i in items]), y=np.array([i[3] for i in items]),
                 valid=np.array([i[4] for i in items]), r=np.array([i[5] for i in items]),
                 state=np.array([i[6] for i in items]))
        print(f"[BOUNCE] frames -> {path} ({len(items)})", flush=True)
    threading.Thread(target=dump, daemon=True).start()


def _record_bounce_frame(frame, x, y, valid):
    """Bounce mode: keep the last ~8 s of camera frames in memory; write them to ~/ballbot-frames/bounce_frames_<time>.npz
    when an attempt ends or when /tmp/dump_frames appears (touch it), to see offline what the detector saw."""
    st = bouncer.state
    _bounce_frames.append((time.perf_counter(), frame, x, y, int(valid),
                           getattr(cam, "last_radius", 0.0) or 0.0, st))
    if st == "END" and _bounce_prev_state[0] == "FLIGHT" and os.getenv("BALLBOT_BOUNCE_REC", "1") == "1":
        _dump_frames()                 # every attempt is kept for the offline detector benchmark; BALLBOT_BOUNCE_REC=0 turns it off
    elif len(_bounce_frames) % 25 == 0 and DUMP_TRIGGER.exists():
        DUMP_TRIGGER.unlink(missing_ok=True)
        _dump_frames()
    _bounce_prev_state[0] = st


# Live view (/live): every frame the control loop processes, at its own size, with exactly what the
# detector reported for that frame. Cheap: the overlay is drawn on a 2x copy and encoded at low quality
# in the HTTP thread, only when a viewer is connected.
class Latency:
    """Where the time goes, per processed frame, printed as one [LAT] line every 5 s (ms, median / p90):
    expo->got: sensor exposure to the capture thread having the frame (camera + ISP + resize),
    got->start: waiting for the control loop, detect: vision, control: PID/bounce + servo I2C write,
    expo->servo: the whole chain, and how many camera frames the loop skipped or processed."""
    def __init__(self):
        self.rows, self.t_print, self.cur = [], time.perf_counter(), None

    def mark(self, t_sensor, t_got, t_start):
        self.cur = (t_sensor or t_got, t_got, t_start)

    def done(self, t_det, t_end):
        if self.cur is None:
            return
        ts, tg, t0 = self.cur
        self.rows.append(((tg - ts) * 1e3, (t0 - tg) * 1e3, (t_det - t0) * 1e3, (t_end - t_det) * 1e3, (t_end - ts) * 1e3))
        if t_end - self.t_print >= 5.0:
            a = np.array(self.rows)
            q = lambda i: f"{np.median(a[:, i]):.0f}/{np.percentile(a[:, i], 90):.0f}"
            print(f"[LAT] n={len(a)} ({len(a) / (t_end - self.t_print):.0f}/s) cam {cam.fps:.0f}fps exp {cam.last_exposure_us}us  expo->got {q(0)}  "
                  f"got->start {q(1)}  detect {q(2)}  control {q(3)}  expo->servo {q(4)}", flush=True)
            self.rows, self.t_print = [], t_end


lat = Latency()

# Telemetry for the panel under the live view: the last few seconds of what was commanded and what the
# camera saw the plate and the ball do. The servos give no feedback; the plate's real height comes from
# the ring's radius (it shrinks as the plate rises).
TELE_S, TELE_AHEAD_S = 2.5, 0.35
tele = deque(maxlen=400)       # (t_cmd, t_sensor, h_cmd cm, ring r px or None, ball z mm or None)
tele_impacts = deque(maxlen=40)
tele_state = {"r0": None, "h0": None, "count": 0, "theta": 0.0, "phi": 0.0, "h": None}
tele_servo = deque(maxlen=400)   # (t_cmd, s1, s2, s3): servo angles sent, deg
tele_pred = deque(maxlen=60)     # (t, predicted time of the next impact), to score the timing afterwards
tele_bounces = deque(maxlen=8)   # one dict per impact seen: the push table's rows
_plan_model = RobotKinematics()


def plan_ahead(now, span_s, step_s=0.02):
    """What the plan will send over the next span_s if nothing changes: [(t, h cm, s1, s2, s3)].
    The height follows the bounce drive (the wave locked to the predicted impacts); the tilt is held at
    the one being sent now, as it is steered once per impact."""
    h_now = tele_state["h"]
    if bouncer is None or h_now is None:
        return []
    out = []
    for i in range(1, int(span_s / step_s) + 1):
        t = now + i * step_s
        h = bouncer.height_at(t)
        _plan_model.solve_inverse_kinematics_spherical(tele_state["theta"], tele_state["phi"], h)
        a = [math.degrees(math.pi * 0.5 - v) for v in (_plan_model.theta1, _plan_model.theta2, _plan_model.theta3)]
        out.append((t, h) + tuple(apply_cal(a[k] + robot.extra_offsets[k], robot.cal[n])
                                  for k, n in enumerate(("s1", "s2", "s3"))))
    return out


def _plate_speed_at(t_imp):
    """Real upward plate speed (mm/s) around an impact, from the ring's radius; None if the ring was hidden."""
    pts = [(ts, r) for _, ts, _, r, _ in tele if r is not None and abs(ts - t_imp) <= 0.05]
    if len(pts) < 4:
        return None
    a = np.array(pts)
    return float(-np.polyfit(a[:, 0] - t_imp, a[:, 1], 1)[0] / RING_PX_PER_MM)


def _plate_moved_after(t_cmd):
    """Seconds from an UP command to the plate having really risen 1.5 mm (ring radius against its
    value at the command); None if the ring was hidden or the plate did not move within 0.3 s."""
    pts = [(ts, r) for _, ts, _, r, _ in tele if r is not None and t_cmd - 0.04 <= ts <= t_cmd + 0.3]
    base = [r for ts, r in pts if ts <= t_cmd + 0.02]
    if not base:
        return None
    r_base = sum(base) / len(base)
    for ts, r in pts:
        if ts > t_cmd and (r_base - r) / RING_PX_PER_MM >= 1.5:
            return ts - t_cmd
    return None


def tele_record(now, t_frame, h, theta, phi):
    p = cam.plate
    ring = p.r if (p is not None and p.valid) else None
    z = bouncer.z if bouncer is not None else None
    tele.append((now, t_frame or now, h, ring, z))
    tele_state["theta"], tele_state["phi"], tele_state["h"] = theta, phi, h
    if robot.last_servo:
        tele_servo.append((now,) + tuple(robot.last_servo))
    if heaver is not None and ring is not None and heaver.at_ref(now):   # the ring radius that means "0 mm"
        r0 = tele_state["r0"]
        tele_state["r0"], tele_state["h0"] = (ring if r0 is None else 0.9 * r0 + 0.1 * ring), HEAVE_H0
    if bouncer is None:
        return
    if bouncer.ramp_targets:
        tele_pred.append((now, bouncer.ramp_targets[0]))
    for b in tele_bounces:                                 # what the plate really did, once the frames after it are in
        if not b["u_done"] and now - b["t"] > 0.1:
            b["u"], b["u_done"] = _plate_speed_at(b["t"]), True
            if b["up"] is not None:
                b["moved"] = _plate_moved_after(b["up"])
    if bouncer.state == "WAIT" and ring is not None:       # plate at rest: the ring radius that means "0 mm"
        r0 = tele_state["r0"]
        tele_state["r0"] = ring if r0 is None or tele_state["h0"] != h else 0.95 * r0 + 0.05 * ring
        tele_state["h0"] = h
    if bouncer.count > tele_state["count"] and bouncer.t_last_impact is not None:
        t_imp = bouncer.t_last_impact
        prev = tele_impacts[-1] if (tele_impacts and bouncer.count > 1) else None
        # the prediction the plate was committed to: the push's own (push drive), or the one held
        # ramp_lag_s before the impact
        p = bouncer.push_log.get(bouncer.count) if bouncer.push else None
        if bouncer.push:
            err = (p["t_hat"] - t_imp) if p else None
        else:
            held = [q for tt, q in tele_pred if tt <= t_imp - bouncer.cfg["ramp_lag_s"] and abs(q - t_imp) < 0.2]
            err = (held[-1] - t_imp) if held else None
        tele_bounces.append({"n": bouncer.count, "t": t_imp, "T": (t_imp - prev) if prev else None, "err": err,
                             "up": p["up"] if p else None, "lead": (t_imp - p["up"]) if (p and p["up"]) else None,
                             "moved": None, "u": None, "u_done": False})
        tele_impacts.append(t_imp)
    tele_state["count"] = bouncer.count


TELE_S_SENSE = 6.0             # outside bounce mode nothing is predicted ahead: a longer look back

# Dashboard feed (/raw): snapshots of the newest frame and the telemetry, drawn elsewhere
# (tools/dashboard.py, its own process; see panel.py for why).
_live = {"seq": 0, "item": None}
_live_cv = threading.Condition()


def live_publish(frame, x, y, valid, t_sensor):
    item = (t_sensor, frame, x, y, bool(valid), getattr(cam, "last_radius", 0.0) or 0.0,
            getattr(cam, "_dbg_window", None),
            bouncer.state if bouncer is not None else "", None if bouncer is None else bouncer.z,
            None if bouncer is None else bouncer.message, None if bouncer is None else bouncer.count)
    with _live_cv:
        _live["seq"] += 1
        _live["item"] = item
        _live_cv.notify_all()


def live_snapshot(item, fps):
    """Everything the dashboard draws, as plain data (pickled): this frame and what the detector said,
    the last seconds of sense and act telemetry, and in bounce mode the plan ahead and the push table."""
    t, frame, x, y, valid, r, win, st, z, msg, count = item
    f32 = lambda rows, n: np.array([[np.nan if v is None else v for v in row] for row in rows], np.float64).reshape(-1, n)
    rows = list(tele)
    now = rows[-1][0] if rows else time.perf_counter()
    span, ahead = (TELE_S, TELE_AHEAD_S) if bouncer is not None else (TELE_S_SENSE, 0.0)
    snap = {"t": t, "frame": frame, "x": x, "y": y, "valid": valid, "r": r, "win": win, "st": st, "z": z,
            "msg": msg, "count": count, "fps": fps, "center": tuple(bounce_centre) if bouncer is not None else (x_t, y_t), "now": now, "span": span, "ahead": ahead,
            "sense_rows": [q for q in list(sense.rows) if q[0] > now - max(span, sense.WINDOW_S) - 0.5],
            "sense_events": list(sense.events), "r_rest": sense.r_rest,
            "tele": f32([q for q in rows if q[0] > now - span - 0.5], 5),
            "servo": f32([q for q in list(tele_servo) if q[0] > now - span - 0.5], 4),
            "theta": tele_state["theta"], "phi": tele_state["phi"], "r0": tele_state["r0"], "h0": tele_state["h0"],
            "last_servo": robot.last_servo, "bounce": None}
    snap["task"] = task_status(valid)
    p = cam.plate
    snap["plate"] = (p.cx, p.cy, p.r) if (p is not None and p.valid) else None
    snap["stickers"] = None
    snap["legs_io"] = np.array(tele_legs, np.float64).reshape(-1, 7) if (stickers is not None and tele_legs) else None
    if stickers is not None and stickers.axis is not None:
        zs = stickers.rise_mm(RING_Z0_MM)
        snap["stickers"] = {"axis": stickers.axis, "boxes": list(stickers.box), "centres": stickers.centres(),
                            "w": list(stickers.w), "z": zs,
                            "dirs": [None if a is None else float(a) for a in stickers._ang]}
    snap["heave"] = None
    if heaver is not None:
        snap["heave"] = {**heaver.cfg, "h": tele_state["h"],
                         "limits": [(robot.cal[n]["min"], robot.cal[n]["max"]) for n in ("s1", "s2", "s3")]}
    if bouncer is not None:
        snap["bounce"] = {"state": bouncer.state, "e": bouncer.cfg["e"], "drive": bouncer.cfg["drive"],
                          "lead": bouncer.cfg["push_lead_s"], "dead": bouncer.cfg["push_dead_s"],
                          "T_pred": getattr(bouncer, "T_pred", None), "t_next": bouncer.t_next,
                          "impacts": list(tele_impacts), "targets": list(getattr(bouncer, "ramp_targets", None) or ()),
                          "bounces": [dict(b) for b in tele_bounces], "plan": f32(plan_ahead(now, ahead), 5)}
    return pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL)


def task_status(valid):
    """(task, what it is doing now, colour key) for the dashboard's status bar."""
    if bouncer is not None:
        words = {"WAIT": "waiting: hold the ball over the plate", "READY": "ready: release the ball",
                 "FLIGHT": "bouncing", "END": "attempt over"}
        return ("BOUNCE", words.get(bouncer.state, bouncer.state), "go" if bouncer.state == "FLIGHT" else "wait")
    if heaver is not None:
        c = heaver.cfg
        what = (f"holding {c['h_cm']:.2f} cm" if c["wave"] == "hold" else
                f"{c['wave']} {c['lo_cm']:.2f} - {c['hi_cm']:.2f} cm, one round trip per {c['period_s']:g} s")
        if heaver.waiting:
            return ("ACT TEST", "put the ball on the plate: " + what + " runs while it is balanced", "wait")
        return ("ACT TEST", what + (" with the ball balanced" if c["balance"] else "") + ("" if c["level"] else " (no levelling)"), "go")
    st = traj.state
    if RUN_MODE == "circle" or st != "center":
        if st == "settle":
            return ("CIRCLE", "waiting to start: " + ("ball not still at the centre yet" if valid else "put the ball on the plate"), "wait")
        if st == "countdown":
            return ("CIRCLE", f"starting in {traj.message}", "wait")
        if st == "circle":
            return ("CIRCLE", f"circling: {traj.message}", "go")
        if st == "exit":
            return ("CIRCLE", "last lap done: back to the centre", "go")
        return ("CIRCLE", (traj.message or "run ended") + ": holding the centre", "idle")
    return ("BALANCE", "holding the ball at the centre" if valid else "no ball on the plate", "go" if valid else "wait")


def process():
    global x, y, preview_frame, latest_frame
    preview_div = 5  # ~10 fps preview
    count = 0

    # Paced by the camera: every frame is processed as soon as it arrives (no fixed 50 Hz period, which
    # made a 56 fps camera's frames wait and dropped one in nine).
    while running:
        with frame_lock:
            if latest_frame is None:
                frame_lock.wait(timeout=0.1)
            item = latest_frame
            latest_frame = None                  # each camera frame is processed once
        if item is None:
            continue
        loop_start = time.perf_counter()
        frame_copy, t_sensor, t_got = item
        lat.mark(t_sensor, t_got, loop_start)

        # Vision
        x, y, valid = cam.coordinate(frame_copy, t_sensor)
        # bounce / balance: only while no ball is seen (7 ms, and a ball or hand may cover a sticker)
        if stickers is not None and cam.plate is not None and cam.plate.valid and (RUN_MODE == "heave" or not valid):
            _stk["n"] = _stk.get("n", 0) + 1
            if _stk["n"] % 3 == 0:                 # ~18 a second: 7 ms on the Pi, and the loop it feeds is slow
                stickers.update(frame_copy, (cam.plate.cx, cam.plate.cy), cam.plate.r)
                _stk["upd"] = _stk.get("upd", 0) + 1
        t_det = time.perf_counter()
        live_publish(frame_copy, x, y, valid, t_sensor)
        if count % 25 == 0:
            traj.read_config()         # config/trajectory.json edits (a stat call; the file is read on change)

        # Control
        update_robot_pos(x_t, y_t, x, y, valid, t_sensor)
        lat.done(t_det, time.perf_counter())
        if cam.detector in ("shape", "color"):
            det, filt = cam.last_det, cam.last_xy
        else:
            det = filt = (x, y, getattr(cam, "last_radius", None)) if valid else None
        sense.record(t_sensor or t_got, t_det, valid, det, filt, cam.mm_per_px, (x_t, y_t),
                     z=bouncer.z if bouncer is not None else None,
                     r_rest=bouncer.r_rest if bouncer is not None else None)
        if bouncer is not None:
            _record_bounce_frame(frame_copy, x, y, valid)

        elapsed = time.perf_counter() - loop_start
        sleep_time = 0.0

        # Preview handoff
        count += 1
        if count % preview_div == 0:
            with preview_lock:
                preview_frame = frame_copy.copy()

        # Loop debug
        if dbg.master and dbg.cam:
            mon.loop_update(
                valid=valid,
                x=x, y=y,
                elapsed_ms=elapsed * 1000,
                sleep_ms=max(sleep_time, 0) * 1000,
                period_s=2.0,
            )



# ----------------------------
# Browser preview (BALLBOT_STREAM_PORT, e.g. 8000): the camera belongs to this process while it
# runs, so tools.liveview cannot show it; this serves the same preview frames instead.
# ----------------------------

def start_stream(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    def annotated():
        with preview_lock:
            pf = None if preview_frame is None else preview_frame.copy()
        if pf is None:
            return None
        big = cv2.resize(pf, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(big, (x_t * 4, y_t * 4), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 24, 2)
        # white: the asked circle (diameter_mm in config/trajectory.json, 10 cm), always shown, labelled
        D = traj.cfg["diameter_mm"]
        rg = int(D / 2 / cam.mm_per_px * 4)
        cv2.circle(big, (x_t * 4, y_t * 4), rg, (255, 255, 255), 2)
        cv2.putText(big, f"{D / 10:.0f} cm", (x_t * 4 + int(rg * 0.71) + 6, y_t * 4 - int(rg * 0.71)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if traj.state in ("settle", "countdown", "circle", "exit") and traj.cfg["measure"] == "edge":
            # thin white: where the ball's centre is when its edge touches the line (the lap standard)
            cv2.circle(big, (x_t * 4, y_t * 4), int(traj.line_r / cam.mm_per_px * 4), (200, 200, 200), 1)
        if traj.state in ("settle", "countdown", "circle", "exit"):   # yellow: where the ball's centre should run
            R = traj.target_r / cam.mm_per_px
            cv2.circle(big, (x_t * 4, y_t * 4), int(R * 4), (0, 255, 255), 1)
        ref = stream_state.get("ref")
        if ref:                                          # yellow dot: where the setpoint is now
            cv2.circle(big, (int(ref[0] * 4), int(ref[1] * 4)), 9, (0, 255, 255), -1)
        p = cam.plate
        if p is not None and p.valid:                    # magenta: the ring as tracked this frame
            cv2.circle(big, (int(p.cx * 4), int(p.cy * 4)), int(p.r * 4), (255, 0, 255), 2)
            cv2.drawMarker(big, (int(p.cx * 4), int(p.cy * 4)), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        valid = stream_state["valid"]
        color = (0, 255, 0) if valid else (0, 0, 255)          # BGR
        if valid and cam.detector in ("hough", "shape", "color"):
            cv2.circle(big, (x * 4, y * 4), int(cam.last_radius * 4), color, 3)
        cv2.drawMarker(big, (x * 4, y * 4), color, cv2.MARKER_CROSS, 30, 3)
        theta, phi = stream_state["theta"], stream_state["phi"]
        pred = stream_state.get("pred")
        if valid and pred:                              # where the controller thinks the ball will be
            cv2.circle(big, (int(pred[0] * 4), int(pred[1] * 4)), 8, (255, 0, 255), -1)
            cv2.line(big, (x * 4, y * 4), (int(pred[0] * 4), int(pred[1] * 4)), (255, 0, 255), 2)
        win = getattr(cam, "_dbg_window", None)          # where the tracker searched this frame
        if win:
            cv2.rectangle(big, (win[0] * 4, win[1] * 4), (win[2] * 4 - 1, win[3] * 4 - 1), (120, 120, 120), 1)
        if valid:
            bx, by = x * 4, y * 4
            # green: where we want the ball to go (towards the setpoint)
            gx, gy = ref if ref else (x_t, y_t)
            dx, dy = gx - x, gy - y
            n = math.hypot(dx, dy)
            if n > 2:
                cv2.arrowedLine(big, (bx, by), (int(bx + 120 * dx / n), int(by + 120 * dy / n)),
                                (0, 255, 0), 4, tipLength=0.25)
            # orange: downhill direction of the commanded tilt = where the plate pushes the ball: the lowered
            # side (phi, kinematics frame) drawn in the image
            if theta > 0.2:
                a = math.radians(phi + cam.rotation_deg)
                L = 25 * theta
                cv2.arrowedLine(big, (bx, by), (int(bx + L * math.cos(a)), int(by + L * math.sin(a))),
                                (0, 165, 255), 3, tipLength=0.25)
        cv2.putText(big, f"camera {cam.fps:.1f} fps   {kicker.state} h={kicker.h:.2f} cm   kicks={kicker.count}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)
        cv2.putText(big, f"x={x} y={y} {'OK' if valid else 'NO BALL'}  tilt={theta:.1f} deg dir={phi:.0f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(big, "green = want ball to go   orange = plate pushes ball", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)
        msg = traj.message
        if bouncer is not None:                          # bounce mode: one big status line + count
            ok = bouncer.state == "READY"
            col = (0, 255, 0) if ok else (0, 255, 255)
            line = bouncer.message
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_DUPLEX, 1.4, 3)
            org = (max(10, big.shape[1] // 2 - tw // 2), big.shape[0] - 40)
            cv2.putText(big, line, org, cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 0), 8)
            cv2.putText(big, line, org, cv2.FONT_HERSHEY_DUPLEX, 1.4, col, 3)
            info = (f"{bouncer.state}  bounces {bouncer.count}  best {bouncer.best}  "
                    f"z={'-' if bouncer.z is None else f'{bouncer.z:.0f} mm'}  h={bouncer.h:.2f} cm")
            cv2.putText(big, info, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
            cv2.putText(big, info, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            msg = ""
        if traj.state == "countdown":                    # big 3, 2, 1 in the middle
            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 8, 14)
            org = (big.shape[1] // 2 - tw // 2, big.shape[0] // 2 + th // 2)
            cv2.putText(big, msg, org, cv2.FONT_HERSHEY_DUPLEX, 8, (0, 0, 0), 24)
            cv2.putText(big, msg, org, cv2.FONT_HERSHEY_DUPLEX, 8, (0, 255, 255), 14)
        elif msg:
            last = traj.lap_stats[-1] if traj.lap_stats else None
            if last and traj.state in ("circle", "exit", "center"):
                msg += (f"   last: {'OK' if last[5] else 'no'} {last[4]:.0%} outside, "
                        f"edge circle {last[3] / 10:.1f} cm")
            cv2.putText(big, msg, (10, big.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(big, msg, (10, big.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        return cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                while running:
                    jpg = annotated()
                    if jpg:
                        try:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        except (BrokenPipeError, ConnectionResetError):
                            return           # the viewer closed the page: end this stream
                    time.sleep(0.2)          # 5 fps preview: leave the CPU to the control loop
                return
            if self.path == "/raw":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                seen, times, sent_t = 0, deque(maxlen=30), 0.0
                while running:
                    with _live_cv:
                        _live_cv.wait_for(lambda: _live["seq"] != seen, timeout=1.0)
                        seen, item = _live["seq"], _live["item"]
                    if item is None:
                        continue
                    times.append(item[0])
                    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
                    # The dashboard gets 15 snapshots a second; fps is the rate the loop runs at.
                    if item[0] - sent_t < 1.0 / 15.0:
                        continue
                    sent_t = item[0]
                    try:
                        blob = live_snapshot(item, fps)
                        self.wfile.write(b"--f\r\nContent-Type: application/octet-stream\r\n"
                                         b"Content-Length: %d\r\n\r\n" % len(blob) + blob + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                return
            if self.path == "/frame.jpg":
                body, ctype = annotated() or b"", "image/jpeg"
            elif self.path in ("/circle", "/center"):
                if self.path == "/circle":
                    traj.start()
                else:
                    traj.stop("/center")
                body, ctype = f"{traj.state}\n".encode(), "text/plain"
            else:
                body, ctype = (b'<html><body style="margin:0;background:#111;text-align:center;color:#ddd;font:16px sans-serif">'
                               b'<div style="padding:6px"><button onclick="fetch(\'/circle\')" style="font-size:18px">'
                               b'Start circle (3, 2, 1)</button> <button onclick="fetch(\'/center\')" '
                               b'style="font-size:18px">Back to centre</button></div>'
                               b'<img src="/stream" style="max-width:100vw;max-height:92vh"></body></html>'), "text/html"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[STREAM] preview at http://0.0.0.0:{port}", flush=True)


stream_state = {"valid": False, "theta": 0.0, "phi": 0.0, "pred": None}
if os.environ.get("BALLBOT_STREAM_PORT"):
    start_stream(int(os.environ["BALLBOT_STREAM_PORT"]))


# ----------------------------
# Shutdown handling
# ----------------------------

def _request_shutdown(signum, frame):
    global running
    print(f"\n[INFO] Signal {signum} received. Shutting down...", flush=True)
    running = False


signal.signal(signal.SIGTERM, _request_shutdown)
signal.signal(signal.SIGINT, _request_shutdown)


# ----------------------------
# Run
# ----------------------------

_workers = [threading.Thread(target=capture, daemon=True), threading.Thread(target=process, daemon=True)]
for _w in _workers:
    _w.start()
time.sleep(0.5)

print("=" * 60)
print("[INFO] Robot running. Keys: q=quit  t=master  h=help  o=overlay", flush=True)
print("[INFO] When master ON: c=camera  m=mask  r=controller  p=pid", flush=True)
print("=" * 60, flush=True)

try:
    while running:
        # --- Only do OpenCV preview + key polling if GUI is available ---
        if not HEADLESS:
            with preview_lock:
                pf = None if preview_frame is None else preview_frame.copy()

            if pf is not None:
                cam.display_draw(pf, (x, y))
                if dbg.overlay and (dbg.master or dbg.help):
                    draw_legend(pf, dbg)
                cv2.imshow("Tracked Output", pf)

            key = cv2.waitKey(1) & 0xFF

            # mask windows logic only makes sense with GUI
            want_mask = (dbg.master and dbg.cam_mask)
            if want_mask:
                if not mask_windows_open:
                    cv2.namedWindow("mask_dilated", cv2.WINDOW_NORMAL)
                    cv2.namedWindow("grey", cv2.WINDOW_NORMAL)
                    mask_windows_open = True

                m = getattr(cam, "_dbg_mask", None)
                g = getattr(cam, "_dbg_gray", None)
                if m is not None:
                    cv2.imshow("mask_dilated", m)
                if g is not None:
                    cv2.imshow("grey", g)
            else:
                if mask_windows_open:
                    cv2.destroyWindow("mask_dilated")
                    cv2.destroyWindow("grey")
                    mask_windows_open = False

            # handle keys (same as you already have)
            if key == ord("q"):
                break
            if key == ord("h"):
                dbg.help = not dbg.help
                print(f"[DEBUG] help={'ON' if dbg.help else 'OFF'}", flush=True)
            if key == ord("o"):
                dbg.overlay = not dbg.overlay
                print(f"[DEBUG] overlay={'ON' if dbg.overlay else 'OFF'}", flush=True)
            if key == ord("t"):
                dbg.master = not dbg.master
                print(f"[DEBUG] master={'ON' if dbg.master else 'OFF'}", flush=True)
                if not dbg.master:
                    dbg.cam = dbg.cam_mask = dbg.ctrl = dbg.pid = False
                    dbg.help = False
                    cam.debug = cam.debug_mask = False
                    robot.debug = False
            elif dbg.master:
                if key == ord("c"):
                    dbg.cam = not dbg.cam
                    cam.debug = dbg.cam
                elif key == ord("m"):
                    dbg.cam_mask = not dbg.cam_mask
                    cam.debug_mask = dbg.cam_mask
                elif key == ord("r"):
                    dbg.ctrl = not dbg.ctrl
                    robot.debug = dbg.ctrl
                elif key == ord("p"):
                    dbg.pid = not dbg.pid

        else:
            # Headless mode: no imshow / no waitKey.
            # Just keep the robot running and print a heartbeat.
            time.sleep(0.25)

except KeyboardInterrupt:
    print("\n[INFO] Ctrl+C received. Exiting...", flush=True)


finally:
    running = False
    # Let the capture and control loops finish their pass before the camera is stopped: stopping
    # picamera2 while the capture thread waits inside a request hung the shutdown (2026-12-07: the
    # process printed "Disarming servos" and never exited, so demo.sh could not restart it).
    for _w in _workers:
        _w.join(timeout=2.0)
    if not HEADLESS:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    robot.disarm()
    cam.terminate()
    print("[INFO] Robot disarmed. Camera closed. Bye.", flush=True)
