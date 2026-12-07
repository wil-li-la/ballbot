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
from pathlib import Path
from dataclasses import dataclass

from .camera import Camera
from .controller import RobotController, apply_cal, SERVO_RANGE_DEG
from .robotKinematics import RobotKinematics
from .kick import Kicker, watch as watch_kick
from .bounce import Bouncer, watch as watch_bounce
from .PID import PIDcontroller
from .debug_overlay import draw_legend
from . import autocal
from .trajectory import Trajectory
from .sense import SenseMonitor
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

cam = Camera()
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
elif RUN_MODE not in ("balance", "bounce"):
    raise SystemExit(f"[MODE] unknown BALLBOT_MODE={RUN_MODE!r} (balance | circle | bounce)")
bouncer = None
if RUN_MODE == "bounce":
    bouncer = Bouncer(os.getenv("BALLBOT_BOUNCE", str(REPO_ROOT / "config" / "bounce.json")))
    # arrive at the waiting height from below, like the calibration did at its own (see autocal.run)
    robot.Goto_N_time_spherical(0.0, 0.0, max(bouncer._h_idle() - 0.4, 6.6))
    time.sleep(0.5)
    threading.Thread(target=watch_bounce, args=(bouncer,), daemon=True).start()
    cam.radius_gate, cam.radius_ref = (0.75, 1.35), "last"   # frame to frame: a 1.7 m/s fall grows r <15 %
    # tuned 2026-12-07 on 10 recorded drops scored against an offline-only colour oracle
    # (scratchpad evalset): flight recall 0.60 -> 0.72, false detections in flight 75 -> 0
    cam.r_tol_px, cam.r_tol_rel, cam.r_pred_slope = 2.5, 0.25, False
    cam.interior_std_max, cam.interior_edge_max = 24.0, 0.2
    cam.max_candidates, cam.min_hits = 6, 4
    # Bounce finds the ball by its colour (user's decision 2026-12-08; BALLBOT_BOUNCE_DETECTOR=shape for the
    # old way, whose settings are the lines above). The startup calibration above still used the shape detector.
    cam.detector = os.environ.get("BALLBOT_BOUNCE_DETECTOR", "color")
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
    level_rows = sorted(json.loads(LEVEL_MAP_PATH.read_text())["rows"])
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
        ux, uy, h = bouncer.step(now, valid, raw_x, raw_y, getattr(cam, "last_radius", None) if valid else None,
                                 k, (x_t, y_t), (ux, uy), t_meas=t_frame)
        cam.set_flight(bouncer.state in ("READY", "FLIGHT"))
        balancing = (bouncer.state in ("WAIT", "END") and bouncer.z is not None
                     and bouncer.z < bouncer.cfg["impact_max_mm"])
        if not balancing:
            PID.sum_err_x = PID.sum_err_y = 0.0     # no integral wind-up while the ball is held or flying
    if bouncer is None:
        err_mm = math.hypot(raw_x - x_t, raw_y - y_t) * k if valid else None
        speed = math.hypot(*vel_mm) if vel_mm is not None else None
        h = kicker.height(now, err_mm, speed)
    cmd_hist.append((now, ux, uy))                 # the commanded lean of the plate, for the predictor
    while len(cmd_hist) > 2 and cmd_hist[1][0] < now - latency["s"] - 0.05:
        cmd_hist.pop(0)
    lx, ly = level_at(h)                           # ... plus what it takes to be level at this height
    vx_, vy_ = level_servo(valid)                  # ... and what the camera says is still missing
    ux, uy = ux + lx + vx_, uy + ly + vy_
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
    robot.Goto_N_time_spherical(theta, phi, h)
    tele_record(now, t_frame, h, theta, phi)
    if bouncer is None and kicker.state == "BASE":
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
RING_PX_PER_MM = 0.91          # measured 2026-12-07: 93.5 -> 81.6 px for 8.3 -> 9.6 cm
TELE_S, TELE_AHEAD_S = 2.5, 0.35
tele = deque(maxlen=400)       # (t_cmd, t_sensor, h_cmd cm, ring r px or None, ball z mm or None)
tele_impacts = deque(maxlen=40)
tele_state = {"r0": None, "h0": None, "count": 0, "theta": 0.0, "phi": 0.0, "h": None}
tele_servo = deque(maxlen=400)   # (t_cmd, s1, s2, s3): servo angles sent, deg
tele_pred = deque(maxlen=60)     # (t, predicted time of the next impact), to score the timing afterwards
tele_bounces = deque(maxlen=8)   # one dict per impact seen: the push table's rows
G_MM = 9810.0
LEG_COLS = ((80, 80, 255), (80, 220, 80), (255, 170, 60))     # s1 red, s2 green, s3 blue (BGR)
_plan_model = RobotKinematics()


def pulse_us(angle):
    """Servo pulse width for an angle: 500-2500 us over the servo's range (controller.py)."""
    return 500.0 + 2000.0 * angle / SERVO_RANGE_DEG


def need_plate_speed(T, e):
    """Upward plate speed at the impact that keeps a bounce of flight time T going: the ball lands at
    g T / 2 and leaves at e v + (1 + e) u, which must again be g T / 2."""
    return 0.5 * G_MM * T * (1.0 - e) / (1.0 + e)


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
        if bouncer.state == "FLIGHT" and bouncer.ramp and bouncer.ramp_targets:
            h = bouncer._ramp_height(t)
        elif bouncer.state == "FLIGHT" and bouncer.sine:
            h = bouncer._h_sine(t)
        else:
            h = h_now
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


def tele_record(now, t_frame, h, theta, phi):
    p = cam.plate
    ring = p.r if (p is not None and p.valid) else None
    z = bouncer.z if bouncer is not None else None
    tele.append((now, t_frame or now, h, ring, z))
    tele_state["theta"], tele_state["phi"], tele_state["h"] = theta, phi, h
    if robot.last_servo:
        tele_servo.append((now,) + tuple(robot.last_servo))
    if bouncer is None:
        return
    if bouncer.ramp_targets:
        tele_pred.append((now, bouncer.ramp_targets[0]))
    if bouncer.state == "WAIT" and ring is not None:       # plate at rest: the ring radius that means "0 mm"
        r0 = tele_state["r0"]
        tele_state["r0"] = ring if r0 is None or tele_state["h0"] != h else 0.95 * r0 + 0.05 * ring
        tele_state["h0"] = h
    if bouncer.count > tele_state["count"] and bouncer.t_last_impact is not None:
        t_imp = bouncer.t_last_impact
        prev = tele_impacts[-1] if (tele_impacts and bouncer.count > 1) else None
        # the prediction the plate was committed to: the one held ramp_lag_s before the impact
        t_commit = t_imp - bouncer.cfg["ramp_lag_s"]
        held = [p for tt, p in tele_pred if tt <= t_commit and abs(p - t_imp) < 0.2]
        tele_bounces.append({"n": bouncer.count, "t": t_imp, "T": (t_imp - prev) if prev else None,
                             "err": (held[-1] - t_imp) if held else None, "u": None})
        tele_impacts.append(t_imp)
    tele_state["count"] = bouncer.count


TELE_S_SENSE = 6.0             # outside bounce mode nothing is predicted ahead: a longer look back


def tele_panel(w, t_ref):
    """Panels for the live view, as (sense, act). Sense (sense.py): numbers, then ball x, y, height and
    latency. Act / plan: servo commands and pulses and, in bounce mode, the plate's commanded and real
    height, the three legs (sent so far, and planned beyond 'now'), and the push table. All charts share
    one time axis: the last few seconds, time running right, 'now' at the grey line (bounce mode leaves
    room beyond it for what is predicted and planned)."""
    rows = list(tele)
    now = rows[-1][0] if rows else time.perf_counter()
    span, ahead = (TELE_S, TELE_AHEAD_S) if bouncer is not None else (TELE_S_SENSE, 0.0)
    marks = []
    if bouncer is not None:
        marks = [(t, (255, 255, 255)) for t in tele_impacts]
        marks += [(t, (255, 0, 255)) for t in (getattr(bouncer, "ramp_targets", None) or ()) if t > now - 0.2]
    top = sense.panel(w, now, span, ahead, marks)
    H = 470 if bouncer is not None else 38
    img = np.full((H, w, 3), 24, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    put = lambda txt, x, y, col=(230, 230, 230), sc=0.4: cv2.putText(img, txt, (x, y), font, sc, col, 1, cv2.LINE_AA)
    sv = robot.last_servo
    put("ACT  tilt %.1f deg @ %.0f" % (tele_state["theta"], tele_state["phi"]), 6, 14)
    for k in range(3):                                   # per leg: angle sent and the pulse that carries it
        if sv:
            put("s%d %5.1f deg %4.0f us" % (k + 1, sv[k], pulse_us(sv[k])), 150 + k * 128, 14, LEG_COLS[k])
    if bouncer is None or not rows:
        return top, img
    r0, h0 = tele_state["r0"], tele_state["h0"]
    real = [(ts, (r0 - r) / RING_PX_PER_MM) for _, ts, _, r, _ in rows if r is not None] if r0 else []
    cmd = [(t, (h - h0) * 10.0) for t, _, h, _, _ in rows] if h0 else []
    plan = plan_ahead(now, ahead)
    line2 = "plate cmd %+5.1f mm" % cmd[-1][1] if cmd else "plate cmd -"
    line2 += "   real %+5.1f mm" % real[-1][1] if real else "   real - (ring not seen)"
    nxt = bouncer.t_next
    line2 += "   T %.0f ms" % (1000 * bouncer.T_pred) if getattr(bouncer, "T_pred", None) else ""
    line2 += "   next impact in %+.0f ms" % (1000 * (nxt - now)) if nxt else ""
    put(line2, 6, 30)
    x_of = lambda t: int(round((t - (now - span)) / (span + ahead) * (w - 1)))

    def chart(y0, y1, lo, hi, title, series, dotted=(), zero=None):
        y_of = lambda v: int(y1 - (min(max(v, lo), hi) - lo) / (hi - lo) * (y1 - y0))
        cv2.rectangle(img, (0, y0), (w - 1, y1), (70, 70, 70), 1)
        if zero is not None:
            cv2.line(img, (0, y_of(zero)), (w - 1, y_of(zero)), (60, 60, 60), 1)
        cv2.line(img, (x_of(now), y0), (x_of(now), y1), (110, 110, 110), 1)
        for t, col in marks:
            if now - span < t < now + ahead:
                cv2.line(img, (x_of(t), y0), (x_of(t), y1), col, 1)
        for pts, col in series:
            pts = np.array([(x_of(t), y_of(v)) for t, v in pts if t > now - span], np.int32).reshape(-1, 2)
            if len(pts) > 1:
                parts = np.split(pts, np.where(np.diff(pts[:, 0]) >= 40)[0] + 1)      # a gap = not seen
                cv2.polylines(img, [q for q in parts if len(q) > 1], False, col, 1, cv2.LINE_AA)
        for pts, col in dotted:                                                       # planned: dots
            for t, v in pts:
                cv2.circle(img, (x_of(t), y_of(v)), 1, col, -1)
        put(title, 4, y0 + 12, (170, 170, 170), 0.36)
        put("%g" % hi, w - 30, y0 + 12, (120, 120, 120), 0.34)
        put("%g" % lo, w - 30, y1 - 3, (120, 120, 120), 0.34)

    chart(38, 150, -14.0, 14.0, "plate mm: yellow = commanded (dots = planned), cyan = real (from the ring)",
          [(cmd, (0, 255, 255)), (real, (255, 255, 0))],
          dotted=[([(p[0], (p[1] - h0) * 10.0) for p in plan], (0, 255, 255))] if h0 else (), zero=0.0)
    # the three legs: what was sent, and beyond 'now' what the plan will send
    sent = [r for r in tele_servo if r[0] > now - span]
    vals = [v for r in sent for v in r[1:]] + [v for p in plan for v in p[2:]]
    lo = 5.0 * math.floor(min(vals) / 5.0 - 0.2) if vals else 0.0
    hi = 5.0 * math.ceil(max(vals) / 5.0 + 0.2) if vals else 90.0
    chart(156, 300, lo, hi, "legs deg: s1 red, s2 green, s3 blue   line = sent, dots = planned",
          [([(r[0], r[k + 1]) for r in sent], LEG_COLS[k]) for k in range(3)],
          dotted=[([(p[0], p[k + 2]) for p in plan], LEG_COLS[k]) for k in range(3)])

    # push table: what each impact needs from the plate, and what it got
    e = bouncer.cfg["e"]
    y = 318
    put("PUSH per impact (e %.2f): the plate must be rising at 'need' when the ball lands" % e, 6, y, (170, 170, 170), 0.36)
    y += 16
    put("  #    flight ms   lands mm/s   need mm/s   plan mm/s   real mm/s   timing ms", 6, y, (170, 170, 170))
    fmt = lambda v, f="%.0f": "-" if v is None else f % v
    T_next = getattr(bouncer, "T_pred", None)
    if bouncer.state == "FLIGHT" and T_next:
        y += 15
        put(" next   %7s   %9.0f   %9.0f   %9.0f   %9s   in %+.0f" % (
            fmt(1000 * T_next), 0.5 * G_MM * T_next, need_plate_speed(T_next, e), bouncer.cfg["ramp_speed_mm_s"],
            "", 1000 * (nxt - now) if nxt else 0.0), 6, y, (255, 0, 255))
    for b in list(tele_bounces)[::-1][:7]:
        if b["u"] is None and now - b["t"] > 0.08:
            b["u"] = _plate_speed_at(b["t"])
        y += 15
        T = b["T"]
        put(" %3d    %7s   %9s   %9s   %9.0f   %9s   %7s" % (
            b["n"], fmt(T and 1000 * T), fmt(T and 0.5 * G_MM * T), fmt(T and need_plate_speed(T, e)),
            bouncer.cfg["ramp_speed_mm_s"], fmt(b["u"]), fmt(None if b["err"] is None else 1000 * b["err"], "%+.0f")), 6, y)
    put("flight = time since the impact before; timing = predicted - seen impact; real = from the ring", 6, H - 6,
        (120, 120, 120), 0.34)
    return top, img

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


_panel = {"n": 0, "img": None}


def live_jpeg(item, fps):
    t, frame, x, y, valid, r, win, st, z, msg, count = item
    S = 2
    big = cv2.resize(frame, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    if win:                                              # grey: where the detector searched
        cv2.rectangle(big, (win[0] * S, win[1] * S), (win[2] * S - 1, win[3] * S - 1), (140, 140, 140), 1)
    cv2.drawMarker(big, (x_t * S, y_t * S), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 1)
    if valid:
        cv2.circle(big, (int(x * S), int(y * S)), max(1, int(r * S)), (0, 255, 0), 2)
        cv2.drawMarker(big, (int(x * S), int(y * S)), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    head = f"{'BALL r=%.1f' % r if valid else 'NO BALL'}"
    if z is not None:
        head += f" z={z:.0f}mm"
    head += f"  {st} n={count}  {fps:.0f}fps" if st else f"  {fps:.0f}fps"
    for col, th in (((0, 0, 0), 4), (((0, 255, 0) if valid else (0, 0, 255)), 1)):
        cv2.putText(big, head, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th)
    if msg:
        for col, th in (((0, 0, 0), 4), (((0, 255, 0) if st == "READY" else (0, 255, 255)), 1)):
            cv2.putText(big, msg, (6, big.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th)
    top, act = tele_panel(big.shape[1], t)
    big = np.vstack([big, top])
    if act.shape[0] > 60:                                # bounce: act / plan as a second column
        col = np.full((big.shape[0], act.shape[1], 3), 24, np.uint8)
        col[:act.shape[0]] = act[:big.shape[0]]
        big = np.hstack([big, col])
    else:
        big = np.vstack([big, act])
    return cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()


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
            if self.path == "/live":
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
                    # The viewer gets 15 pictures a second; the header still shows the rate the loop
                    # runs at. Drawing and encoding every processed frame cost the loop its CPU.
                    if item[0] - sent_t < 1.0 / 15.0:
                        continue
                    sent_t = item[0]
                    try:
                        jpg = live_jpeg(item, fps)
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nX-Sensor-Time: %.4f\r\n"
                                         b"Content-Length: %d\r\n\r\n" % (item[0], len(jpg)) + jpg + b"\r\n")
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
