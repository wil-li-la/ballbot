"""Moving setpoint: hold the ball at the centre, or roll it round a circle (goal 2: 10 laps at 5 cm radius).

States:
  center     hold the plate centre (the default)
  settle     a circle run was asked for: hold the centre until the ball has stayed still near it
  countdown  3, 2, 1 on the stream, still holding the centre
  circle     the setpoint runs round the circle; the radius grows from 0 to the target over ramp_s (so the ball is
             not jerked off the centre), laps are counted from the ball's own angle round the centre
  exit       after `laps` laps the radius shrinks back to 0 over ramp_s, then back to center

The controller asks for the reference at the time its command will act (now + latency): position, velocity and
acceleration. The acceleration becomes a feedforward tilt (main.py): rolling in a circle needs a constant pull
towards the centre (omega^2 r), and without it the PID would only follow a lag behind.

A run starts when config/trajectory.json changes to "mode": "circle" (or GET /circle on the stream page). The
file is read when it changes, like pid.json; units are mm and s, image axes (direction 1 = counter-clockwise on
the stream, which looks from below).
"""
import json
import math
import time
from pathlib import Path

# diameter_mm + measure say what the asked circle is: "center" = the path of the ball's centre has that diameter,
# "edge" = the circle swept by the ball's outer edge has it (centre radius = diameter/2 - ball radius, the ball
# radius measured by the camera while the ball settles).
DEFAULTS = {"mode": "center", "diameter_mm": 100.0, "measure": "edge", "period_s": 4.0, "laps": 10, "direction": 1,
            "ramp_s": 3.0, "ff_gain": 1.0, "settle_mm": 5.0, "settle_speed_mm_s": 20.0, "settle_s": 1.5,
            "countdown_s": 3.0, "lost_abort_s": 0.6, "adapt": 0.4, "max_radius_mm": 55.0,
            "edge_margin_mm": 5.0, "min_outside": 0.9, "max_tries_factor": 2.0,
            "control": "orbit", "kr": 12.0, "dr": 4.5, "kt": 2.0, "ki_r": 4.0, "ki_bias": 0.0, "bias_max_deg": 2.0, "r_int_max": 60.0, "v_lpf_hz": 0.0}
# control: "orbit" = path following (orbit_accel below: hold the radius and the speed along the circle, no
# time-indexed point to chase); "track" = the moving setpoint + PID + feedforward + per-lap radius learning.
# kr (1/s^2), dr (1/s): radial spring and damping; kt (1/s): speed loop; ki_r (1/s^3): integral of the radius
# error, so a plant gain unlike plant_accel_mm_s2 does not leave the ball off the radius; ki_bias: slow removal of a constant
# tilt bias (plate level) from the orbit's centre drift, sin(tilt) per mm*s.
# A lap counts only when the ball stays outside the asked line for min_outside of it (edge: the ball's outer
# edge at or beyond the diameter_mm circle; center: its centre). The ball is aimed edge_margin_mm outside the
# line so that its lap-to-lap wobble stays outside. A run gives up after laps * max_tries_factor tries.


def _smooth(s):
    """0 -> 1 with zero slope at both ends (smoothstep)."""
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


class Trajectory:
    def __init__(self, path, log=print):
        self.path = Path(path)
        self.log = log
        self.cfg = dict(DEFAULTS)
        self._mtime = None
        self.state = "center"
        self.t0 = None              # start of the current state
        self.phase0 = 0.0           # setpoint angle at the start of the circle
        self.still_since = None
        self.lost_since = None
        self.laps_done = 0          # laps that met the standard
        self.tries = 0              # laps rolled
        self.last_lap_centre = (0.0, 0.0)
        self._ang_prev = None
        self._ang_total = 0.0
        self._lap_xy = []           # ball offsets from the centre during the current lap, mm
        self.lap_stats = []         # (lap, mean r, rms of r - radius) per finished lap
        self.message = ""
        self._exit_phase = 0.0
        # Learned per lap and kept between runs: the ball settles on a circle that is a few mm smaller than the
        # setpoint's and off-centre (velocity-estimate lag, plate level, plant gain). The setpoint circle is moved
        # and resized by what the last lap missed, so the ball's own circle converges on the asked one.
        # The lap result sets a target; the setpoint walks to it at CORR_RATE so the reference never jumps.
        self.r_corr = 0.0
        self.c_corr = (0.0, 0.0)
        self._r_goal = 0.0
        self._c_goal = (0.0, 0.0)
        self._last_step = None
        self.ball_r = 15.5          # ball radius, mm: measured while the ball settles (median), frozen at GO
        self._ball_rs = []
        self.read_config(force=True)

    # ---- config ----------------------------------------------------------------------------------------------
    def read_config(self, force=False):
        try:
            m = self.path.stat().st_mtime
        except OSError:
            return
        if not force and m == self._mtime:
            return
        self._mtime = m
        try:
            data = json.loads(self.path.read_text())
        except Exception as e:
            self.log(f"[TRAJ] {self.path} unreadable, keeping the current settings: {e}")
            return
        cfg = dict(DEFAULTS)
        for k, v in data.items():
            if k in DEFAULTS:
                cfg[k] = v if isinstance(DEFAULTS[k], str) else type(DEFAULTS[k])(v)
        changed = cfg["mode"] != self.cfg["mode"]
        self.cfg = cfg
        self.log(f"[TRAJ] config {cfg}")
        # Only a change of mode starts or stops a run, so other values can be tuned while it runs
        if changed or force:
            if cfg["mode"] == "circle":
                self.start()
            elif not force:
                self.stop("mode center")

    def start(self):
        if self.state in ("settle", "countdown", "circle"):
            return
        self._enter("settle")
        self.still_since = None
        self.log("[TRAJ] circle run asked: holding the centre until the ball is still")

    def stop(self, why):
        if self.state in ("settle", "countdown"):
            self._enter("center")
        elif self.state == "circle":
            self._to_exit(time.perf_counter())
        self.log(f"[TRAJ] stop ({why})")

    def _to_exit(self, now):
        self._exit_phase = self.phase0 + self._omega() * (now - self.t0)
        self._enter("exit", now)

    def _enter(self, state, now=None):
        self.state = state
        self.t0 = time.perf_counter() if now is None else now

    CORR_RATE = 8.0             # mm/s

    def _walk_corrections(self, now):
        dt = 0.0 if self._last_step is None else min(now - self._last_step, 0.1)
        self._last_step = now
        m = self.CORR_RATE * dt
        self.r_corr += min(max(self._r_goal - self.r_corr, -m), m)
        dx, dy = self._c_goal[0] - self.c_corr[0], self._c_goal[1] - self.c_corr[1]
        n = math.hypot(dx, dy)
        k = 1.0 if n <= m else m / n
        self.c_corr = (self.c_corr[0] + k * dx, self.c_corr[1] + k * dy)

    def ff_gain(self):
        return self.cfg["ff_gain"]

    # ---- reference -------------------------------------------------------------------------------------------
    def _omega(self):
        return self.cfg["direction"] * 2 * math.pi / self.cfg["period_s"]

    def _pos(self, t):
        """Setpoint offset from the centre (mm) at time t."""
        c = self.cfg
        if self.state == "circle":
            r = self._radius() * _smooth((t - self.t0) / c["ramp_s"])
            a = self.phase0 + self._omega() * (t - self.t0)
        elif self.state == "exit":
            r = self._radius() * (1 - _smooth((t - self.t0) / c["ramp_s"]))
            a = self._exit_phase + self._omega() * (t - self.t0)
        else:
            return 0.0, 0.0
        return self.c_corr[0] + r * math.cos(a), self.c_corr[1] + r * math.sin(a)

    def orbit_ref(self, t):
        """Path-following reference at time t: (radius mm, speed mm/s along the circle, angle of the old
        moving point, used only to pick a direction while the ball is near the centre)."""
        c = self.cfg
        w = self._omega()
        if self.state == "circle":
            R = self.target_r * _smooth((t - self.t0) / c["ramp_s"])
            a = self.phase0 + w * (t - self.t0)
        elif self.state == "exit":
            R = self.target_r * (1 - _smooth((t - self.t0) / c["ramp_s"]))
            a = self._exit_phase + w * (t - self.t0)
        else:
            return 0.0, 0.0, 0.0
        R = min(R, c["max_radius_mm"])
        return R, abs(w) * R, a

    def _radius(self):
        return min(self.target_r + self.r_corr, self.cfg["max_radius_mm"])

    @property
    def line_r(self):
        """Ball-centre radius at which the lap standard is just met, mm."""
        r = self.cfg["diameter_mm"] / 2
        if self.cfg["measure"] == "edge":
            r -= self.ball_r
        return r

    @property
    def target_r(self):
        """Radius the ball's centre should run on, mm: edge_margin_mm outside the line."""
        return self.line_r + self.cfg["edge_margin_mm"]

    def reference(self, t):
        """Position, velocity, acceleration of the setpoint at time t, offsets from the centre in mm."""
        if self.state not in ("circle", "exit"):
            return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
        h = 0.01
        p0, pm, pp = self._pos(t), self._pos(t - h), self._pos(t + h)
        v = ((pp[0] - pm[0]) / (2 * h), (pp[1] - pm[1]) / (2 * h))
        a = ((pp[0] - 2 * p0[0] + pm[0]) / (h * h), (pp[1] - 2 * p0[1] + pm[1]) / (h * h))
        return p0, v, a

    # ---- state machine, once per control step ----------------------------------------------------------------
    def step(self, now, ball_mm, vel_mm, valid, ball_r_mm=None):
        """ball_mm: the measured ball offset from the centre (mm); vel_mm its velocity (mm/s)."""
        c = self.cfg
        self._walk_corrections(now)
        if self.state == "settle" and not valid:      # no ball yet (e.g. just started): keep waiting for one
            self.still_since = None
            self.message = "waiting for the ball..."
            return
        if self.state in ("countdown", "circle"):
            if not valid:
                self.lost_since = self.lost_since or now
                if now - self.lost_since > c["lost_abort_s"]:
                    self.log(f"[TRAJ] ball lost for {c['lost_abort_s']} s in {self.state}: back to the centre")
                    self.lost_since = None
                    self._enter("center", now)
                    self._write_mode("center")
                return
            self.lost_since = None

        if self.state == "settle":
            if ball_r_mm:
                self._ball_rs = (self._ball_rs + [ball_r_mm])[-100:]
            d = math.hypot(*ball_mm)
            sp = math.hypot(*vel_mm) if vel_mm else 0.0
            if d <= c["settle_mm"] and sp <= c["settle_speed_mm_s"]:
                self.still_since = self.still_since or now
                if now - self.still_since >= c["settle_s"]:
                    if len(self._ball_rs) >= 20:
                        self.ball_r = sorted(self._ball_rs)[len(self._ball_rs) // 2]
                    self.log(f"[TRAJ] ball still at {d:.1f} mm from the centre, ball radius {self.ball_r:.1f} mm: "
                             f"countdown")
                    self._enter("countdown", now)
            else:
                self.still_since = None
            self.message = "balancing at the centre..."
        elif self.state == "countdown":
            left = c["countdown_s"] - (now - self.t0)
            if left <= 0:
                self.phase0 = math.atan2(ball_mm[1], ball_mm[0]) if math.hypot(*ball_mm) > 1.0 else 0.0
                self._enter("circle", now)
                self.laps_done, self.tries, self._ang_prev, self._ang_total, self._lap_xy = 0, 0, None, 0.0, []
                self.lap_stats = []
                self.log(f"[TRAJ] GO: {c['laps']} laps, {c['diameter_mm']:.0f} mm circle ({c['measure']}), ball centre "
                         f"radius {self.target_r:.1f} mm, period {c['period_s']} s")
            self.message = str(max(1, math.ceil(left)))
        elif self.state == "circle":
            self._count(now, ball_mm)
            if self.laps_done >= c["laps"] or self.tries >= c["laps"] * c["max_tries_factor"]:
                self.log(f"[TRAJ] {self.laps_done} laps met the standard in {self.tries} tries: back to the centre")
                self._to_exit(now)
                self._write_mode("center")
            self.message = f"laps {self.laps_done}/{c['laps']} (tries {self.tries})"
        elif self.state == "exit":
            if now - self.t0 >= c["ramp_s"]:
                self._enter("center", now)
                self._summary()
            self.message = f"done: {self.laps_done} laps in {self.tries} tries"
        else:
            self.message = ""

    def _count(self, now, ball_mm):
        c = self.cfg
        r = math.hypot(*ball_mm)
        if now - self.t0 < c["ramp_s"]:          # radius still growing: laps count from the full circle
            self._ang_prev = math.atan2(ball_mm[1], ball_mm[0])
            return
        self._lap_xy.append(ball_mm)
        if r < 10.0:                              # too close to the centre for a meaningful angle
            return
        a = math.atan2(ball_mm[1], ball_mm[0])
        if self._ang_prev is not None:
            d = (a - self._ang_prev + math.pi) % (2 * math.pi) - math.pi
            self._ang_total += d * c["direction"]
        self._ang_prev = a
        if self._ang_total >= 2 * math.pi * (self.tries + 1):
            self.tries += 1
            xy = self._lap_xy
            rs = [math.hypot(px, py) for px, py in xy]
            mean = sum(rs) / len(rs)
            rms = math.sqrt(sum((x - self.target_r) ** 2 for x in rs) / len(rs))
            outside = sum(r >= self.line_r for r in rs) / len(rs)
            ok = outside >= c["min_outside"]
            self.laps_done += int(ok)
            self.lap_stats.append((self.tries, mean, rms, 2 * (mean + self.ball_r), outside, ok))
            # The ball's own circle this lap: its centre is the mean position over the lap, its radius the mean
            # distance from that centre. Move the setpoint circle by what was missed (adapt = fraction per lap).
            ox = sum(p[0] for p in xy) / len(xy)
            oy = sum(p[1] for p in xy) / len(xy)
            self.last_lap_centre = (ox, oy)          # main.py's orbit control corrects its plate bias from this
            rb = sum(math.hypot(px - ox, py - oy) for px, py in xy) / len(xy)
            g = c["adapt"] if c["control"] == "track" else 0.0
            self._r_goal = min(max(self._r_goal + g * (self.target_r - rb), -15.0), 15.0)
            cx, cy = self._c_goal[0] - g * ox, self._c_goal[1] - g * oy
            n = math.hypot(cx, cy)
            self._c_goal = (cx, cy) if n <= 10.0 else (cx * 10.0 / n, cy * 10.0 / n)
            self.log(f"[TRAJ] try {self.tries}: {'COUNTS' if ok else 'does not count'} ({outside:.0%} outside the line, "
                     f"need {c['min_outside']:.0%}; {self.laps_done}/{c['laps']}), mean radius {mean:.1f} mm "
                     f"(edge circle {2 * (mean + self.ball_r):.0f} mm), "
                     f"rms error {rms:.1f} mm, "
                     f"min {min(rs):.1f} max {max(rs):.1f}; ball circle r {rb:.1f} centre ({ox:+.1f},{oy:+.1f}) "
                     f"-> setpoint r {min(self.target_r + self._r_goal, c['max_radius_mm']):.1f} "
                     f"centre ({self._c_goal[0]:+.1f},{self._c_goal[1]:+.1f})")
            self._lap_xy = []

    def _summary(self):
        if self.lap_stats:
            m = sum(s[1] for s in self.lap_stats) / len(self.lap_stats)
            e = math.sqrt(sum(s[2] ** 2 for s in self.lap_stats) / len(self.lap_stats))
            self.log(f"[TRAJ] run done: {self.laps_done} laps counted of {len(self.lap_stats)} tries, mean radius {m:.1f} mm (centre circle "
                     f"{2 * m:.0f} mm, edge circle {2 * (m + self.ball_r):.0f} mm), rms error {e:.1f} mm")

    def _write_mode(self, mode):
        """Put the file back to center after a run, so the next edit to "circle" starts a new one."""
        try:
            data = json.loads(self.path.read_text())
            data["mode"] = mode
            self.path.write_text(json.dumps(data, indent=2) + "\n")
            self._mtime = self.path.stat().st_mtime
        except (OSError, ValueError) as e:
            self.log(f"[TRAJ] could not set mode {mode} in {self.path}: {e}")


def orbit_accel(p, v, R, vstar, ang_ref, direction, kr, dr, kt, ki_r=0.0, r_int=0.0):
    """Acceleration (mm/s^2, image axes) that makes the circle of radius R round the centre an attracting orbit
    travelled at speed vstar: in polar coordinates round the centre
        radial      a_r = -kr (r - R) - dr v_r - v_t^2 / r     (spring to the circle + the centripetal pull)
        tangential  a_t =  kt (vstar - v_t)                    (speed along the circle)
    r_int: the integral of (r - R) over time (mm*s), kept by the caller.
    p, v: ball position (mm, from the centre) and velocity (mm/s). Unlike tracking a moving point, a ball that
    is late or early is not pulled across the circle: phase is free, only radius and speed are controlled."""
    r = math.hypot(p[0], p[1])
    if r > 3.0:
        er = (p[0] / r, p[1] / r)
    else:                                   # near the centre the radial direction is undefined: use the reference's
        er = (math.cos(ang_ref), math.sin(ang_ref))
        r = max(r, 3.0)
    et = (-er[1] * direction, er[0] * direction)
    vr = v[0] * er[0] + v[1] * er[1]
    vt = v[0] * et[0] + v[1] * et[1]
    ar = -kr * (r - R) - ki_r * r_int - dr * vr - (vt * vt) / r
    at = kt * (vstar - vt)
    return ar * er[0] + at * et[0], ar * er[1] + at * et[1]
