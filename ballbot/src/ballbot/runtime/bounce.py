"""Bounce mode (BALLBOT_MODE=bounce): the user holds the ball above the plate, the stream says when the
ball is tracked ("OK - release"), the user lets go, and the plate kicks up at each predicted impact to
keep the ball bouncing, tilting a little at each kick to steer the landing point back to the centre.

Physics (docs/bounce-plan.md):
  - Ball height from its image radius: the camera is under the plate looking up, a ball further away
    looks smaller. z = D (r_rest / r - 1) mm above the resting ball, D = camera -> resting ball centre.
  - Free flight: z(t) = a + b t - g t^2 / 2. With g known, a and b come from a least-squares line fit
    of z + g t^2 / 2 against t over the frames since the last impact.
  - Impact: v_out = e v_in + (1 + e) u, u = the plate's upward speed at the impact. e ~ 0.65-0.7 here
    (a 15 cm drop bounces ~4 times), so without kicks the ball dies.
  - The plate's kick: command h_top at t_cmd; it moves fastest ~lead_s (0.23 s, measured 2026-12-07)
    later. So the kick for the next impact is sent at t_impact - lead_s, which is usually before the
    ball has even reached its apex: the next impact is predicted from the last one (impact time +
    2 v_out / g), then refined from the flight fit while there is still time.
  - Kick or not: only when the predicted rebound without a kick would fall short of target_apex_mm.
  - Steering (mirror law): at the kick, tilt the plate so the impact changes the horizontal velocity
    from v_h to v_des = k (centre - landing point) / T_next: tilt ~ |dv| / ((1 + e) v_in), towards dv.

States: WAIT (no ball, or ball resting -> balance PID) -> READY (ball held in the air, tracked: "OK -
release") -> FLIGHT (falling/bouncing, kicks) -> END (lost or stopped; back to WAIT after end_s).

config/bounce.json is hot-reloaded. Every frame goes to BALLBOT_BOUNCE_LOG (default /tmp/bounce.csv).
"""
import json
import math
import os
import time
from collections import deque
from pathlib import Path

G = 9810.0  # mm/s^2

DEFAULTS = {
    "h_rest": 8.26,           # levelled balance height (calibration.json)
    "h_base": 6.8,            # plate height between kicks, cm
    "h_top": 9.5,             # kick top, cm (max tilt there 5.5 deg; 1.4 deg at 10 cm)
    "lead_s": 0.23,           # command -> fastest upward plate motion
    "up_s": 0.15,             # how long h_top is commanded
    "e": 0.7,
    "u_kick_mm_s": 300.0,     # plate speed at a well-timed kick (0.15-0.45 m/s measured)
    "target_apex_mm": 120.0,  # wanted bounce height (ball bottom above the plate)
    "D_mm": 60.0,             # camera -> centre of the ball resting on the plate at h_base, set so that the
                              # held ball (r ~9.5 px) reads ~85 mm, the user's 70-100 mm
    "r_rest_px": 23.1,        # image radius of the ball resting on the plate at h_base
    "optical_center_px": [133.5, 75.0],
    "ready_frames": 15,       # frames the held ball is seen steadily before "OK - release"
    "hand_z_mm": [65.0, 110.0],  # the ball held in the fingertips is this high (user: ~70-100 mm); with
                              # D 60 that is r 8.3-11.0 px (measured 8.6-11.9; a fist reads 12-16)
    "ready_min_mm": 30.0,     # "in the air" = this high
    "drop_v_mm_s": 400.0,     # falling faster than this (6-frame slope) = released
    "drop_dz_mm": 40.0,       # ... and this far below where it was held (z noise ~ +-10 mm at 15 cm)
    "min_impact_v_mm_s": 300.0,  # an impact needs this landing speed (= 4.6 mm drop)
    "drop_height_mm": 150.0,  # assumed first fall when too little of it was seen
    "impact_rise_mm": 6.0,    # z must rise this much above its minimum to call an impact
    "impact_max_mm": 25.0,    # ... and the minimum must be this low
    "min_flight_s": 0.08,
    "late_ok_s": 0.06,        # still kick when this late
    "tilt_k": 0.5,            # fraction of the landing error removed per bounce
    "tilt_max_deg": 3.0,
    "lost_s": 0.4,
    "rest_s": 0.6,            # z below impact_max_mm without bounces for this long = stopped
    "end_s": 2.0,
    "base_level": [3.5, 0.5, -4.2],  # servo offsets learnt at h_base 6.8 (kick.py, 2026-12-07)
}


def _fit_flight(samples):
    """samples: (t, z). Fit z = a + b t - g t^2/2 (t relative to samples[0]). Returns (t0, a, b) or None."""
    if len(samples) < 3:
        return None
    t0 = samples[0][0]
    ts = [t - t0 for t, _ in samples]
    ys = [z + 0.5 * G * t * t for t, (_, z) in zip(ts, samples)]
    n = len(ts)
    mt, my = sum(ts) / n, sum(ys) / n
    stt = sum((t - mt) ** 2 for t in ts)
    if stt < 1e-6:
        return None
    b = sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / stt
    a = my - b * mt
    return t0, a, b


def _landing_time(fit, z_c):
    """Time (absolute) when the fitted flight comes down to height z_c, or None."""
    t0, a, b = fit
    # a + b t - g/2 t^2 = z_c  ->  g/2 t^2 - b t + (z_c - a) = 0, later root
    disc = b * b - 2 * G * (z_c - a)
    if disc < 0:
        return None
    return t0 + (b + math.sqrt(disc)) / G


class Bouncer:
    def __init__(self, path, log_path=None):
        self.path = Path(path)
        self.cfg = dict(DEFAULTS)
        self._mtime = None
        self.reload(force=True)
        self.state = "WAIT"
        self.message = "hold the ball above the plate"
        self.count = 0
        self.best = 0
        self.h = self.cfg["h_base"]
        self.t_state = time.perf_counter()
        self._ready_n = 0
        self.flight = []              # (t, z) since the last impact
        self.xy = []                  # (t, x_mm, y_mm) plane coordinates since the last impact
        self.z_min = None
        self.t_last_seen = None
        self.t_last_impact = None
        self.plan = None              # next impact: {"idx", "t", "v_in", "kick", "cmd"}
        self.fired = set()            # impacts a kick has been sent (or skipped) for
        self.kick_end_t = None
        self.kick_u = (0.0, 0.0)
        self.z = None
        self.event = ""
        lp = log_path or os.getenv("BALLBOT_BOUNCE_LOG", "/tmp/bounce.csv")
        self.log = open(lp, "w", buffering=1)
        self.log.write("t,state,valid,x,y,r,z,xmm,ymm,h,ux,uy,t_next,kick_cmd_t,count,event\n")

    # ---------------------------------------------------------------- config
    def reload(self, force=False):
        try:
            m = self.path.stat().st_mtime
        except OSError:
            return
        if not force and m == self._mtime:
            return
        self._mtime = m
        try:
            cfg = dict(DEFAULTS)
            cfg.update(json.loads(self.path.read_text()))
        except (OSError, ValueError) as e:
            print(f"[BOUNCE] {self.path} not applied: {e}", flush=True)
            return
        self.cfg = cfg
        print(f"[BOUNCE] {cfg}", flush=True)

    def offsets(self):
        """Extra servo offsets: the base levelling, scaled by how far below h_rest the plate is."""
        c = self.cfg
        span = c["h_rest"] - c["h_base"]
        f = 0.0 if span <= 1e-6 else min(max((c["h_rest"] - self.h) / span, 0.0), 1.0)
        return [f * v for v in c["base_level"]]

    # ---------------------------------------------------------------- helpers
    def _set(self, state, now, msg=None):
        if state != self.state:
            print(f"[BOUNCE] {self.state} -> {state}  bounces={self.count}", flush=True)
        self.state, self.t_state = state, now
        if msg is not None:
            self.message = msg

    def hand_r_range(self):
        """Image radius range of the held ball (hand_z_mm), for the detector's size window."""
        c = self.cfg
        lo, hi = c["hand_z_mm"]
        return (c["r_rest_px"] * c["D_mm"] / (c["D_mm"] + hi), c["r_rest_px"] * c["D_mm"] / (c["D_mm"] + lo))

    def _height(self, r):
        c = self.cfg
        return c["D_mm"] * (c["r_rest_px"] / r - 1.0)

    def _plane(self, x, y, z, mm_per_px, setpoint):
        """Image point of a ball at height z -> plate-plane mm relative to the setpoint (perspective: a
        higher ball's image is pulled towards the optical axis by D / (D + z))."""
        c = self.cfg
        ox, oy = c["optical_center_px"]
        s = (c["D_mm"] + max(z, 0.0)) / c["D_mm"]
        px, py = ox + (x - ox) * s, oy + (y - oy) * s
        return (px - setpoint[0]) * mm_per_px, (py - setpoint[1]) * mm_per_px

    def _reset_flight(self):
        self.flight.clear()
        self.xy.clear()
        self.z_min = None

    def _horizontal(self):
        """(position mm, velocity mm/s) of the ball in the plate plane, from the frames since the last impact."""
        pts = self.xy[-8:]
        if len(pts) < 2:
            return (pts[-1][1], pts[-1][2]) if pts else (0.0, 0.0), (0.0, 0.0)
        t0 = pts[0][0]
        ts = [p[0] - t0 for p in pts]
        mt = sum(ts) / len(ts)
        stt = sum((t - mt) ** 2 for t in ts) or 1e-6
        out = []
        for k in (1, 2):
            vs = [p[k] for p in pts]
            mv = sum(vs) / len(vs)
            out.append(sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / stt)
        return (pts[-1][1], pts[-1][2]), (out[0], out[1])

    def _plan_from(self, t_imp, v_in, idx, kicked):
        """Impact idx at t_imp with speed v_in (kicked or not) -> predict impact idx+1 and its kick.
        Called as soon as impact idx is predicted well enough (not only once it has been seen), because
        the kick for idx+1 often has to be sent before impact idx can be detected."""
        c = self.cfg
        u = c["u_kick_mm_s"] if kicked else 0.0
        v_out = c["e"] * v_in + (1 + c["e"]) * u
        v_target = math.sqrt(2 * G * c["target_apex_mm"])
        kick = c["e"] * v_out < v_target                       # would fall short without a kick
        z_c = self._z_contact() if kick else 0.0
        t = _landing_time((t_imp, 0.0, v_out), z_c)
        self.plan = {"idx": idx + 1, "t": t, "v_in": v_out, "kick": kick,
                     "cmd": (t - c["lead_s"]) if (kick and t is not None) else None}

    def _z_contact(self):
        """Where a kicked plate meets the ball: about half way up the stroke, above the base."""
        c = self.cfg
        return 0.5 * (c["h_top"] - c["h_base"]) * 10.0

    @property
    def t_next(self):
        return self.plan["t"] if self.plan else None

    @property
    def kick_cmd_t(self):
        return self.plan["cmd"] if self.plan else None

    def _slope(self, pts):
        """Plain least-squares slope dz/dt (mm/s) of (t, z) points."""
        n = len(pts)
        mt = sum(p[0] for p in pts) / n
        mz = sum(p[1] for p in pts) / n
        stt = sum((p[0] - mt) ** 2 for p in pts)
        return 0.0 if stt < 1e-9 else sum((p[0] - mt) * (p[1] - mz) for p in pts) / stt

    # ---------------------------------------------------------------- main step
    def step(self, now, valid, x, y, r, mm_per_px, setpoint, pid_cmd):
        """pid_cmd = (ux, uy): the balance PID's tilt (sin, image axes). Returns (ux, uy, h)."""
        c = self.cfg
        self.event = ""
        z = self._height(r) if (valid and r) else None
        self.z = z
        if z is not None:
            self.t_last_seen = now
            xm, ym = self._plane(x, y, z, mm_per_px, setpoint)
        lost = self.t_last_seen is None or now - self.t_last_seen > c["lost_s"]
        ux, uy = 0.0, 0.0
        h = c["h_base"]

        if self.state == "WAIT":
            self.count = 0
            self.plan = None
            self.fired = set()
            if z is not None and z < c["impact_max_mm"]:
                ux, uy = pid_cmd                               # ball on the plate: balance it
                self.message = "ball on the plate: balancing. Pick it up to start"
                self._ready_n = 0
            elif z is not None and c["hand_z_mm"][0] <= z <= c["hand_z_mm"][1]:
                # the ball held in the fingertips (~15 cm up): a circle of that size, seen steadily
                self._ready_n += 1
                self.message = f"detecting... ({self._ready_n}/{c['ready_frames']})"
                if self._ready_n >= c["ready_frames"]:
                    self._set("READY", now, "OK - release the ball")
                    self._reset_flight()
                    self._r_hist = []
            else:
                self._ready_n = 0
                self.message = "detecting..."
        elif self.state == "READY":
            # Waiting for a falling ball: a track whose image radius keeps growing (coming closer).
            if z is not None:
                self.flight.append((now, z))
                self.xy.append((now, xm, ym))
                self.flight = self.flight[-6:]
                self.xy = self.xy[-6:]
                rs = self._r_hist = (getattr(self, "_r_hist", []) + [r])[-4:]
                # 4 frames, each bigger, +25 % overall (a 15 cm fall grows ~40 % in 4 frames near the
                # plate; a hand's or fist's radius jitters but does not grow steadily)
                growing = len(rs) == 4 and all(b > a for a, b in zip(rs, rs[1:])) and rs[-1] > 1.25 * rs[0]
                if growing or z < c["impact_max_mm"]:
                    self._set("FLIGHT", now, "ball falling")
                    self.event = "drop"
                    self.t_last_impact = None
                    self.z_min = None
                    self.plan = None
                    self._predict_descent(now)
            else:
                self._r_hist = []
                if lost and now - self.t_state > 0.3:
                    self._set("WAIT", now, "detecting...")
                    self._ready_n = 0
        elif self.state == "FLIGHT":
            if lost:
                self.best = max(self.best, self.count)
                self._set("END", now, f"lost the ball after {self.count} bounces (best {self.best})")
            elif z is not None:
                self.flight.append((now, z))
                self.xy.append((now, xm, ym))
                if self.z_min is None or z < self.z_min[1]:
                    self.z_min = (now, z)
                since = now - (self.t_last_impact if self.t_last_impact is not None else self.t_state - 1.0)
                impact = False
                if (self.z_min[1] < c["impact_max_mm"] and z > self.z_min[1] + c["impact_rise_mm"]
                        and since > c["min_flight_s"]):
                    t_imp = self.z_min[0]
                    before = [p for p in self.flight if p[0] < t_imp][-8:]
                    fit = _fit_flight(before)
                    v_in = -(fit[2] - G * (t_imp - fit[0])) if fit is not None else 0.0
                    if self.count == 0 and v_in < c["min_impact_v_mm_s"]:
                        v_in = math.sqrt(2 * G * c["drop_height_mm"])   # fall barely seen: assume the usual drop
                    if v_in >= c["min_impact_v_mm_s"]:
                        impact = True
                        idx = self.count + 1
                        kicked = idx in self.fired
                        self.count = idx
                        self.t_last_impact = t_imp
                        self.event = f"impact v_in={v_in:.0f} kicked={int(kicked)}"
                        print(f"[BOUNCE] #{idx} v_in={v_in:.0f} mm/s kicked={kicked}", flush=True)
                        self.message = f"bounces: {self.count}"
                        self.flight = [p for p in self.flight if p[0] > t_imp]
                        self.xy = [p for p in self.xy if p[0] > t_imp]
                        self.z_min = None
                        if (idx + 1) not in self.fired:          # correct the plan with what was seen
                            self._plan_from(t_imp, v_in, idx, kicked)
                    else:
                        self.z_min = (now, z)                   # noise / resting: not an impact
                if not impact:
                    self._predict_descent(now)
                # stopped bouncing: low for rest_s
                n_rest = int(c["rest_s"] * 50)
                if len(self.flight) >= n_rest and all(p[1] < c["impact_max_mm"] for p in self.flight[-n_rest:]):
                    self.best = max(self.best, self.count)
                    self._set("END", now, f"stopped after {self.count} bounces (best {self.best})")
            # fire the kick for the planned impact
            p = self.plan
            if (self.state == "FLIGHT" and p and p["cmd"] is not None and p["idx"] not in self.fired
                    and p["idx"] <= self.count + 2 and now >= p["cmd"]):
                self.fired.add(p["idx"])
                if now - p["cmd"] <= c["late_ok_s"]:
                    self.kick_end_t = now + c["up_s"]
                    self.kick_u = self._steer(now)
                    self.event = (self.event + " " if self.event else "") + f"kick#{p['idx']} late={now - p['cmd']:.3f}"
                    # chain: plan the impact after this one already, assuming this kick lands
                    self._plan_from(p["t"], p["v_in"], p["idx"], True)
                else:
                    self.event = (self.event + " " if self.event else "") + f"kick#{p['idx']} skipped (late)"
                    self._plan_from(p["t"], p["v_in"], p["idx"], False)
            if self.kick_end_t is not None and now < self.kick_end_t:
                h = c["h_top"]
                ux, uy = self.kick_u
            else:
                self.kick_end_t = None
        elif self.state == "END":
            if z is not None and z < c["impact_max_mm"]:
                ux, uy = pid_cmd
            if now - self.t_state > c["end_s"]:
                self._set("WAIT", now)
                self._ready_n = 0

        self.h = h
        self._log(now, valid, x, y, r, z, ux, uy)
        return ux, uy, h

    def _predict_descent(self, now):
        """While the ball is in the air and the planned impact has no kick sent yet, re-predict that impact
        from this flight (needs a few frames)."""
        c = self.cfg
        p = self.plan
        idx = self.count + 1
        if p and p["idx"] != idx:
            return                                  # the plan already looks past the coming impact
        if idx in self.fired or len(self.flight) < 4:
            return
        fit = _fit_flight(self.flight[-10:])
        if fit is None:
            return
        kick = p["kick"] if p else False
        z_c = self._z_contact() if kick else 0.0
        t = _landing_time(fit, z_c)
        if t is None or t < now:
            return
        v_in = -(fit[2] - G * (t - fit[0]))
        if p is None:                               # first fall: the first impact is not kicked
            self.plan = {"idx": idx, "t": t, "v_in": v_in, "kick": False, "cmd": None}
            self._plan_from(t, v_in, idx, False)    # ... plan the second already
            return
        self.plan = {"idx": idx, "t": t, "v_in": v_in, "kick": kick,
                     "cmd": (t - c["lead_s"]) if kick else None}

    def _steer(self, now):
        """Tilt for the kick (sin(tilt) along image axes): mirror law towards the centre."""
        c = self.cfg
        if not self.xy or self.t_next is None:
            return 0.0, 0.0
        (px, py), (vx, vy) = self._horizontal()
        dt = max(self.t_next - now, 0.0)
        lx, ly = px + vx * dt, py + vy * dt                      # predicted landing point, mm from centre
        T = 2 * math.sqrt(2 * G * c["target_apex_mm"]) / G       # next flight time at the target height
        vdx, vdy = -c["tilt_k"] * lx / T, -c["tilt_k"] * ly / T
        dvx, dvy = vdx - vx, vdy - vy
        v_in = (self.plan or {}).get("v_in") or 1000.0
        s = math.hypot(dvx, dvy) / ((1 + c["e"]) * v_in)
        s = min(s, math.sin(math.radians(c["tilt_max_deg"])))
        n = math.hypot(dvx, dvy)
        if n < 1e-6:
            return 0.0, 0.0
        return s * dvx / n, s * dvy / n

    def _log(self, now, valid, x, y, r, z, ux, uy):
        xm = ym = ""
        if self.xy and self.xy[-1][0] == now:
            xm, ym = f"{self.xy[-1][1]:.1f}", f"{self.xy[-1][2]:.1f}"
        self.log.write(f"{now:.4f},{self.state},{int(bool(valid))},{x},{y},{(r or 0):.2f},"
                       f"{'' if z is None else f'{z:.1f}'},{xm},{ym},{self.h:.2f},{ux:.4f},{uy:.4f},"
                       f"{'' if self.t_next is None else f'{self.t_next:.4f}'},"
                       f"{'' if self.kick_cmd_t is None else f'{self.kick_cmd_t:.4f}'},{self.count},{self.event}\n")


def watch(bouncer, period_s=1.0):
    while True:
        time.sleep(period_s)
        bouncer.reload()
