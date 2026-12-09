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

Four drives (bounce.json "drive"):
  - "push" (default since 2026-12-08): one latched push per impact, sent early by the plate's delay.
    The first contact gets none (nothing is known in time); every contact from the second on gets one.
    At every frame the times of the next two impacts are predicted (see _push_predict): the flight under
    way fitted as a free fall (rising frames included, so the estimate is there ~60 ms after an impact
    is seen), blended with "last impact + expected flight time" while the fit is still short, and the
    impact after that from the ratio of successive flight times learnt on this attempt. For impact k
    the plate is told UP once, at t_k - push_lead_s, and DOWN once, at t_k + push_down_s (negative =
    before the contact: the plate answers ~80 ms late, so it is still rising at the contact and is back
    down sooner for the next push). Neither is taken back when the prediction moves, so
    the command cannot chatter (the "ramp" wave, re-decided every frame, flipped 20 times in 1.4 s on
    2026-12-08 and the plate stood still). When a flight is shorter than the lead, the push for the
    impact after the coming one is sent before the coming one has happened.
  - "ramp" (default): anchored on impacts. Nothing moves until the ball is falling. Each impact (the
    moment the ball looks biggest) gives the time of the next one: next = this + flight time, where the
    flight time comes from the fall before the first impact and, from then on, from the measured time
    between impacts (T_next = e T + c, c corrected after every bounce by the prediction's own error, so
    the estimate improves bounce by bounce). The plate moves in a triangle wave locked to the predicted
    impacts and sent one plate lag early, so it is rising through the middle of its travel when the
    ball lands (see _ramp_height). The speed added per bounce is then about constant and the bounce
    height settles by itself: v_in -> u (1 + e) / (1 - e).
    An impact is only seen ~0.13 s after it happened, so while a ball is coming down its landing time
    is also taken from the fall itself (the fit of this flight).
  - "sine" (default): the plate heaves open loop, h = sine_h_mid + sine_a_mm sin(2 pi sine_f_hz t), from
    READY on. A periodic command makes the 0.2-0.3 s between seeing the ball and the plate moving
    irrelevant: a ball dropped from about g / (8 f^2) locks onto the plate's period by itself when the
    impact falls while the plate moves up. Each impact's phase in the plate's motion (command phase - sine_lag_deg, the lag measured
    with tools/heave sine) is logged (event "phase="); sine_pll_gain > 0 shifts the sine at each impact so
    that the next impact, predicted from this one's speed, meets the plate at sine_impact_phase_deg.
    The steering tilt is computed at each impact for the next one and held through the flight.
  - "kick": event-timed kicks as described above.

Time: every measurement (z, x, y, impacts) carries the frame's sensor exposure time (t_meas, the same
monotonic clock as time.perf_counter); only "is it time to send this command" uses the loop's own time.

An impact counts only if the ball really flew: since the previous impact it must have been seen higher
than the plate can carry it (the plate's own travel + lift_margin_mm). Without this a ball riding the
heaving plate was counted as bouncing.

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
    "drive": "push",          # "push" = one latched push per impact (see the top); "ramp" = rise through each predicted impact, "sine" = open-loop sinusoidal
                              # heave, "kick" = event-timed kicks
    "ramp_h_lo": 7.4,         # cm; bottom of the wave, and where the plate waits: its first move is then up.
                              # (At 7.0 the ring is too big for the frame and the tracker loses it.)
    "ramp_stroke_mm": 19.0,   # commanded travel (7.4-9.3 cm; above that the plate cannot be levelled), more
                              # than the plate does in half a period on purpose: with a 16 mm command the
                              # servos slowed down near each end (60 mm/s recorded)
    "ramp_lag_s": 0.1,        # the plate is where it was told to be this much later: 78-92 ms measured with
                              # sines at 3-5 Hz, plus half a frame because the command changes once per frame.
                              # Simulation: 25 ms of error here halves the plate speed at impact.
    "ramp_speed_mm_s": 70.0,  # the plate's speed inside the wave, for the flight-time model and the
                              # "ball only rode the plate" test (recorded: 13 mm in 0.21 s)
    "release_dz_mm": 30.0,    # 3 frames going down by this much = released
    "ramp_period_s": 0.25,    # the bounce period the wave settles at (needs ~107 mm/s of plate at e 0.84)
    "e_plain": 0.75,          # flight after / flight before for an impact that got no push (rig: 0.27 s
                              # after a 0.36 s fall-equivalent)
    "steer_smooth": 0.5,      # share of the previous frame's tilt kept (the drift estimate is noisy)
    "ramp_adapt": 0.5,        # share of each flight-time prediction error put into c
    # Measured 2026-12-07 (tools/heave sine --h0 8.8, heave_fit; docs/bounce-plan.md): the plate follows the
    # command only above ~8.2 cm (below, it barely moves and not repeatably), so the sine sits at 8.8.
    # Real / commanded amplitude 0.75, 0.60, 0.51, 0.39, 0.33 and lag 99, 123, 140, 155, 171 deg at
    # 3, 4, 5, 6, 7 Hz, the same at 2.5 and 5 mm: the plate's peak speed is ~15 mm/s per mm commanded at
    # any of these frequencies. A bounce needs u = (g / 2f) (1 - e) / (1 + e) from the plate, less at a
    # higher frequency, hence 7 Hz (78 mm/s at e 0.8; 6 mm gives ~75-90).
    # 2026-12-07 after the first drops: e ~0.84 (rebound 71 from 100, same scale), so 5 Hz needs 85 mm/s;
    # 8 mm around 9.0 cm (8.2-9.8) gives ~120. Lower frequency = longer flights = more frames per bounce.
    "sine_h_mid": 9.0,        # cm
    "sine_a_mm": 8.0,         # commanded amplitude
    "sine_f_hz": 5.0,         # one bounce per period: apex g / (8 f^2) = 49 mm, impact speed g / (2 f)
    "sine_lag_deg": None,     # the plate's phase lag behind the command at sine_f_hz; None = from SINE_RESPONSE
    "sine_impact_phase_deg": 30.0,  # wanted phase of the PLATE's motion at the impact: 0 = rising through mid
                              # (fastest), 90 = top. Stable bouncing needs the plate rising and slowing: 0-90
    "sine_gain": None,        # plate's real amplitude / commanded amplitude at sine_f_hz; None = from SINE_RESPONSE
    "sine_pll_gain": 0.0,     # share of the predicted phase error removed per impact by shifting the sine
                              # (the first impact removes all of it); 0 = pure open loop
    "lift_margin_mm": 9.0,    # an impact counts only if the ball rose this far above the plate's own travel
    "h_rest": 8.26,           # levelled balance height (calibration.json)
    "h_base": 6.8,            # plate height between kicks, cm
    "h_top": 9.5,             # kick top, cm (max tilt there 5.5 deg; 1.4 deg at 10 cm)
    "lead_s": 0.23,           # command -> fastest upward plate motion
    "up_s": 0.15,             # how long h_top is commanded
    "e": 0.84,                # ping-pong ball on a 5 mm acrylic plate: ~0.9 on a rigid block (ITTF: 30 cm ->
                              # 24-26 cm), less the recoil of the ~100 g plate and its linkage; drops on
                              # this plate rebounded 49 from 74 (0.81) and 71 from 100 (0.84)
    "u_kick_mm_s": 300.0,     # plate speed at a well-timed kick (0.15-0.45 m/s measured)
    "target_apex_mm": 120.0,  # wanted bounce height (ball bottom above the plate)
    "D_mm": 93.0,             # camera -> centre of the resting ball in z = D (r_rest / r - 1). From a flight
                              # time: 0.30 s between two impacts = apex 110 mm, which read 71 mm with D 60
    "r_rest_px": 23.1,        # image radius of the ball resting on the plate at h_base
    "optical_center_px": [133.5, 75.0],
    "level_first": True,      # after a start, a ball must first rest on the plate until the level is learned
    "ready_frames": 3,        # frames a ball in the air is seen before READY (the ramp drive moves nothing
                              # until the ball falls, so READY only needs "there is a ball up there")
    "hand_z_mm": [40.0, 250.0],  # a ball this high above the plate may start an attempt (image radius
                              # ~6-15 px; held in the fingertips at ~15 cm it measured 7.8-11.9)
    "ready_min_mm": 30.0,     # "in the air" = this high
    "drop_v_mm_s": 400.0,     # falling faster than this (6-frame slope) = released
    "drop_dz_mm": 40.0,       # ... and this far below where it was held (z noise ~ +-10 mm at 15 cm)
    "min_impact_v_mm_s": 300.0,  # an impact needs this landing speed (= 4.6 mm drop)
    "drop_height_mm": 150.0,  # assumed first fall when too little of it was seen
    "impact_rise_mm": 9.0,    # z must rise this much above its minimum to call an impact
    "impact_max_mm": 38.0,    # ... and the minimum must be this low
    "min_flight_s": 0.08,
    "late_ok_s": 0.06,        # still kick when this late
    "tilt_k": 0.5,            # fraction of the landing error removed per bounce
    "tilt_max_deg": 7.0,
    "lost_s": 0.4,
    "rest_s": 0.6,            # z below impact_max_mm without bounces for this long = stopped
    "end_s": 2.0,
    "base_level": [3.5, 0.5, -4.2],  # servo offsets learnt at h_base 6.8 (kick.py, 2026-12-07)
    # "push" drive (heights: ramp_h_lo and ramp_stroke_mm above)
    "push_lead_s": 0.17,      # UP command -> the plate rising at speed. Measured 2026-12-08 from rest (ring
                              # against the command): first motion 115-135 ms after the command, half of
                              # its rise ~185 ms after it
    "push_dead_s": 0.12,      # command -> first motion: an UP that could only be sent later than this is not sent
    "lash": "model",          # how the legs' lost motion is taken out (controller.py): model | take_up | none
    "push_down_s": -0.03,     # the DOWN command, relative to the predicted contact (negative = before it), and at
                              # the latest half a flight after its UP; never sooner than push_min_up_s after UP.
                              # 2026-12-09, flights of 0.22-0.4 s, flight time / the one before:
                              #   +0.04 (UP held ~140 ms): 0.85-0.88, plate 45-56 mm/s at the contact, and still
                              #         3-5 mm up when the next UP went out
                              #   -0.03 (UP held ~92 ms):  0.93-0.95, plate 64-75 mm/s (other room, other level)
                              # (docs/runs/2026-12-09-bounce-down-level, 2026-12-09-bounce-new-room)
    "push_min_up_s": 0.08,    # an UP command lasts at least this long
    "push_min_down_s": 0.15,  # an UP goes out only when the plate has been told DOWN at least this long before;
                              # otherwise that contact gets no push and the plate stays down for the next one.
                              # 2026-12-09 (both runs, 130 pushes): UP held 80-140 ms, the plate's travel by
                              # the time since the DOWN before it: < 60 ms 1-2 mm (21 of 42 under 2 mm),
                              # 60-100 ms ~2 mm (12 of 24), 100-150 ms 4-6 mm (7 of 28), > 150 ms 4-6 mm
                              # (3 of 36): the plate had not come down and turned round (lost motion) yet,
                              # and the next 90 ms UP was used up by the delay before it moved
    # The level at the waiting height, measured at every start (user, 2026-12-09: the plate tilted the moment it
    # went down from the levelling height; a fixed tilt added there, fly_bias_u, was 1.7 deg off a few hours
    # later: with no steering the ball got +0.9 / -1.4 deg at every contact, 43 of 48 landings on one side).
    # After the level is learned at h_rest the plate goes down to the waiting height with the ball still
    # balanced on it, and the tilt that holds the ball still there (down_u) is learned the same way. It is
    # added to every command that is not the balance PID's own. The plate then stays down: the ball is
    # picked up from the height it will be dropped on.
    "down_level": True,
    "down_speed_mm_s": 10.0,  # the way down with the ball on the plate
    "down_settle_s": 1.0,     # after arriving, before the level is read
    "steer_freeze_s": 0.10,   # the tilt is held from this long before the predicted contact (the plate's delay)
}


# The plate's measured heave response (docs/bounce-plan.md): f Hz -> (real / commanded amplitude, lag deg)
SINE_RESPONSE = ((3.0, 0.75, 99.0), (4.0, 0.60, 123.0), (5.0, 0.51, 140.0), (6.0, 0.39, 155.0), (7.0, 0.33, 171.0))


def sine_response(f):
    """(gain, lag_deg) at f Hz, interpolated in the measured table (held at its ends)."""
    t = SINE_RESPONSE
    if f <= t[0][0]:
        return t[0][1], t[0][2]
    for (f0, g0, l0), (f1, g1, l1) in zip(t, t[1:]):
        if f <= f1:
            k = (f - f0) / (f1 - f0)
            return g0 + k * (g1 - g0), l0 + k * (l1 - l0)
    return t[-1][1], t[-1][2]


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


def _fit_gravity(samples):
    """Free fit z = a + b t - g' t^2 / 2 of a flight's samples; returns g' (mm/s^2) or None. A flight is
    a free fall, so g' / 9810 is the error of the height scale (D_mm): the scale check that needs no ruler."""
    if len(samples) < 5:
        return None
    t0 = samples[0][0]
    ts = [t - t0 for t, _ in samples]
    n = len(ts)
    S = [sum(t ** k for t in ts) for k in range(5)]
    Y = [sum(z * t ** k for t, (_, z) in zip(ts, samples)) for k in range(3)]
    # normal equations of z = a + b t + c t^2
    M = [[S[0], S[1], S[2], Y[0]], [S[1], S[2], S[3], Y[1]], [S[2], S[3], S[4], Y[2]]]
    for i in range(3):
        piv = M[i][i]
        if abs(piv) < 1e-12:
            return None
        for j in range(i + 1, 3):
            f = M[j][i] / piv
            M[j] = [a - f * b for a, b in zip(M[j], M[i])]
    c2 = M[2][3] / M[2][2] if abs(M[2][2]) > 1e-12 else None
    return None if c2 is None else -2.0 * c2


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
        self.r_rest = self.cfg["r_rest_px"]   # learnt while the ball rests on the plate (WAIT)
        self._r_cfg = self.cfg["r_rest_px"]
        self._rest_r = deque(maxlen=30)
        self._rest_u = deque(maxlen=30)
        self.level_ok = False                 # level learned from a resting ball since the start
        self._level_n = 0
        self.level_stamp = 0                  # counts the steady windows since the level was learned
        self._level_prev = None
        self.level_u = (0.0, 0.0)             # tilt (sin, image axes) that holds a resting ball still at this height
        self.down_ok = False                  # level learned at the waiting height since the start
        self.down_u = (0.0, 0.0)              # tilt (sin, image axes) that holds a resting ball still there
        self._down_u = deque(maxlen=30)
        self._down_means = []                 # the steady windows' means that agree so far
        self._down_t0 = None                  # when the plate arrived at the waiting height
        self._h_carry = None                  # height on the way down with the ball (cm)
        self._carry_t = 0.0
        self._h_bal = self.cfg["h_rest"]      # height the ball was last balanced at
        self.t_sine0 = 0.0                    # the commanded sine's zero phase (rising through mid)
        self.z_max = None                     # highest z since the last impact
        self.steer_until = None
        self._z_hold = 150.0                  # where the ball was held before the release, mm
        self._ramp_reset()
        lp = log_path or os.getenv("BALLBOT_BOUNCE_LOG", "/tmp/bounce.csv")
        self.log = open(lp, "w", buffering=1)
        self.log.write("t,state,valid,x,y,r,z,xmm,ymm,h,ux,uy,t_next,kick_cmd_t,count,event,t_meas\n")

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
        g, lag = sine_response(cfg["sine_f_hz"])
        if cfg["sine_gain"] is None:
            cfg["sine_gain"] = g
        if cfg["sine_lag_deg"] is None:
            cfg["sine_lag_deg"] = lag
        if hasattr(self, "_r_cfg") and cfg["r_rest_px"] != self._r_cfg:
            self.r_rest = self._r_cfg = cfg["r_rest_px"]       # edited in the file: drop the learnt value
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
        return (self.r_rest * c["D_mm"] / (c["D_mm"] + hi), self.r_rest * c["D_mm"] / (c["D_mm"] + lo))

    def _height(self, r):
        c = self.cfg
        return c["D_mm"] * (self.r_rest / r - 1.0)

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
        self.z_max = None

    @property
    def sine(self):
        return self.cfg["drive"] == "sine"

    @property
    def ramp(self):
        """The drives anchored on predicted impacts (they share the steering and the idle height)."""
        return self.cfg["drive"] in ("ramp", "push")

    @property
    def push(self):
        return self.cfg["drive"] == "push"

    def height_at(self, t):
        """The height the drive will command at time t (>= now) if nothing new is seen: the plan ahead."""
        if self.state != "FLIGHT":
            return self.h
        if self.push:
            return self._push_height(t, False)
        if self.ramp:
            return self._ramp_height(t) if self.ramp_targets else self.h
        return self._h_sine(t) if self.sine else self.h

    def _h_idle(self):
        if self.ramp:
            return self.cfg["ramp_h_lo"]
        return self.cfg["sine_h_mid"] if self.sine else self.cfg["h_base"]

    # ---- ramp drive ----
    def _ramp_reset(self):
        c = self.cfg
        self.ramp_c = 2 * (1 + c["e"]) * 0.8 * c["ramp_speed_mm_s"] / G     # flight time a rise adds: T_next = e T + c
        self.T_pred = None                         # predicted duration of the flight now under way
        self.T_made = None                         # ... as predicted before it started (to score it)
        self.ramp_targets = ()
        self._t_prev_impact = None
        # push drive
        self.push_log = {}                         # impact index -> {"up", "dn": command times, "t_hat": predicted impact when UP was sent}
        self._t_hat = {}                           # impact index -> predicted time, the latest
        self._rho = c["e"]                         # flight time / the flight time before it, learnt
        self._T_before = None                      # duration of the flight that ended at the last impact
        self._z_imp = 0.0                          # ball height read at the last impact (landing level)
        self._frozen = None                        # (impact index, time): a prediction no longer revised
        self._steer_frozen = None                  # impact index whose tilt is being held

    # ---- push drive ----
    def _push_predict(self, now):
        """{k: predicted time} for the next two impacts, k = count + 1 and count + 2."""
        c = self.cfg
        k = self.count + 1
        t_last = self.t_last_impact
        f = self.flight
        fr = self._frozen
        if fr is not None and fr[0] == k:
            # Close to its landing the prediction is left alone: the frames around an impact are not a
            # free fall. Unless the ball is plainly still on its way down after that time.
            still_falling = (len(f) >= 2 and f[-1][1] > c["impact_max_mm"] and f[-1][1] < f[-2][1]
                             and now > fr[1] + 0.03)
            if still_falling:
                self._frozen = fr = None
        if fr is not None and fr[0] == k:
            t_k = fr[1]
        else:
            prior = (t_last + self.T_pred) if (t_last is not None and self.T_pred) else None
            pts = f[-12:] if t_last is not None else f[-8:]
            t_fit, w = None, 0.0
            fit = _fit_flight(pts) if len(pts) >= 3 else None
            if fit is not None:
                tf = _landing_time(fit, self._z_imp if t_last is not None else 0.0)
                v_now = fit[2] - G * (pts[-1][0] - fit[0])
                if tf is not None and tf > pts[-1][0] - 0.03:
                    if t_last is None:
                        # the first fall: only once the ball is clearly coming down (frames of the hand before)
                        if v_now < -150.0:
                            t_fit, w = tf, 1.0
                    elif tf > t_last + c["min_flight_s"]:
                        # 3 frames (36 ms) give the take-off speed to ~170 mm/s = 35 ms of flight time,
                        # 5 frames to ~13 ms: the fit takes over from the prior as it grows
                        t_fit, w = tf, min(max((pts[-1][0] - pts[0][0] - 0.03) / 0.06, 0.0), 1.0)
            if t_fit is None or (w == 0.0 and prior is not None):
                t_k = prior
            elif prior is None:
                t_k = t_fit
            else:
                t_k = (1.0 - w) * prior + w * t_fit
            if t_k is None:
                return {}
            if now >= t_k - 0.02:
                self._frozen = (k, t_k)
        if t_last is not None:
            T_cur, rho = max(t_k - t_last, c["min_flight_s"]), self._rho
            self.T_pred = T_cur
        else:
            # the first fall counts as half a flight: from the hold height, or 15 cm when that was not seen
            T_cur, rho = 2.0 * math.sqrt(2.0 * max(self._z_hold, 40.0) / G), c["e"]
        return {k: t_k, k + 1: t_k + max(rho * T_cur, c["min_flight_s"])}

    def _push_impact(self, t_imp, v_in, z_imp):
        """An impact was seen: learn the flight-time ratio, predict this flight, score the push."""
        c = self.cfg
        if self._t_prev_impact is not None:
            T_obs = t_imp - self._t_prev_impact
        else:
            v = min(v_in, math.sqrt(2 * G * max(self._z_hold, 40.0)))
            T_obs = 2.0 * v / G                                 # the fall, as a whole flight
        if self._T_before:
            self._rho = min(max(0.5 * self._rho + 0.5 * T_obs / self._T_before, 0.6), 1.15)
        rho = self._rho if self._T_before else c["e"]
        self._T_before = T_obs
        self.T_pred = min(max(rho * T_obs, c["min_flight_s"]), 0.45)
        self._t_prev_impact = t_imp
        self._z_imp = z_imp
        self._frozen = None
        p = self.push_log.get(self.count)
        note = f" T={T_obs:.3f} rho={self._rho:.2f} next={self.T_pred:.3f}"
        if p is not None and p["up"] is not None:
            note += f" push: up {1000 * (t_imp - p['up']):.0f} ms before, predicted {1000 * (p['t_hat'] - t_imp):+.0f} ms off"
        elif self.count >= 2:
            note += " push: NONE" + ((" (plate resting)" if p.get("skip") else " (too late)") if p is not None else "")
        return note

    def _push_height(self, t, commit):
        """Commanded height at time t. commit=True (the control loop, t = now) latches the UP and DOWN
        commands as they fall due; commit=False only reads the plan (for the dashboard's look ahead)."""
        c = self.cfg
        lo = c["ramp_h_lo"]
        hi = lo + 0.1 * c["ramp_stroke_mm"]
        t_hat, high = self._t_hat, False
        for k in sorted(set(list(t_hat)) | set(list(self.push_log))):
            t_k = t_hat.get(k)
            p = self.push_log.get(k)
            if p is None:
                # the first contact gets no push; an impact already seen gets none after the fact
                # (a command can only go out with a frame, every 18 ms: sent when due within half of that)
                if k < 2 or k <= self.count or t_k is None or t < t_k - c["push_lead_s"] - 0.009:
                    continue
                late = t >= t_k - c["push_dead_s"] + 0.03        # the plate could not even start in time
                # the plate must be down and settled first: a push still up, or a DOWN too recent, = no push
                prev = [q for kk, q in self.push_log.items() if kk < k and q["up"] is not None]
                still_up = any(q["dn"] is None for q in prev)
                last_dn = max((q["dn"] for q in prev if q["dn"] is not None), default=None)
                rest = still_up or (last_dn is not None and t - last_dn < c["push_min_down_s"])
                skip = late or rest
                p = {"up": None if skip else t, "dn": t if skip else None, "t_hat": t_k, "skip": rest and not late}
                if commit:
                    self.push_log[k] = p
                    self.event += (f" up#{k} lead={t_k - t:.3f}" + (" TOO LATE" if late else "")) if not rest or late \
                        else f" skip#{k} (plate down {1000 * (t - last_dn) if last_dn is not None and not still_up else 0:.0f} ms)"
            if p["dn"] is not None:
                continue
            tk = t_k if t_k is not None else p["t_hat"]
            # The rise lasts at most half a flight, so that the plate is back down for the next one: the
            # stroke is fixed and the bounce is left to settle at the height this plate can keep up
            # (flights of 0.11-0.21 s at its 45-90 mm/s), where a longer rise would leave no way down.
            t_dn = min(tk + c["push_down_s"], p["up"] + 0.5 * (self.T_pred or 1.0))
            if t >= max(t_dn, p["up"] + c["push_min_up_s"]):
                if commit:
                    p["dn"] = t
                continue
            high = True
        return hi if high else lo

    def _ramp_predict(self, now):
        """Predicted times of the coming impact and of the one after it."""
        c = self.cfg
        t_last = self.t_last_impact
        tau = T_cur = None
        # This flight's own parabola (gravity known, so two unknowns): where it meets the plate again.
        # After an impact every frame of the flight counts, rising ones included: the estimate from the
        # impact speed alone was 30 ms late in simulation and the rise missed the ball. On the first
        # fall only once the ball is clearly coming down (the frames before are a hand).
        pts = self.flight[-12:] if t_last is not None else self.flight[-8:]
        if len(pts) >= 4:
            fit = _fit_flight(pts)
            if fit is not None:
                v_now = fit[2] - G * (pts[-1][0] - fit[0])
                t_fit = _landing_time(fit, 0.0)
                ok = (t_fit is not None and t_fit > pts[-1][0] and v_now < -150.0
                      and (t_last is None or t_fit > t_last + c["min_flight_s"]))
                if ok:
                    tau = t_fit
                    # this flight's duration: since the last impact, or (first fall) as if from a bounce
                    T_cur = (tau - t_last) if t_last is not None else 2 * (G * (tau - fit[0]) - fit[2]) / G
        if tau is None and t_last is not None and self.T_pred is not None:
            tau, T_cur = t_last + self.T_pred, self.T_pred
        if tau is None:
            return ()
        return (tau, tau + self._period_after(T_cur))

    def _period_after(self, T):
        """Predicted duration of the flight after one that lasted T.

        The rise must be commanded ~0.25 s before the impact it is for (camera 0.09 s, plate 0.1 s, half
        the rise), which is before the previous impact has even been seen, so everything rests on this
        prediction. "e T + c" with c adapted per bounce was off by +-40 ms on the rig (flights 0.27, 0.27,
        0.18; 0.30, 0.18; ...), against a window of +-T/4 = 65 ms. A bounce that is being driven settles
        at the wave's own period, so the prediction leans on that: half way between the last flight and
        ramp_period_s. A ball that lands early or late inside the window is still pushed and is pulled
        towards that period."""
        c = self.cfg
        T = min(max(T, 0.15), 0.38)
        return c["ramp_period_s"] + 0.5 * (T - c["ramp_period_s"])

    def _ramp_height(self, now):
        """Commanded height: a square wave locked to the predicted impacts, sent ramp_lag_s early.

        The plate answers late (dead time, then at most ramp_speed_mm_s) and an impact is only seen
        ~0.14 s after it happened, which is most of a 0.25 s flight; a rise decided per impact therefore
        comes too late or has no time to come back down (recorded 2026-12-07 22:10: strokes of 0-3 mm, the
        user saw no push at all). A periodic motion does not have that problem: the delay is only a phase,
        and it is taken out by commanding for the time now + lag. The plate goes up through the middle
        of its travel at every predicted impact (up from T/4 before it to T/4 after it) and comes down in
        between, so it is moving up at close to full speed whenever the ball lands within +-T/4 of the
        prediction."""
        c = self.cfg
        mid = c["ramp_h_lo"] + 0.05 * c["ramp_stroke_mm"]
        if not self.ramp_targets:
            return c["ramp_h_lo"]
        t = now + c["ramp_lag_s"]                              # when the plate will be where it is told now
        marks = sorted(([self.t_last_impact] if self.t_last_impact is not None else []) + list(self.ramp_targets))
        T = max(self.ramp_targets[1] - self.ramp_targets[0], c["min_flight_s"])
        while marks[-1] <= t:                                  # the impacts past the last predicted one
            marks.append(marks[-1] + T)
        nxt = next(m for m in marks if m > t)
        prev = max((m for m in marks if m <= t), default=None)
        gap = (nxt - prev) if prev is not None else T
        q = 0.25 * min(gap, T)                                 # the plate rises from q before an impact to q after
        # Square, not triangle: told "top" for the half period around each impact and "bottom" for the
        # other half, the servos run flat out both ways. A triangle of 12 mm at 4 Hz came out as 6.6 mm
        # and ~46 mm/s at the impacts (recorded 22:45; the first cycle did not move the plate at all:
        # ~5 mm are lost at every reversal), on time but at 40 % of the speed a 0.25 s bounce needs.
        A = 0.5 * c["ramp_stroke_mm"]
        x = A if (nxt - t <= q or (prev is not None and t - prev <= q)) else -A
        self._wave_A = A
        return mid + 0.1 * x

    def _ramp_impact(self, t_imp, v_in):
        """An impact was seen: score the last prediction, predict this flight."""
        c = self.cfg
        note = ""
        if self._t_prev_impact is not None:
            T_obs = t_imp - self._t_prev_impact
            if self.T_made is not None:
                err = T_obs - self.T_made
                self.ramp_c = min(max(self.ramp_c + c["ramp_adapt"] * err, 0.0), 0.1)
                note = f" T={T_obs:.3f} pred={self.T_made:.3f} c={self.ramp_c:.3f}"
            self.T_pred = self._period_after(T_obs)
        else:
            # The first impact gets no push. Its speed from the fit of the fall is not usable (frames of
            # the hand: 2.3 m/s read for a 1.8 m/s fall, the flight predicted 0.40 s was 0.27 s), so it is
            # bounded by the fall from where the ball was held.
            v = min(v_in, math.sqrt(2 * G * max(self._z_hold, 40.0)))
            self.T_pred = min(max(2 * c["e_plain"] * v / G, 0.18), 0.36)
        self.T_pred = max(self.T_pred, c["min_flight_s"])
        self.T_made = self.T_pred
        self._t_prev_impact = t_imp
        return note + f" next={self.T_pred:.3f}"

    def _h_sine(self, now):
        c = self.cfg
        return c["sine_h_mid"] + 0.1 * c["sine_a_mm"] * math.sin(2 * math.pi * c["sine_f_hz"] * (now - self.t_sine0))

    def _plate_travel(self):
        """How far (mm) the plate itself can raise a ball that rides on it."""
        c = self.cfg
        if self.ramp:
            return min(c["ramp_stroke_mm"], 0.5 * c["ramp_speed_mm_s"] * (self.T_pred or 0.25))
        return 2.0 * c["sine_a_mm"] * c["sine_gain"] if self.sine else (c["h_top"] - c["h_base"]) * 10.0

    def _carry_down(self, now):
        """The height (cm) on the way from where the plate is to the waiting height, with the ball on it."""
        lo = self._h_idle()
        if self._h_carry is None:
            self._h_carry, self._carry_t = self.h, now
        step = 0.1 * self.cfg["down_speed_mm_s"] * min(max(now - self._carry_t, 0.0), 0.05)
        self._carry_t = now
        d = lo - self._h_carry
        self._h_carry = lo if abs(d) <= step else self._h_carry + math.copysign(step, d)
        return self._h_carry

    def _learn_down(self, now, pid_cmd, xm, ym):
        """The level at the waiting height, as _learn_level reads it at h_rest: the balance PID's mean command
        over three steady windows (30 frames each) that agree within 0.5 deg."""
        if self._down_t0 is None:
            self._down_t0 = now
        if now - self._down_t0 < self.cfg["down_settle_s"] or math.hypot(xm, ym) > 12.0:
            self._down_u.clear()
            return
        self._down_u.append(pid_cmd)
        if len(self._down_u) < self._down_u.maxlen:
            return
        m = (sum(u[0] for u in self._down_u) / len(self._down_u), sum(u[1] for u in self._down_u) / len(self._down_u))
        self._down_u.clear()
        ms = self._down_means
        if ms and math.hypot(m[0] - ms[-1][0], m[1] - ms[-1][1]) >= 0.009:
            ms.clear()
        ms.append(m)
        if len(ms) >= 3:
            self.down_u = (sum(v[0] for v in ms) / len(ms), sum(v[1] for v in ms) / len(ms))
            self.down_ok = True
            self._h_carry = None
            print(f"[BOUNCE] level at the waiting height: tilt held {math.degrees(math.asin(min(1.0, math.hypot(*self.down_u)))):.2f} deg "
                  f"({self.down_u[0]:+.4f}, {self.down_u[1]:+.4f}) at h={self.h:.2f}", flush=True)

    def _learn_level(self, pid_cmd, xm, ym):
        """The balance PID's mean command while it holds the ball near the centre is the tilt that levels
        the plate at this height (the servo offsets were set at 8.26 cm; a recorded ball rolled off at
        ~0.8 deg at 8.8 cm). It is added to every command while the ball is in the air."""
        if math.hypot(xm, ym) > 12.0:
            self._rest_u.clear()
            return
        self._rest_u.append(pid_cmd)
        if len(self._rest_u) == self._rest_u.maxlen:
            mx = sum(u[0] for u in self._rest_u) / len(self._rest_u)
            my = sum(u[1] for u in self._rest_u) / len(self._rest_u)
            if self._level_n == 0:
                self.level_u = (mx, my)                        # first reading since the start: taken as it is
            else:
                self.level_u = (0.7 * self.level_u[0] + 0.3 * mx, 0.7 * self.level_u[1] + 0.3 * my)
            # learned: three windows in a row (30 frames each) that agree within 0.5 deg
            same = self._level_prev is not None and math.hypot(mx - self._level_prev[0], my - self._level_prev[1]) < 0.009
            self._level_n = self._level_n + 1 if (same or self._level_n == 0) else 1
            self._level_prev = (mx, my)
            if self._level_n >= 3:
                self.level_stamp += 1
            if self._level_n >= 3 and not self.level_ok:
                self.level_ok = True
                print(f"[BOUNCE] level from the resting ball: tilt held {math.degrees(math.asin(min(1.0, math.hypot(*self.level_u)))):.2f} deg "
                      f"({self.level_u[0]:+.4f}, {self.level_u[1]:+.4f}) at h={self.h:.2f}", flush=True)
            self._rest_u.clear()

    def _learn_rest(self, r):
        """The image radius of the ball resting on the plate, from a steady second of it (WAIT). It depends
        on the plate height and on where the lens sits, so it is measured, not configured."""
        self._rest_r.append(r)
        if len(self._rest_r) == self._rest_r.maxlen and max(self._rest_r) - min(self._rest_r) < 1.0:
            m = sorted(self._rest_r)[len(self._rest_r) // 2]
            # r_rest is the radius at the waiting height; seen from further away here, it is converted
            dh = (self.h - self._h_idle()) * 10.0
            m *= (self.cfg["D_mm"] + dh) / self.cfg["D_mm"]
            if abs(m - self.r_rest) > 0.3:
                print(f"[BOUNCE] r_rest {self.r_rest:.2f} -> {m:.2f} px (ball resting at h={self.h:.2f})", flush=True)
                self.r_rest = m
            self._rest_r.clear()

    def _sine_phase(self, t):
        """Phase of the plate's own motion at time t: the command's phase less the measured lag."""
        return (360.0 * self.cfg["sine_f_hz"] * (t - self.t_sine0) - self.cfg["sine_lag_deg"]) % 360.0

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
    def step(self, now, valid, x, y, r, mm_per_px, setpoint, pid_cmd, t_meas=None):
        """pid_cmd = (ux, uy): the balance PID's tilt (sin, image axes). Returns (ux, uy, h).
        now = the loop's time (for sending commands); t_meas = when this frame was exposed (for everything
        measured from it). Both on the time.perf_counter clock."""
        c = self.cfg
        self.event = ""
        tm = now if t_meas is None else t_meas
        self._tm = tm
        z = self._height(r) if (valid and r) else None
        self.z = z
        if z is not None:
            self.t_last_seen = now
            xm, ym = self._plane(x, y, z, mm_per_px, setpoint)
        lost = self.t_last_seen is None or now - self.t_last_seen > c["lost_s"]
        ux, uy = 0.0, 0.0
        bal = False                                            # True: the command is the balance PID's own
        h = self._h_idle()

        if self.state == "WAIT":
            self.count = 0
            self.plan = None
            self.fired = set()
            if z is not None and z < c["impact_max_mm"]:
                ux, uy = pid_cmd                               # ball on the plate: balance it ...
                h = c["h_rest"]                                # ... at the balance mode's height first
                bal = True
                self._t_bal = now
                if not self.level_ok:
                    if c["level_first"]:
                        self.message = f"levelling with the ball ({min(self._level_n, 3)}/3): leave it on the plate"
                    else:
                        self.message = "level OK: pick the ball up to start"
                    self._learn_level(pid_cmd, xm, ym)
                elif not c["down_level"]:
                    self.message = "level OK: pick the ball up to start"
                    self._learn_level(pid_cmd, xm, ym)
                elif not self.down_ok:
                    h = self._carry_down(now)
                    if h != self._h_idle():
                        self.message = "going down with the ball: leave it on the plate"
                    else:
                        self.message = f"levelling at the drop height ({min(len(self._down_means), 3)}/3): leave it on the plate"
                        self._learn_down(now, pid_cmd, xm, ym)
                else:
                    h = self._h_idle()
                    self.message = "READY TO RELEASE: pick the ball up, hold it above the plate, let go"
                self._h_bal = h
                self._ready_n = 0
                if h == c["h_rest"]:
                    self._learn_rest(r)
            elif (c["level_first"] and not self.level_ok) or (self.level_ok and c["down_level"] and not self.down_ok):
                self._ready_n = 0
                if now - getattr(self, "_t_bal", -1e9) >= 0.5:  # really taken off (not a frame without the ball)
                    self._h_carry = self._down_t0 = None
                    self._down_means.clear()
                self.message = "put the ball on the plate first: it levels the plate"
            elif z is not None and c["hand_z_mm"][0] <= z <= c["hand_z_mm"][1]:
                # the ball held in the fingertips (~15 cm up): a circle of that size, seen steadily
                self._ready_n += 1
                self.message = f"detecting... ({self._ready_n}/{c['ready_frames']})"
                if self._ready_n >= c["ready_frames"]:
                    self._set("READY", now, "OK - release the ball")
                    self._reset_flight()
                    self._r_hist = []
                    self.t_sine0 = now                         # the sine starts here, rising through mid
            else:
                self._ready_n = 0
                self.message = "detecting..."
            if not (z is not None and z < c["impact_max_mm"]):
                self._rest_r.clear()
                if now - getattr(self, "_t_bal", -1e9) < 0.5 and self.state == "WAIT":
                    h = self._h_bal                            # the ball hidden for a moment: stay there
        elif self.state == "READY":
            # Waiting for a falling ball: a track whose image radius keeps growing (coming closer).
            if self.sine:
                h = self._h_sine(now)
            if z is not None:
                self.flight.append((tm, z))
                self.xy.append((tm, xm, ym))
                self.flight = self.flight[-6:]
                self.xy = self.xy[-6:]
                rs = self._r_hist = (getattr(self, "_r_hist", []) + [r])[-4:]
                # 4 frames, each bigger, +25 % overall (a 15 cm fall grows ~40 % in 4 frames near the
                # plate; a hand's or fist's radius jitters but does not grow steadily)
                growing = len(rs) == 4 and all(b > a for a, b in zip(rs, rs[1:])) and rs[-1] > 1.25 * rs[0]
                # ... or 3 frames going down by release_dz_mm. At ~27 frames/s a 11 cm fall is 4 frames
                # long: waiting for 4 growing ones declared the drop at the first impact itself, the
                # real first flight was then taken for the fall, and the plate's first push came at the
                # third impact (recorded 2026-12-07 23:20; the user saw exactly that).
                f = self.flight
                falling = len(f) >= 3 and f[-1][1] < f[-2][1] < f[-3][1] and f[-3][1] - f[-1][1] > c["release_dz_mm"]
                if growing or falling or z < c["impact_max_mm"]:
                    self._z_hold = max(p[1] for p in f)
                    self._set("FLIGHT", now, "ball falling")
                    self.event = "drop"
                    self.t_last_impact = None
                    self.z_min = None
                    self.z_max = None
                    self.plan = None
                    self.steer_until = None
                    self._ramp_reset()
                    # the landing fit must see the fall only: frames of the ball still held bend the
                    # parabola (recorded: a first prediction of "landing now" snapped the plate up)
                    self.flight = self.flight[-3:]
                    if c["drive"] == "kick":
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
                self.flight.append((tm, z))
                self.xy.append((tm, xm, ym))
                if self.z_min is None or z < self.z_min[1]:
                    self.z_min = (tm, z)
                if self.z_max is None or z > self.z_max:
                    self.z_max = z
                since = tm - (self.t_last_impact if self.t_last_impact is not None else tm - 1.0)
                impact = False
                if (self.z_min[1] < c["impact_max_mm"] and z > self.z_min[1] + c["impact_rise_mm"]
                        and since > c["min_flight_s"]):
                    t_imp = self.z_min[0]
                    before = [p for p in self.flight if p[0] < t_imp][-8:]
                    fit = _fit_flight(before)
                    v_in = -(fit[2] - G * (t_imp - fit[0])) if fit is not None else 0.0
                    if self.count == 0 and v_in < c["min_impact_v_mm_s"]:
                        v_in = math.sqrt(2 * G * c["drop_height_mm"])   # fall barely seen: assume the usual drop
                    # a real flight: seen higher than the plate alone could have carried the ball
                    lift = self.z_max - self.z_min[1]
                    flew = self.count == 0 or lift >= self._plate_travel() + c["lift_margin_mm"]
                    if not flew:
                        self.event = f"no-lift {lift:.0f}mm"
                    if flew and v_in >= c["min_impact_v_mm_s"]:
                        impact = True
                        idx = self.count + 1
                        kicked = idx in self.fired
                        self.count = idx
                        self.t_last_impact = t_imp
                        g_fit = _fit_gravity(before)
                        self.event = (f"impact v_in={v_in:.0f} kicked={int(kicked)} lift={lift:.0f}"
                                      + (f" g_fit={g_fit:.0f}" if g_fit is not None else ""))
                        if self.sine:
                            self.event += f" phase={self._sine_phase(t_imp):.0f}"
                            # Phase lock: predict the next impact from this one's speed and shift the sine
                            # so the plate is at the wanted phase then. The shift is sent now and acts one
                            # plate delay later, which is still before that impact.
                            w = 2 * math.pi * c["sine_f_hz"]
                            u = w * c["sine_a_mm"] * c["sine_gain"] * math.cos(math.radians(c["sine_impact_phase_deg"]))
                            t_nx = t_imp + 2 * (c["e"] * v_in + (1 + c["e"]) * u) / G
                            err = (self._sine_phase(t_nx) - c["sine_impact_phase_deg"] + 180.0) % 360.0 - 180.0
                            k = 1.0 if (idx == 1 and c["sine_pll_gain"] > 0) else c["sine_pll_gain"]
                            if k > 0:
                                # the plate would be later in its cycle than wanted -> delay the sine
                                self.t_sine0 += k * err / (360.0 * c["sine_f_hz"])
                                self.event += f" shift={k * err:.0f}"
                        if self.push:
                            self.event += self._push_impact(t_imp, v_in, self.z_min[1])
                        elif self.ramp:
                            self.event += self._ramp_impact(t_imp, v_in)
                        print(f"[BOUNCE] #{idx} {self.event}", flush=True)
                        self.message = f"bounces: {self.count}"
                        self.flight = [p for p in self.flight if p[0] > t_imp]
                        self.xy = [p for p in self.xy if p[0] > t_imp]
                        self.z_min = None
                        self.z_max = z
                        if self.sine or self.ramp:
                            # steer for the next impact now and hold the tilt through the flight
                            T = self.T_pred if self.ramp else 1.0 / c["sine_f_hz"]
                            self.plan = {"idx": idx + 1, "t": t_imp + T, "v_in": 0.5 * G * T, "kick": False, "cmd": None}
                            self.kick_u = self._steer(now)
                            self.steer_until = now + 1.5 * T
                        elif (idx + 1) not in self.fired:        # correct the plan with what was seen
                            self._plan_from(t_imp, v_in, idx, kicked)
                    else:
                        self.z_min = (tm, z)                    # noise / resting / riding the plate: not an impact
                        self.z_max = z
                if not impact and c["drive"] == "kick":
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
            if self.ramp:
                if self.state == "FLIGHT":
                    if self.push:
                        nxt = self._push_predict(now)
                        if self.t_last_impact is not None:       # keep the last impact: its DOWN may be pending
                            nxt[self.count] = self.t_last_impact
                        self._t_hat = nxt
                        self.ramp_targets = tuple(nxt[k] for k in (self.count + 1, self.count + 2) if k in nxt)
                        h = self._push_height(now, True)
                    else:
                        self.ramp_targets = self._ramp_predict(now)
                        h = self._ramp_height(now)
                    # Steer on every frame, from the first fall on: the tilt for the coming impact follows
                    # the ball's latest position and drift. (Recorded 2026-12-07: one tilt frozen ~0.1 s
                    # after each impact, none before the first, cap 3 deg; balls landing 35-47 mm off
                    # centre drifting 130-300 mm/s left the plate after one bounce.)
                    if valid and self.ramp_targets and len(self.xy) >= 3:
                        T = self.T_pred or (2 * math.sqrt(2 * G * c["drop_height_mm"]) / G)
                        self.plan = {"idx": self.count + 1, "t": self.ramp_targets[0], "v_in": 0.5 * G * T,
                                     "kick": False, "cmd": None}
                        # ... until steer_freeze_s before the predicted contact: from then on the tilt is
                        # held, so the plate meets the ball at one settled angle that arrived together with
                        # the rise (a tilt command sent later than the servos' delay only makes the plate
                        # turn during the contact). 2026-12-08, after the Octo-Bouncer's one move per bounce.
                        k_next = self.count + 1
                        if self.push and now >= self.ramp_targets[0] - c["steer_freeze_s"]:
                            if self._steer_frozen != k_next:
                                self._steer_frozen = k_next
                                tilt = math.degrees(math.asin(min(math.hypot(*self.kick_u), 1.0)))
                                self.event += f" tilt#{k_next} {tilt:.1f}deg"
                        else:
                            nx, ny = self._steer(now)
                            a = c["steer_smooth"]
                            self.kick_u = (a * self.kick_u[0] + (1 - a) * nx, a * self.kick_u[1] + (1 - a) * ny)
                        self.steer_until = now + 0.3
                    if self.steer_until is not None and now < self.steer_until:
                        ux, uy = self.kick_u
            elif self.sine:
                if self.state == "FLIGHT":
                    h = self._h_sine(now)
                    if self.steer_until is not None and now < self.steer_until:
                        ux, uy = self.kick_u
            elif self.kick_end_t is not None and now < self.kick_end_t:
                h = c["h_top"]
                ux, uy = self.kick_u
            else:
                self.kick_end_t = None
        elif self.state == "END":
            if z is not None and z < c["impact_max_mm"]:
                ux, uy = pid_cmd
                bal = True
                h = self._h_bal = self._h_idle() if self.down_ok else c["h_rest"]
            if now - self.t_state > c["end_s"]:
                self._set("WAIT", now)
                self._ready_n = 0

        if self.state in ("READY", "FLIGHT"):
            ux, uy = ux + self.level_u[0], uy + self.level_u[1]
        # the level at the waiting height: on every command that is not the balance PID's own (the PID holds
        # that level itself), whatever the state. (A tilt added only in READY / FLIGHT jumped two corners
        # 4-6 mm every time the held ball was found or lost, 2026-12-09.)
        if not bal:
            ux, uy = ux + self.down_u[0], uy + self.down_u[1]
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
        dt = max(self.t_next - self.xy[-1][0], 0.0)              # from the last sample's own time
        lx, ly = px + vx * dt, py + vy * dt                      # predicted landing point, mm from centre
        # the flight after that landing: one sine period, or the target height's flight time
        if self.ramp:
            T = c["e"] * (self.T_pred or 0.2) + self.ramp_c
        else:
            T = 1.0 / c["sine_f_hz"] if self.sine else 2 * math.sqrt(2 * G * c["target_apex_mm"]) / G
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
        if self.xy and self.xy[-1][0] == self._tm:
            xm, ym = f"{self.xy[-1][1]:.1f}", f"{self.xy[-1][2]:.1f}"
        self.log.write(f"{now:.4f},{self.state},{int(bool(valid))},{x},{y},{(r or 0):.2f},"
                       f"{'' if z is None else f'{z:.1f}'},{xm},{ym},{self.h:.2f},{ux:.4f},{uy:.4f},"
                       f"{'' if self.t_next is None else f'{self.t_next:.4f}'},"
                       f"{'' if self.kick_cmd_t is None else f'{self.kick_cmd_t:.4f}'},{self.count},{self.event},{self._tm:.4f}\n")


def watch(bouncer, period_s=1.0):
    while True:
        time.sleep(period_s)
        bouncer.reload()
