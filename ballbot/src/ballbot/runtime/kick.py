"""Heave kicks while balancing: the plate jumps straight up from a low height to try to throw a resting
ball off it. The balance PID's tilt is kept all the time, so the ball is brought back to the centre
between kicks.

Sequence (config/kick.json, hot-reloaded):
  REST   plate at h_rest (8.26 cm, the levelled balance height). Wait until the ball has been within
         ready_mm of the setpoint and slower than ready_mm_s for hold_s.
  LOWER  ramp the height down to h_base at lower_cm_s while balancing.
  BASE   balance at h_base (levelling there, see below); once the ball has been settled for hold_s, and
         the plate has been at h_base for first_base_s since LOWER, kick.
  KICK   command h_top for up_s, then back to BASE.
  Ball lost for lost_s, or enabled = false: back to REST.

The plate is levelled (calibration.json offsets) at h_rest only. At other heights the legs do not stay
level (2026-12-07: at 6.8 cm the ch15 leg is high), so the servo angles get an extra per-servo offset
that is learnt at h_base: while the ball is settled there, each offset slowly integrates the mean model-
angle deviation the PID is commanding (the same rule used to level calibration.json), with time constant
level_tau_s. The extra offset is scaled by how far the plate is below h_rest (0 at h_rest, 1 at h_base).
Learnt values are printed and can be copied into kick.json's "base_level" to start from them.

Kinematics range: 6.5-10.0 cm (model angles 84-31 deg); a tilt needs some room on both sides.
"""
import json
import time
from pathlib import Path

DEFAULTS = {
    "enabled": False,
    "h_rest": 8.26,
    "h_base": 6.8,
    "h_top": 10.0,
    "up_s": 0.3,
    "ready_mm": 10.0,
    "ready_mm_s": 30.0,
    "hold_s": 3.0,
    "first_base_s": 10.0,
    "lower_cm_s": 0.5,
    "lost_s": 0.5,
    "level_tau_s": 4.0,
    "base_level": [0.0, 0.0, 0.0],
}
H_MIN, H_MAX = 6.6, 10.0


class Kicker:
    def __init__(self, path):
        self.path = Path(path)
        self.cfg = dict(DEFAULTS)
        self._mtime = None
        self.state = "REST"
        self.h = self.cfg["h_rest"]
        self.count = 0
        self.t_state = None
        self.t_settled = None       # since when the ball has been settled
        self.t_seen = None          # last time the ball was seen
        self.t_last = None
        self.dt = 0.0
        self.t_base = 0.0
        self.level = [0.0, 0.0, 0.0]
        self._t_level_print = 0.0
        self.reload(force=True)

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
            print(f"[KICK] {self.path} not applied: {e}", flush=True)
            return
        for k in ("h_rest", "h_base", "h_top"):
            cfg[k] = min(max(float(cfg[k]), H_MIN), H_MAX)
        if list(cfg["base_level"]) != list(self.cfg.get("base_level", [])) or force:
            self.level = [float(v) for v in cfg["base_level"]]
        self.cfg = cfg
        print(f"[KICK] {cfg}", flush=True)

    def _set(self, state, now):
        if state != self.state:
            print(f"[KICK] {self.state} -> {state}", flush=True)
        self.state, self.t_state, self.t_settled = state, now, None

    def level_fraction(self):
        """How much of the learnt base levelling applies at the current height."""
        c = self.cfg
        span = c["h_rest"] - c["h_base"]
        if span <= 1e-6:
            return 0.0
        return min(max((c["h_rest"] - self.h) / span, 0.0), 1.0)

    def offsets(self):
        f = self.level_fraction()
        return [f * v for v in self.level]

    def height(self, now, err_mm, speed_mm_s):
        """Plate height for this step. err_mm/speed_mm_s: ball distance from the setpoint and its speed,
        None when the ball is not seen."""
        c = self.cfg
        dt = 0.0 if self.t_last is None else min(now - self.t_last, 0.1)
        self.t_last, self.dt = now, dt
        if err_mm is not None:
            self.t_seen = now
        settled = (err_mm is not None and err_mm <= c["ready_mm"]
                   and speed_mm_s is not None and speed_mm_s <= c["ready_mm_s"])
        if settled:
            if self.t_settled is None:
                self.t_settled = now
        else:
            self.t_settled = None
        held = self.t_settled is not None and now - self.t_settled >= c["hold_s"]
        lost = self.t_seen is None or now - self.t_seen > c["lost_s"]

        if not c["enabled"] or (lost and self.state != "REST"):
            self._set("REST", now)
        if self.state == "REST":
            # come back up gently if we were low
            self.h = min(c["h_rest"], self.h + c["lower_cm_s"] * dt) if self.h < c["h_rest"] else c["h_rest"]
            if c["enabled"] and held and self.h >= c["h_rest"]:
                self._set("LOWER", now)
        elif self.state == "LOWER":
            self.h = max(c["h_base"], self.h - c["lower_cm_s"] * dt)
            if self.h <= c["h_base"]:
                self._set("BASE", now)
                self.t_base = now
        elif self.state == "BASE":
            self.h = c["h_base"]
            if held and now - self.t_base >= c["first_base_s"]:
                self.count += 1
                print(f"[KICK] #{self.count} {c['h_base']} -> {c['h_top']} cm  level {self._fmt()}", flush=True)
                self._set("KICK", now)
                self.h = c["h_top"]
        elif self.state == "KICK":
            self.h = c["h_top"]
            if now - self.t_state >= c["up_s"]:
                self._set("BASE", now)
                self.h = c["h_base"]
        return self.h

    def learn(self, dev, now):
        """dev: commanded model-angle deviation per servo from the level pose at this height (deg).
        Integrates it into the base levelling while the ball sits settled at h_base."""
        if self.state != "BASE" or self.t_settled is None or self.dt <= 0:
            return
        k = min(self.dt / self.cfg["level_tau_s"], 0.1)
        self.level = [v + k * d for v, d in zip(self.level, dev)]
        if now - self._t_level_print > 2.0:
            self._t_level_print = now
            print(f"[KICK] base_level {self._fmt()}", flush=True)

    def _fmt(self):
        return "[" + ", ".join(f"{v:.2f}" for v in self.level) + "]"


def watch(kicker, period_s=1.0):
    while True:
        time.sleep(period_s)
        kicker.reload()
