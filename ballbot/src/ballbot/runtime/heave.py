"""Act test (BALLBOT_MODE=heave): the level, empty plate is moved up and down on command, with the whole
runtime running, so the dashboard shows what was sent (plate height, the three legs) next to what the
plate really did (ring radius). No ball, no PID.

config/heave.json, read again whenever it changes:
  wave      "hold"      stay at h_cm
            "triangle"  lo_cm -> hi_cm -> lo_cm at steady speed, one round trip per period_s
                        (slow, e.g. 20 s: where does the plate stop following = its real travel)
            "sine"      the same span as a sine
            "square"    jump between lo_cm and hi_cm, half a period each (step response)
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

H0 = 8.26                    # the height balance and circle run at, cm
H_MIN, H_MAX = 6.5, 10.0     # the linkage solves 6.496-10.03 cm
REF_S = 3.0
DEFAULTS = {"wave": "hold", "h_cm": H0, "lo_cm": 7.4, "hi_cm": 9.2, "period_s": 4.0, "level": True}


class Heaver:
    def __init__(self, path, log=print):
        self.path, self.log = str(path), log
        self.cfg = dict(DEFAULTS)
        self._mtime = None
        self._checked = 0.0
        self.t_start = time.perf_counter()
        self.t0 = self.t_start           # start of the current wave
        self._h = H0
        self._h_since = self.t_start     # since when the commanded height has not changed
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
        self.cfg = new
        self.t0 = time.perf_counter()
        self.log("[HEAVE] " + json.dumps(new))

    def height(self, now):
        if now - self._checked > 0.3:
            self._checked = now
            self._read()
        c = self.cfg
        lo, hi = sorted((float(c["lo_cm"]), float(c["hi_cm"])))
        if now - self.t_start < REF_S:
            h = H0
        elif c["wave"] == "hold":
            h = float(c["h_cm"])
        else:
            u = ((now - self.t0) / max(float(c["period_s"]), 0.05)) % 1.0      # the wave starts at lo
            if c["wave"] == "square":
                k = 0.0 if u < 0.5 else 1.0
            elif c["wave"] == "triangle":
                k = 2.0 * u if u < 0.5 else 2.0 * (1.0 - u)
            else:
                k = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
            h = lo + k * (hi - lo)
        h = min(max(h, H_MIN), H_MAX)
        if h != self._h:
            self._h, self._h_since = h, now
        return h

    def at_ref(self, now):
        """The plate has been commanded to H0 long enough to have arrived: its ring radius is the reference."""
        return self._h == H0 and now - self._h_since > 1.0
