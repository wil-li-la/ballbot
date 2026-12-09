"""Each leg's own map from the height wanted at its corner of the plate to the servo angle to send.

config/leg_map.json is measured, not modelled (tools/legmap_fit.py, from the stickers over the legs):
per leg the corner height against the servo angle, once for the leg going up and once for it going
down, since a leg has lost motion and the two differ by a few mm. Asking for a height picks the curve of
the direction the leg has to move in; a turn therefore jumps the angle across the play.
"""
import json

import numpy as np

EPS_MM = 0.15            # a change of the height asked smaller than this is not a turn


class LegMap:
    def __init__(self, path):
        m = json.loads(open(path).read())
        self.range_mm = tuple(m["range_mm"])
        self.w0 = m.get("w0_px")                 # sticker widths that are 0 mm in this map
        self.legs = []
        for n in ("s1", "s2", "s3"):
            leg = m["legs"][n]
            a = np.array(leg["servo_deg"], float)
            # height falls as the angle grows: turned round so np.interp gets rising heights
            self.line = getattr(self, "line", []) + [(float(leg["deg_at_0"]), float(leg["mm_per_deg"]))]
            self.legs.append({k: (np.array(leg[k], float)[::-1] + np.arange(len(a)) * 1e-6, a[::-1]) for k in ("z_up", "z_down")})
        self._z = [None] * 3
        self._dir = ["z_up"] * 3

    def servo_deg_line(self, want_mm):
        """The same from each leg's straight line (angle at 0 mm, mm per deg): no branches, so the play
        is left in, for feedback to take out."""
        return [a0 + min(max(float(z), self.range_mm[0]), self.range_mm[1]) / k for z, (a0, k) in zip(want_mm, self.line)]

    def servo_deg(self, want_mm):
        """Servo angles (deg, as sent) that put the three corners at want_mm (one height each)."""
        out = []
        for i, z in enumerate(want_mm):
            z = min(max(float(z), self.range_mm[0]), self.range_mm[1])
            last = self._z[i]
            if last is None or abs(z - last) > EPS_MM:
                if last is not None:
                    self._dir[i] = "z_up" if z > last else "z_down"
                self._z[i] = z
            zs, a = self.legs[i][self._dir[i]]
            out.append(float(np.interp(self._z[i], zs, a)))
        return out
