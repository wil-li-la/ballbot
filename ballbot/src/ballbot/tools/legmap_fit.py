"""Fit each leg's own map from the servo angle sent to the height of its corner of the plate.

  python -m ballbot.tools.legmap_fit /tmp/legs_io.csv [config/leg_map.json] [w1,w2,w3]

w1,w2,w3 = the sticker widths (px) that were 0 mm in that log, from the run's "[STICKERS] reference" line:
kept in the map so that a later run measures heights from the same zero and not from wherever its own
plate came to rest.

Input: the act test's log of a slow raw triangle of all three legs (heave.json: unit "deg", lash "none"),
servo angle sent against the corner height read from the sticker over that leg. A leg has lost motion,
so there are two curves: the one it follows while going up (angle falling) and the one while going down.
The first PLAY_DEG after each turn are left out: there the leg is crossing its play and is on neither.
"""
import json
import sys

import numpy as np

BIN_DEG = 2.0
PLAY_DEG = 8.0


def _monotone_down(z):
    """Nearest non-increasing sequence (pool adjacent violators)."""
    v, w = [], []
    for x in z:
        v.append(float(x)); w.append(1.0)
        while len(v) > 1 and v[-2] < v[-1]:
            a = (v[-2] * w[-2] + v[-1] * w[-1]) / (w[-2] + w[-1])
            w[-2] += w[-1]; v[-2] = a
            v.pop(); w.pop()
    out = []
    for a, k in zip(v, w):
        out += [a] * int(k)
    return np.array(out)


def fit(rows):
    """rows: t, servo1..3 deg, z1..3 mm -> the map (dict)."""
    legs, lo_all, hi_all = {}, [], []
    for i, name in enumerate(("s1", "s2", "s3")):
        a, z = rows[:, 1 + i], rows[:, 4 + i]
        d = np.zeros(len(a)); since = np.full(len(a), 99.0)        # direction, deg moved since the last turn
        last, turn = 0.0, a[0]
        for k in range(1, len(a)):
            step = a[k] - a[k - 1]
            if abs(step) > 1e-3:
                new = 1.0 if step > 0 else -1.0
                if new != last:
                    last, turn = new, a[k - 1]
            d[k], since[k] = last, abs(a[k] - turn)
        play = min(PLAY_DEG, 0.22 * float(a.max() - a.min()))       # a leg that moves far per degree turns sooner
        grid = np.arange(np.floor(a.min()), np.ceil(a.max()) + 0.01, BIN_DEG)
        leg = {"servo_deg": [round(float(g), 2) for g in grid]}
        for key, sign in (("z_up", -1.0), ("z_down", 1.0)):         # going up = the angle falls
            m = (d == sign) & (since > play) & ~np.isnan(z)
            zz = np.full(len(grid), np.nan)
            for j, g in enumerate(grid):
                q = m & (np.abs(a - g) <= BIN_DEG)
                if q.sum() >= 4:
                    zz[j] = np.median(z[q])
            ok = ~np.isnan(zz)
            if ok.sum() < 4:
                raise SystemExit(f"{name} {key}: not enough data")
            # the ends, where the play is being crossed, carry on at the slope of the nearest measured part
            j0, j1 = np.where(ok)[0][[0, -1]]
            n = min(5, ok.sum())
            s0 = np.polyfit(grid[ok][:n], zz[ok][:n], 1)[0]
            s1 = np.polyfit(grid[ok][-n:], zz[ok][-n:], 1)[0]
            zz[:j0] = zz[j0] + min(s0, 0.0) * (grid[:j0] - grid[j0])
            zz[j1 + 1:] = zz[j1] + min(s1, 0.0) * (grid[j1 + 1:] - grid[j1])
            zz[ok] = np.interp(grid[ok], grid[ok], zz[ok])
            zz = np.interp(grid, grid[~np.isnan(zz)], zz[~np.isnan(zz)])
            zz = _monotone_down(zz)
            res = z[m] - np.interp(a[m], grid, zz)
            leg[key] = [round(float(v), 2) for v in zz]
            leg[key + "_rms_mm"] = round(float(np.sqrt(np.mean(res ** 2))), 2)
        # the straight line through the middle of the two curves: the angle that gives 0 mm, and mm per deg
        mid = 0.5 * (np.array(leg["z_up"]) + np.array(leg["z_down"]))
        k = (grid > grid[0] + play) & (grid < grid[-1] - play)
        slope, icpt = np.polyfit(grid[k], mid[k], 1)
        leg["mm_per_deg"], leg["deg_at_0"] = round(float(slope), 4), round(float(-icpt / slope), 2)
        leg["line_rms_mm"] = round(float(np.sqrt(np.mean((mid[k] - (slope * grid[k] + icpt)) ** 2))), 2)
        lo_all.append(max(leg["z_up"][-1], leg["z_down"][-1]))
        hi_all.append(min(leg["z_up"][0], leg["z_down"][0]))
        legs[name] = leg
    return {"note": "per leg: servo angle (deg, as sent) -> its corner's height (mm, 0 = 8.26 cm), going up / going down",
            "range_mm": [round(max(lo_all), 1), round(min(hi_all), 1)], "legs": legs}


def load_rows(path):
    out = []
    for line in open(path, errors="replace"):
        p = line.strip().split(",")
        if len(p) == 7 and p[0][:1].isdigit():
            out.append([float(v) for v in p])
    return np.array(out)


if __name__ == "__main__":
    m = fit(load_rows(sys.argv[1]))
    dst = sys.argv[2] if len(sys.argv) > 2 else "config/leg_map.json"
    if len(sys.argv) > 3:
        m["w0_px"] = [float(v) for v in sys.argv[3].split(",")]
    json.dump(m, open(dst, "w"), indent=1)
    print("range every corner reaches: %+.1f .. %+.1f mm" % tuple(m["range_mm"]))
    for n, leg in m["legs"].items():
        g = np.array(leg["servo_deg"]); up = np.array(leg["z_up"]); dn = np.array(leg["z_down"])
        print("%s: line %.3f mm/deg, 0 mm at %.1f deg (rms %.2f mm)" % (n, leg["mm_per_deg"], leg["deg_at_0"], leg["line_rms_mm"]))
        print("%s: servo %.0f..%.0f deg | up %+.1f..%+.1f mm (rms %.2f) | down %+.1f..%+.1f mm (rms %.2f) | gap mid %.1f mm"
              % (n, g[0], g[-1], up[0], up[-1], leg["z_up_rms_mm"], dn[0], dn[-1], leg["z_down_rms_mm"], (dn - up)[len(g) // 2]))
