"""Fit the plate's heave response from a `heave sine` log (and the ring's mm scale from a `heave sweep` log).

    python -m ballbot.tools.heave_fit sine.csv [--sweep sweep.csv] [--mm-per-px-ring X]

For every stretch of the log driven at one frequency: the commanded sine (h_cmd against t_cmd, when it was sent)
and the ring radius (against the frame's exposure time t_frame) are each fitted with a sinusoid at that
frequency. Output per frequency: commanded amplitude, ring amplitude in px (and mm when the scale is
known), phase lag and the equivalent delay, and the plate's peak speed.

The ring's radius falls as the plate rises. The mm scale comes from the sweep (ring radius at each
commanded height, a straight line), so it is "mm of commanded height": if the servos move less than
commanded (270-degree mapping on 180-degree servos), real mm are smaller by the same factor.
"""
import argparse
import csv
import math

import numpy as np


def load(path):
    rows = list(csv.DictReader(open(path)))
    keep = [r for r in rows if r["plate_ok"] == "1" and r["plate_r"]]
    f = lambda k: np.array([float(r[k]) for r in keep])
    t = f("t_cmd") if "t_cmd" in keep[0] else f("t")
    return t, f("t_frame"), f("h_cmd"), f("plate_r")


def sinfit(t, y, freq):
    w = 2 * math.pi * freq
    A = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    (a, b, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ np.array([a, b, c])
    return math.hypot(a, b), math.atan2(b, a), c, float(res.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--sweep")
    ap.add_argument("--px-per-cm", type=float, help="ring radius change per cm of commanded height (negative)")
    a = ap.parse_args()
    px_per_cm = a.px_per_cm
    if a.sweep:
        t, tf, h, r = load(a.sweep)
        lv = sorted(set(np.round(h, 3)))
        pts = []
        for v in lv:
            m = np.round(h, 3) == v
            if m.sum() > 15:
                pts.append((v, float(np.median(r[m][10:]))))       # skip the move itself
        hs, rs = np.array(pts).T
        px_per_cm, r0 = np.polyfit(hs, rs, 1)
        print("sweep:", ", ".join(f"h {v:.2f} -> ring {x:.2f} px" for v, x in pts))
        print(f"sweep: {px_per_cm:.2f} px per cm of commanded height (residual {np.abs(np.polyval([px_per_cm, r0], hs) - rs).max():.2f} px)")
    t, tf, h, r = load(a.log)
    # stretches driven at one frequency: h_cmd oscillating; split where it sits at its mean for > 0.4 s
    mid = np.median(h)
    moving = np.abs(h - mid) > 0.005
    idx = np.nonzero(moving)[0]
    if len(idx) == 0:
        raise SystemExit("no sine in this log")
    segs, s = [], idx[0]
    for i, j in zip(idx, idx[1:]):
        if t[j] - t[i] > 0.4:
            segs.append((s, i)); s = j
    segs.append((s, idx[-1]))
    print("f_Hz  cmd_mm  ring_px  " + ("plate_mm  gain  " if px_per_cm else "") + "lag_deg  delay_ms  " + ("peak_mm_s  " if px_per_cm else "") + "fit_res_px  frames")
    for s, e in segs:
        ts, hs = t[s:e + 1], h[s:e + 1]
        if ts[-1] - ts[0] < 1.0:
            continue
        # frequency from the commanded sine's zero crossings
        z = np.nonzero((hs[:-1] - mid) * (hs[1:] - mid) < 0)[0]
        if len(z) < 4:
            continue
        freq = (len(z) - 1) / 2 / (ts[z[-1]] - ts[z[0]])
        k = int(0.3 * len(ts))                                    # skip the start-up
        ac, pc, _, _ = sinfit(ts[k:], hs[k:] * 10.0, freq)        # mm
        ar, pr, _, res = sinfit(tf[s:e + 1][k:], r[s:e + 1][k:], freq)
        lag = (pc - (pr + math.pi)) % (2 * math.pi)               # ring radius falls as the plate rises
        line = f"{freq:4.2f}  {ac:6.2f}  {ar:7.3f}  "
        if px_per_cm:
            mm = ar / abs(px_per_cm) * 10.0
            line += f"{mm:8.2f}  {mm / ac:4.2f}  "
        line += f"{math.degrees(lag):7.1f}  {lag / (2 * math.pi * freq) * 1e3:8.0f}  "
        if px_per_cm:
            line += f"{2 * math.pi * freq * mm:9.0f}  "
        print(line + f"{res:10.3f}  {len(ts) - k}")


if __name__ == "__main__":
    main()
