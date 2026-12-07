"""Replay recorded camera frames through the ball detector, off the robot, and score the sensing.

    PYTHONPATH=src python3 -m ballbot.tools.sensebench [--detector color|shape] [--sheet out.png] DUMP.npz ...

DUMP = the frame dumps bounce mode writes to ~/ballbot-frames (267x150 BGR frames, their times and the
bounce state). Needs no camera: picamera2 is stubbed, so it runs on any machine with OpenCV.

Scores, per bounce state:
  ball      frames with a ball in view, by an oracle that is NOT the detector under test: the colour
            blob for --detector shape, the shape detector's full-frame circle finder for --detector color
  seen      of those, frames where the detector reported the ball at that place
  false     reports with no ball there (wrong place, or nothing in view)
and overall: the longest runs of missed frames, the radius noise (residual of the reported radius about
a line through its neighbours, px; the height comes from the radius), and the time per frame here.
"""
import collections
import math
import sys
import time
import types

import cv2
import numpy as np


class _FakePicamera2:
    camera_properties = {"Model": "imx708_wide"}
    camera_controls = {}

    def create_preview_configuration(self, **k):
        return {"main": {"size": (768, 432)}}

    def configure(self, c):
        pass

    def start(self):
        pass


def make_camera(detector):
    for name, attrs in (("picamera2", {"Picamera2": _FakePicamera2, "Preview": None}),
                        ("libcamera", {"Transform": lambda **k: None})):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            sys.modules[name] = m
    from ballbot.runtime.camera import Camera
    cam = Camera(detector=detector)
    # bounce mode's settings for the shape detector (runtime/main.py)
    cam.radius_gate, cam.radius_ref = (0.75, 1.35), "last"
    cam.r_tol_px, cam.r_tol_rel, cam.r_pred_slope = 2.5, 0.25, False
    cam.interior_std_max, cam.interior_edge_max = 24.0, 0.2
    cam.max_candidates, cam.min_hits = 6, 4
    return cam


def main(argv):
    detector, sheet, files = "color", None, []
    it = iter(argv)
    for a in it:
        if a == "--detector":
            detector = next(it)
        elif a == "--sheet":
            sheet = next(it)
        else:
            files.append(a)
    if not files:
        raise SystemExit(__doc__)
    cam, ref = make_camera(detector), make_camera("color" if detector == "shape" else "shape")
    near = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1]) < max(4.0, 0.5 * b[2])
    score = collections.defaultdict(collections.Counter)
    ms, gaps, noise, bad = [], [], [], []
    for f in files:
        d = np.load(f)
        t, frames, state = d["t"], d["frames"], d["state"]
        cam._kf_s, gap, rs = None, 0, []
        for i in range(len(t)):
            st, fr = str(state[i]), frames[i]
            cam.set_flight(st in ("READY", "FLIGHT"))
            t0 = time.perf_counter()
            x, y, valid = cam.coordinate(fr, float(t[i]))
            ms.append((time.perf_counter() - t0) * 1e3)
            if detector == "shape":
                truth = ref._color_circle(fr)
            else:
                c = ref._detect_circles(fr, fr.shape[1::-1], (0, 0))
                truth = (c[0][1], c[0][2], c[0][3]) if c and c[0][0] >= 0.8 else None
            c = score[st]
            c["frames"] += 1
            rep = (x, y, cam.last_radius) if valid else None
            if truth is not None:
                c["ball"] += 1
                ok = rep is not None and near(rep, truth)
                c["seen"] += ok
                gap = 0 if ok else gap + 1
                if not ok and gap == 1:
                    gaps.append(0)
                if not ok:
                    gaps[-1] += 1
            if rep is not None and (truth is None or not near(rep, truth)):
                c["false"] += 1
                bad.append((f, i, st, fr, rep))
            rs.append(cam.last_radius if valid else float("nan"))
        rs = np.array(rs)
        mid = rs[1:-1] - 0.5 * (rs[:-2] + rs[2:])
        noise += list(np.abs(mid[np.isfinite(mid)]))
    print(f"detector {detector}: {len(files)} dumps, {len(ms)} frames")
    for st, c in score.items():
        b = max(c["ball"], 1)
        print(f"  {st:7s} frames {c['frames']:4d}  ball {c['ball']:4d}  seen {c['seen']:4d} ({100 * c['seen'] / b:3.0f} %)  false {c['false']}")
    print("  longest missed runs (frames):", sorted(gaps, reverse=True)[:8])
    if noise:
        print("  radius noise px: median %.2f  p90 %.2f" % (np.median(noise), np.percentile(noise, 90)))
    print("  time per frame here: median %.1f ms  p90 %.1f ms" % (np.median(ms), np.percentile(ms, 90)))
    if sheet and bad:
        tiles = []
        for f, i, st, fr, rep in bad[:: max(1, len(bad) // 16)][:16]:
            fr = fr.copy()
            cv2.circle(fr, (int(rep[0]), int(rep[1])), int(rep[2]), (0, 0, 255), 1)
            cv2.putText(fr, f"{f[-8:-4]} {i} {st}", (4, 12), 0, 0.4, (255, 255, 255), 1)
            tiles.append(fr)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(sheet, np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
        print("  false reports drawn in", sheet)


if __name__ == "__main__":
    main(sys.argv[1:])
