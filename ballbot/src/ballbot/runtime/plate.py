"""Track the plate's ring in the camera frame, every frame.

The camera sits on the base and looks up through the clear plate, so when the plate tilts (and, on a
3-RRS mechanism, translates) its ring moves in the image. The ring's inner edge is a circle of known
physical size on the plate itself, which makes it a plate sensor: its centre is the plate centre in the
image, its radius gives the frame's scale on the plate.

Method, per frame: cast rays from the last centre, take on each ray the strongest bright-to-dark step
(clear plate -> dark ring) between 0.75 and 1.25 radius, fit a circle (Kasa least squares), drop the
worst rays (ball, clamps, glare) and fit again. Rays that leave the frame are skipped: the ring is taller
than the 150 px frame, so mostly its left and right arcs are seen.
"""
import math

import numpy as np


def _fit_circle(x, y):
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a / 2, bb / 2
    return cx, cy, math.sqrt(max(c + cx * cx + cy * cy, 0.0))


class PlateTracker:
    def __init__(self, center_px, radius_px, n_rays=96, samples=40, min_step=12.0, min_rays=16):
        self.cx, self.cy = float(center_px[0]), float(center_px[1])
        self.r = float(radius_px)
        self.r0 = float(radius_px)
        self.n_rays, self.samples = n_rays, samples
        self.min_step = min_step          # grey levels: weakest bright-to-dark step that counts as the ring
        self.min_rays = min_rays
        t = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
        self._dir = np.stack([np.cos(t), np.sin(t)], axis=1)
        self._s = np.linspace(0.75, 1.25, samples)
        self.valid = False
        self.n_used = 0
        self.points = None                # (x, y) edge points used by the last fit, for the overlay

    def update(self, gray):
        h, w = gray.shape
        rr = self.r * self._s                                                     # radii sampled
        xs = self.cx + self._dir[:, :1] * rr[None, :]                             # rays x samples
        ys = self.cy + self._dir[:, 1:] * rr[None, :]
        xi, yi = np.rint(xs).astype(int), np.rint(ys).astype(int)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        prof = np.full(xs.shape, np.nan)
        prof[inside] = gray[yi[inside], xi[inside]]
        step = prof[:, :-2] - prof[:, 2:]                                         # >0: bright then dark outward
        ok_rows = ~np.isnan(step).any(axis=1)
        if ok_rows.sum() < self.min_rays:
            self.valid = False
            return self.valid
        step = step[ok_rows]
        k = np.argmax(step, axis=1)
        strong = step[np.arange(len(k)), k] >= self.min_step
        rows = np.nonzero(ok_rows)[0][strong]
        k = k[strong]
        if len(rows) < self.min_rays:
            self.valid = False
            return self.valid
        # Sub-sample edge position: the samples along a ray are ~1.2 px apart, and taking the edge at a
        # sample made the fitted radius jump in ~1 px steps (and settle into a two-value cycle, since the
        # samples are placed from the last fit). A parabola through the step's peak and its neighbours
        # places the edge between samples.
        st = step[strong]
        n = st.shape[1]
        i = np.arange(len(k))
        s0, sm, sp = st[i, k], st[i, np.clip(k - 1, 0, n - 1)], st[i, np.clip(k + 1, 0, n - 1)]
        den = sm - 2 * s0 + sp
        frac = np.where((k > 0) & (k < n - 1) & (den < -1e-9), 0.5 * (sm - sp) / np.where(den == 0, 1, den), 0.0)
        frac = np.clip(frac, -0.5, 0.5)
        rad = self.r * (self._s[k + 1] + frac * (self._s[1] - self._s[0]))
        px, py = self.cx + self._dir[rows, 0] * rad, self.cy + self._dir[rows, 1] * rad
        cx, cy, r = _fit_circle(px, py)
        for _ in range(2):                                                        # drop the worst 20 %
            res = np.abs(np.hypot(px - cx, py - cy) - r)
            keep = res <= np.percentile(res, 80)
            if keep.sum() < self.min_rays:
                break
            px, py = px[keep], py[keep]
            cx, cy, r = _fit_circle(px, py)
        # r0 is the ring at the height the startup calibration ran at; over the plate's whole travel the
        # ring is 0.87-1.12 of it, and r0 itself comes out 5 % different from run to run. (With +-15 % the
        # ring at 7.0 cm was rejected for good after a calibration that had read r0 small.)
        if not (0.75 * self.r0 <= r <= 1.3 * self.r0) or math.hypot(cx - self.cx, cy - self.cy) > 0.25 * self.r0:
            self.valid = False                                                    # a jump this big is a bad fit
            return self.valid
        self.cx, self.cy, self.r = cx, cy, r
        self.n_used, self.points, self.valid = len(px), (px, py), True
        return self.valid
