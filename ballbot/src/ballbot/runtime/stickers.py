"""Three white stickers on the plate, one near each leg: each corner's own height, seen by the camera.

The ring gives the plate's mean height and where its centre is in the picture, but not which corner is
high. A sticker of fixed size looks larger the nearer its corner is to the camera (which looks up from
below the plate): its seen size goes as 1 / Z, so

    Z / Z_ref = size_ref / size

is that corner's height, whatever the plate does sideways (it slides several mm in its joints).

The stickers are 25 mm x ~40 mm sticky notes stuck by hand at any angle (2026-12-08 evening, after they
were moved towards the centre), so the size is taken from the whole sticker and not along a line: the
blob of paper nearest to where the sticker was, and its area counted with soft edges (a pixel half paper
counts half: paper level from inside the blob, tile level from just around it), size = sqrt(area). A
sticker cut by the picture's border (the one over s2 runs off the top) is measured by its width along the
border instead, row by row. A sticker with a ceiling lamp's reflection at its edge is not read: the paper
lets the lamp through and the edge is lost in the glare.

Before that the stickers were measured as "the width across the ray from the plate's centre", which is
the sticker's side only while the sticker is square to that ray.

The metric is lightness minus twice Lab b: the paper is lighter and bluer than the ceiling seen through
the clear plate (tiles ~35-45, sticker ~50-55, lamp ~100).
"""
import math

import cv2
import numpy as np

LEGS = (("s1", 25.0), ("s2", 268.0), ("s3", 150.0))     # roughly where each sticker is from the ring centre, deg
C_GUESS = (62.0, 52.0, 60.0)                            # px from the ring centre to the sticker's middle ...
D_GUESS_RING = 95.0                                     # ... when the ring radius is this many px
SIDE_PER_RING = 0.375                                   # the 25 mm side / ring radius, roughly
HALF_LINE = 36.0                                        # px either side of the blob's middle
LINE_OFFSETS = (-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0)   # parallel lines, px along the sticker
MIN_STEP = 5.0
HALO_ABOVE = 9.0                                        # metric above the paper's level that is a lamp's glow
AREA_PER_RING2 = 0.22                                   # sticker area / ring radius^2, roughly (25 x 40 mm)
LAMP = 72.0                                             # metric above this = a lamp, not paper
PAPER, TILE = 52.0, 38.0                                # first guess of the two levels
LOST_FRAMES = 12


def _metric(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[:, :, 0] * (100.0 / 255.0) - 2.0 * (lab[:, :, 2] - 128.0)


class StickerTracker:
    def __init__(self):
        self.axis = None                  # the ring centre the stickers are looked for around
        self.ring_r = None
        self.sides = [(math.nan, math.nan)] * 3   # per sticker (sqrt(area), width along the border), px; nan = not read
        self.w = [math.nan] * 3           # the one of the two that is read (for the dashboard)
        self.d = [math.nan] * 3           # px from the ring centre to the sticker's middle
        self.mid = [0.0] * 3
        self.box = [None] * 3             # x0, y0, x1, y1 of the blob (for the dashboard)
        self.d0 = None
        self.w0 = None                    # per sticker, the pair at the reference pose
        self.mid0 = None
        self.fresh = False
        self._pos = [None] * 3            # the blob's middle relative to the ring centre, in ring radii
        self._lev = [(PAPER, TILE)] * 3
        self._miss = [0] * 3
        self._ang = [None] * 3            # direction across each sticker's 25 mm side, rad (found once)
        self._angs = [[], [], []]
        self._ref = []

    def _one(self, m, lamp, i):
        k = self.ring_r
        if self._pos[i] is None or self._miss[i] >= LOST_FRAMES:
            ang = math.radians(LEGS[i][1])
            c = C_GUESS[i] / D_GUESS_RING
            self._pos[i], self._lev[i] = (c * math.cos(ang), c * math.sin(ang)), (PAPER, TILE)
        ex, ey = self.axis[0] + self._pos[i][0] * k, self.axis[1] + self._pos[i][1] * k
        h, w = m.shape
        R = int(0.48 * k)
        x0, x1, y0, y1 = max(0, int(ex) - R), min(w, int(ex) + R), max(0, int(ey) - R), min(h, int(ey) + R)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        roi = m[y0:y1, x0:x1]
        paper, tile = self._lev[i]
        thr = 0.5 * (paper + tile)
        mask = ((roi > thr) & (roi < paper + HALO_ABOVE)).astype(np.uint8)   # not the glow around a lamp
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cen = cv2.connectedComponentsWithStats(mask, 4)
        want = AREA_PER_RING2 * k * k
        best, score = None, 1e9
        for j in range(1, n):
            if not (0.2 * want < stats[j, cv2.CC_STAT_AREA] < 1.7 * want):
                continue
            dist = math.hypot(cen[j][0] + x0 - ex, cen[j][1] + y0 - ey)
            if dist < score:
                best, score = j, dist
        if best is None or score > 0.3 * k:
            return None
        blob = (lab == best).astype(np.uint8)
        near = cv2.dilate(blob, np.ones((7, 7), np.uint8))           # the blob and 3 px around it
        far = cv2.dilate(blob, np.ones((17, 17), np.uint8))
        lam = lamp[y0:y1, x0:x1]
        self._pos[i] = ((cen[best][0] + x0 - self.axis[0]) / k, (cen[best][1] + y0 - self.axis[1]) / k)
        self.d[i] = math.hypot(self._pos[i][0], self._pos[i][1]) * k
        cx, cy = float(cen[best][0] + x0), float(cen[best][1] + y0)
        bx, by, bw, bh = stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP], stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT]
        self.box[i] = (bx + x0, by + y0, bx + x0 + bw, by + y0 + bh)
        if self._ang[i] is None:
            # the sticker's own directions, once: its edges' normals, from the gradient around the blob
            gx, gy = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
            edge = (near > 0) & (cv2.erode(blob, np.ones((5, 5), np.uint8)) == 0) & (lam == 0)
            wgt = np.hypot(gx, gy)[edge]
            th4 = 4.0 * np.arctan2(gy[edge], gx[edge])
            self._angs[i].append(0.25 * math.atan2(float((wgt * np.sin(th4)).sum()), float((wgt * np.cos(th4)).sum())))
            if len(self._angs[i]) < 8:
                return None
            v = np.array(self._angs[i])
            base = 0.25 * math.atan2(float(np.sin(4 * v).mean()), float(np.cos(4 * v).mean()))
            both = [self._chord(m, lamp, cx, cy, base + q) for q in (0.0, math.pi / 2)]
            ok = [(abs(c_ - SIDE_PER_RING * k), q) for c_, q in zip(both, (0.0, math.pi / 2)) if c_ == c_]
            if not ok or min(ok)[0] > 0.08 * k:
                self._angs[i] = []
                return None
            self._ang[i] = base + min(ok)[1]                         # the direction across the 25 mm side
        c_ = self._chord(m, lamp, cx, cy, self._ang[i])
        if c_ != c_ or abs(c_ - SIDE_PER_RING * k) > 0.09 * k:
            return None
        return (c_, math.nan)

    def _chord(self, m, lamp, cx, cy, ang):
        """The sticker's length along direction ang: median over parallel lines through the blob of the
        distance from its strongest tile -> paper step to the strongest step back; nan if not read."""
        e2 = (math.cos(ang), math.sin(ang))
        e1 = (-e2[1], e2[0])
        u = np.arange(-HALF_LINE, HALF_LINE, 0.5, dtype=np.float32)
        ts = np.array(LINE_OFFSETS, np.float32)
        x = (cx + ts[:, None] * e1[0] + u[None, :] * e2[0]).astype(np.float32)
        y = (cy + ts[:, None] * e1[1] + u[None, :] * e2[1]).astype(np.float32)
        h, w = m.shape
        v = cv2.remap(m, x, y, cv2.INTER_LINEAR)
        bad = ~((x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)) | (cv2.remap(lamp, x, y, cv2.INTER_NEAREST) > 0)
        v[v > LAMP] = TILE
        n = 6
        c = np.cumsum(np.concatenate((np.zeros((v.shape[0], 1), np.float32), v), axis=1), axis=1)
        g = (c[:, 2 * n:] - 2.0 * c[:, n:-n] + c[:, :-2 * n]) / n
        uu = u[n:n + g.shape[1]]
        badc = np.cumsum(np.concatenate((np.zeros((v.shape[0], 1)), bad), axis=1), axis=1)

        def peak(row, sign, lo, hi):
            q = np.where((uu >= lo) & (uu <= hi), sign * g[row], -1e9)
            j = int(np.argmax(q))
            if q[j] < MIN_STEP or j == 0 or j == len(q) - 1:
                return None
            den = q[j - 1] - 2.0 * q[j] + q[j + 1]
            return float(uu[j]) + 0.5 * (0.5 * (q[j - 1] - q[j + 1]) / den if den else 0.0)

        out = []
        for r in range(len(ts)):
            a_ = peak(r, 1.0, -HALF_LINE, 4.0)
            b_ = peak(r, -1.0, max(a_ + 14.0, -4.0), HALF_LINE) if a_ is not None else None
            if a_ is None or b_ is None:
                continue
            j0, j1 = int((a_ - 4.0 + HALF_LINE) * 2), int((b_ + 4.0 + HALF_LINE) * 2)
            if badc[r, min(max(j1, 0), bad.shape[1])] - badc[r, min(max(j0, 0), bad.shape[1])] > 0:
                continue                                             # frame border or lamp within the sticker's span
            out.append(b_ - a_)
        return float(np.median(out)) if len(out) >= 3 else math.nan

    def update(self, bgr, axis, ring_r):
        """Measure the three stickers in this frame; axis and ring_r = the plate's ring in this frame."""
        self.axis = (float(axis[0]), float(axis[1]))
        self.ring_r = float(ring_r)
        self.fresh = True
        m = _metric(bgr)
        lamp = cv2.dilate((m > LAMP).astype(np.uint8), np.ones((3, 3), np.uint8))
        for i in range(3):
            got = self._one(m, lamp, i)
            if got is None:
                self._miss[i] += 1
                self.sides[i], self.w[i] = (math.nan, math.nan), math.nan
            else:
                self._miss[i] = 0
                self.sides[i] = got
                self.w[i] = got[0] if got[0] == got[0] else got[1]
        return self.d

    def take_reference(self, frames=25):
        """Call while the plate rests level at the reference height; True once the reference is set."""
        if self.w0 is not None:
            return True
        self._ref.append(list(self.w))
        if len(self._ref) >= frames:
            med = np.nanmedian(np.array(self._ref[-frames:]), axis=0)
            if not np.isnan(med).any():
                self.w0 = [float(v) for v in med]
                self.d0, self.mid0 = [float(v) for v in self.d], [0.0] * 3
        return self.w0 is not None

    def centres(self):
        """Each sticker's middle in the picture, px (None where not found yet)."""
        return [None if p is None else (self.axis[0] + p[0] * self.ring_r, self.axis[1] + p[1] * self.ring_r) for p in self._pos]

    def rise_mm(self, z0_mm):
        """Each corner's height above the reference from its sticker's size, mm (nan where not seen)."""
        if self.w0 is None:
            return [math.nan] * 3
        return [z0_mm * (w0 / w - 1.0) if w == w else math.nan for w0, w in zip(self.w0, self.w)]
