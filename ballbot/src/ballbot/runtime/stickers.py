"""Three white stickers on the plate, one over each leg: each leg's own height, seen by the camera.

The ring gives the plate's height and where its centre is in the picture, but a shifted centre can be a
tilt or the plate moved sideways, and the ring cannot tell which. A sticker sits on the plate above one
leg; the camera looks up from the plate's axis, so the sticker's inner edge (the side towards the centre)
is seen at a distance from the axis point that grows as that corner comes down towards the camera:

    d = f * rho / Z          ->      Z / Z_ref = d_ref / d

But the plate also slides sideways by several mm (joint slop: it stays level and moves 5-6 mm when it
comes down to its lowest, 2-3 mm with the direction of travel), and a sideways move changes d exactly
as a tilt would, for the stickers as for the ring's centre. So the edge only locates the sticker. Its
height comes from its width, which a sideways move does not change (the stickers are 25 mm wide):

    w = f * 25 mm / Z        ->      Z / Z_ref = w_ref / w

and the sideways move is then what the ring's centre shows, since the plate is level. Recorded 2026-12-08 on
a slow sweep without any compensation: the three corners by width stayed within 1-2 mm of each other
and of the ring's height while the ring's centre moved 8 px and the inner edges 6 px.

Measured 2026-12-08 (2.5 cm stickers at the legs' image directions 31 / 270 / 146 deg, frames of a slow
sweep): the tile -> sticker step is clear in lightness minus twice Lab b (the sticker is lighter and
bluer than the ceiling seen through the clear plate), found on every frame, 0.3-0.4 mm of jitter per
frame, and the three corner heights average to the ring's own height within 1 %.

The sensor is 16:9 at its full field of view (imx708: 4608x2592), so the sticker over s2 runs off the top
of the picture; its inner edge is inside, and only that edge is used.
"""
import math

import cv2
import numpy as np

# 2026-12-08 evening: the user moved the stickers ~20 mm towards the centre (they left the frame at the
# bottom of the travel); before that 31 / 270 / 146 deg at 72 / 49 / 68 px.
LEGS = (("s1", 25.0), ("s2", 268.0), ("s3", 150.0))     # image direction of each sticker from the axis, deg
D_GUESS = (45.0, 45.0, 45.0)                            # px from the ring centre to the inner edge ...
D_GUESS_RING = 95.0                                     # ... when the ring radius is this many px
HALF_WIN = 14.0                                         # px searched either side of the last position
OFFSETS = tuple(range(-8, 9, 2))                        # parallel rays across the sticker, px
MIN_STEP = 8.0
LOST_FRAMES = 20
SIDE_DEPTHS = (3.0, 5.0, 7.0, 9.0, 11.0)                # px beyond the inner edge where the sides are read
SIDE_HALF = 34.0                                        # px either side of the ray
SIDE_MIN_STEP = 6.0
SIDE_SCAN = (0.0, 16.0, -16.0, 28.0, -28.0)             # px across the ray tried in turn while a sticker's sides are not found
# The ceiling lamps seen through the plate are far brighter than a sticker (metric ~100 against ~50, tiles
# ~35); the sticker over s3 now sits right beside one. Anything above LAMP is not sticker: it counts as
# tile, and a sticker side that touches it is not read (the paper lets the lamp through, so the side is
# then somewhere under the glare).
LAMP = 72.0
LAMP_FILL = 35.0
WIDTH_PER_RING = (0.30, 0.44)                           # sticker width / ring radius accepted (0.37 measured)


class StickerTracker:
    def __init__(self):
        self.axis = None                  # fixed image point the distances are measured from
        self.d = [math.nan] * 3           # inner-edge distance per leg this frame, px
        self.w = [math.nan] * 3           # sticker width across the ray, px
        self.mid = [math.nan] * 3         # the sticker's middle across the ray, px (sideways position)
        self.d0 = None                    # the three of them at the reference (level plate at 8.26 cm)
        self.w0 = None
        self.mid0 = None
        self._last = list(D_GUESS)
        self._miss = [0] * 3
        # where across its ray each sticker's middle is, px: the rays and the side search follow it (the
        # stickers are stuck by hand, not centred on the directions in LEGS)
        self._u0 = [0.0] * 3
        self._wmiss = [0] * 3
        self._ref = []
        self.fresh = False                # a new measurement since it was last used

    def update(self, bgr, axis, ring_r):
        """Measure the three stickers in this frame. axis = the plate's centre in this frame (the ring's):
        the stickers are fixed to the plate, so that is where to look from; the plate itself slides up to
        10 px in the picture and a fixed point lost them."""
        self.axis = (float(axis[0]), float(axis[1]))
        self.ring_r = float(ring_r)
        self.fresh = True
        # every ray of every sticker in one resampling: rows = rays, columns = steps of 0.5 px outward
        steps = np.arange(-HALF_WIN - 4.0, HALF_WIN + 4.0, 0.5, dtype=np.float32)
        wide = np.arange(-2.0 * HALF_WIN - 4.0, 2.0 * HALF_WIN + 4.0, 0.5, dtype=np.float32)
        if any(k > LOST_FRAMES for k in self._miss):       # lost: look twice as far, for every sticker
            steps = wide
        offs = np.array(OFFSETS, np.float32)
        xs, ys, d_of = [], [], []
        for i, (_, ang) in enumerate(LEGS):
            a = math.radians(ang)
            ca, sa = math.cos(a), math.sin(a)
            ds = self._last[i] + steps
            xs.append(self.axis[0] + ds[None, :] * ca - (offs[:, None] + self._u0[i]) * sa)
            ys.append(self.axis[1] + ds[None, :] * sa + (offs[:, None] + self._u0[i]) * ca)
            d_of.append(ds)
        x = np.concatenate(xs).astype(np.float32)
        y = np.concatenate(ys).astype(np.float32)
        h, w = bgr.shape[:2]
        inside = (x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)
        lab = cv2.cvtColor(cv2.remap(bgr, x, y, cv2.INTER_LINEAR), cv2.COLOR_BGR2LAB).astype(np.float32)
        m = lab[:, :, 0] * (100.0 / 255.0) - 2.0 * (lab[:, :, 2] - 128.0)
        m[m > LAMP] = LAMP_FILL
        n, nr = 8, len(OFFSETS)                                          # 4 px each side of the step
        c = np.cumsum(np.concatenate((np.zeros((m.shape[0], 1), np.float32), m), axis=1), axis=1)
        g = (c[:, 2 * n:] - 2.0 * c[:, n:-n] + c[:, :-2 * n]) / n        # mean after - mean before
        full = (np.cumsum(np.concatenate((np.zeros((m.shape[0], 1)), inside), axis=1), axis=1))
        g[(full[:, 2 * n:] - full[:, :-2 * n]) < 2 * n] = -1e9           # a step that leaves the frame
        for i in range(3):
            found = []
            for r in range(i * nr, (i + 1) * nr):
                k = int(np.argmax(g[r]))
                if g[r, k] < MIN_STEP:
                    continue
                sub = 0.0
                if 0 < k < g.shape[1] - 1 and g[r, k - 1] > -1e8 and g[r, k + 1] > -1e8:
                    den = g[r, k - 1] - 2.0 * g[r, k] + g[r, k + 1]
                    sub = 0.5 * (g[r, k - 1] - g[r, k + 1]) / den if den else 0.0
                found.append(d_of[i][n + k] + 0.5 * sub)
            d = float(np.median(found)) if len(found) >= 4 else math.nan
            self.d[i] = d
            if math.isnan(d):
                self._miss[i] += 1
                if self._miss[i] > LOST_FRAMES:
                    self._last[i] = D_GUESS[i] * self.ring_r / D_GUESS_RING
            else:
                self._miss[i], self._last[i] = 0, d
        self._sides(bgr)
        return self.d

    def _sides(self, bgr):
        """Width and middle of each sticker: its two side edges on lines across the ray, a few px
        beyond the inner edge."""
        u = np.arange(-SIDE_HALF, SIDE_HALF, 0.5, dtype=np.float32)
        deps = np.array(SIDE_DEPTHS, np.float32)
        xs, ys = [], []
        for i, (_, ang) in enumerate(LEGS):
            a = math.radians(ang)
            ca, sa = math.cos(a), math.sin(a)
            dd = (self.d[i] if self.d[i] == self.d[i] else self._last[i]) + deps
            xs.append(self.axis[0] + dd[:, None] * ca - (u[None, :] + self._u0[i]) * sa)
            ys.append(self.axis[1] + dd[:, None] * sa + (u[None, :] + self._u0[i]) * ca)
        x = np.concatenate(xs).astype(np.float32)
        y = np.concatenate(ys).astype(np.float32)
        h, w = bgr.shape[:2]
        inside = (x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)
        lab = cv2.cvtColor(cv2.remap(bgr, x, y, cv2.INTER_LINEAR), cv2.COLOR_BGR2LAB).astype(np.float32)
        m = lab[:, :, 0] * (100.0 / 255.0) - 2.0 * (lab[:, :, 2] - 128.0)
        lamp = m > LAMP
        m[lamp] = LAMP_FILL
        n, nd = 6, len(SIDE_DEPTHS)
        c = np.cumsum(np.concatenate((np.zeros((m.shape[0], 1), np.float32), m), axis=1), axis=1)
        g = (c[:, 2 * n:] - 2.0 * c[:, n:-n] + c[:, :-2 * n]) / n
        full = np.cumsum(np.concatenate((np.zeros((m.shape[0], 1)), inside), axis=1), axis=1)
        out = (full[:, 2 * n:] - full[:, :-2 * n]) < 2 * n
        uu = u[n:n + g.shape[1]]

        def peak(row, sign, lo, hi):
            v = np.where((uu >= lo) & (uu <= hi) & ~out[row], sign * g[row], -1e9)
            k = int(np.argmax(v))
            if v[k] < SIDE_MIN_STEP:
                return None
            sub = 0.0
            if 0 < k < len(v) - 1 and v[k - 1] > -1e8 and v[k + 1] > -1e8:
                den = v[k - 1] - 2.0 * v[k] + v[k + 1]
                sub = 0.5 * (v[k - 1] - v[k + 1]) / den if den else 0.0
            return float(uu[k]) + 0.5 * sub

        for i in range(3):
            ls, rs = [], []
            for r in range(i * nd, (i + 1) * nd):
                # left side = the strongest tile -> sticker step, right side = the strongest step back
                # at least half a sticker further on (the sticker need not be centred on the ray)
                a_ = peak(r, 1.0, -SIDE_HALF, SIDE_HALF - 16.0)
                b_ = peak(r, -1.0, a_ + 16.0, SIDE_HALF) if a_ is not None else None
                if a_ is not None and b_ is not None:
                    # a side that may lie outside the picture: the step found is not the sticker's
                    # (at the bottom of the travel the two lower stickers reach the frame's edge)
                    wmax = WIDTH_PER_RING[1] * self.ring_r
                    if out[r][((uu >= b_) & (uu <= a_ + wmax)) | ((uu >= b_ - wmax) & (uu <= a_))].any():
                        continue
                    if lamp[r][(u >= a_ - 5.0) & (u <= b_ + 5.0)].any():
                        continue
                    ls.append(a_)
                    rs.append(b_)
            wv = mv = math.nan
            if len(ls) >= 2:
                wv, mv = float(np.median(rs) - np.median(ls)), float(0.5 * (np.median(rs) + np.median(ls)))
                # a 25 mm sticker on a ring of ~68 mm radius: anything else is another edge (the ring,
                # the frame, a lamp). Against the ring and not against the last width, which locked a
                # sticker out for good after one bad reading while the plate was moved into place.
                if not (WIDTH_PER_RING[0] * self.ring_r <= wv <= WIDTH_PER_RING[1] * self.ring_r):
                    wv = mv = math.nan
            if wv == wv:
                self._wmiss[i] = 0
                mv += self._u0[i]                              # from the ray, not from the moving window
                self._u0[i] += 0.3 * (mv - self._u0[i])
            else:
                self._wmiss[i] += 1
                if self._wmiss[i] % 6 == 0:                    # not found: look to one side, then the other
                    self._u0[i] = SIDE_SCAN[(self._wmiss[i] // 6) % len(SIDE_SCAN)]
            self.w[i], self.mid[i] = wv, mv

    def take_reference(self, frames=25):
        """Call while the plate rests level at the reference height; True once the reference is set."""
        if self.d0 is not None:
            return True
        if not any(math.isnan(v) for v in (*self.d, *self.w, *self.mid)):
            self._ref.append([*self.d, *self.w, *self.mid])
        if len(self._ref) >= frames:
            med = [float(v) for v in np.median(np.array(self._ref), axis=0)]
            self.d0, self.w0, self.mid0 = med[:3], med[3:6], med[6:]
        return self.d0 is not None

    def rise_mm(self, z0_mm):
        """Each corner's height above the reference from its sticker's width, mm (nan where not seen)."""
        if self.w0 is None:
            return [math.nan] * 3
        return [z0_mm * (w0 / w - 1.0) if w == w else math.nan for w0, w in zip(self.w0, self.w)]
