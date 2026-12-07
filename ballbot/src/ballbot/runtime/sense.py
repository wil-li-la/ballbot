"""Sense telemetry: what the camera said about the ball, frame by frame, and how good that was.

"Good" sensing here means three things, each shown as a number and as a chart under the live view:
  continuous            the ball is reported in every frame while it is there (seen %, dropouts, longest gap)
  few false detections  nothing that is not the ball gets reported. Without ground truth this can only be
                        counted by its symptoms: tracks that die within SHORT_TRACK_S (a real ball stays),
                        and jumps no ball can make (JUMP_*_MM_S between two frames)
  real time             a measurement is available soon after the light hit the sensor (exposure ->
                        detection done, per frame) and frames come at a steady rate

Positions are in mm on the plate plane relative to the plate centre, corrected for height (a higher
ball's image is pulled towards the optical axis). Height is z = D (r_rest / r - 1) from the image radius,
the same formula bounce mode uses; outside bounce mode r_rest is learnt here from a steady second of
radii (the ball is then resting on the plate; a ball held perfectly still in the hand would fool it).

Frames without the ball are bridged, for up to PRED_MAX_S, by where the ball's own motion puts it: a
straight line sideways and, when it was in the air, free fall (with one bounce at the plate). That is a
prediction, drawn faint, and it never counts as "seen".
"""
from collections import deque

import cv2
import numpy as np

NAN = float("nan")
# columns of a row
T, AGE, VALID, HIT, XM, YM, XF, YF, Z, R, XP, YP, ZP = range(13)
NCOL = 13


class SenseMonitor:
    WINDOW_S = 5.0            # the numbers are over this long
    EVENT_S = 60.0            # suspect events are counted over this long
    SHORT_TRACK_S = 0.3       # a reported track shorter than this was probably not the ball
    JUMP_XY_MM_S = 1500.0     # a rolling or bouncing ball here stays well under 1 m/s sideways
    JUMP_Z_MM_S = 4000.0      # a 15 cm drop lands at 1.7 m/s; radius noise gives up to ~0.5 m/s
    XY_STEPS = (5.0, 10.0, 20.0, 40.0, 80.0)
    PRED_MAX_S = 0.4          # predict through gaps up to this long
    PRED_FIT_S = 0.15         # ... from the measurements of this long before the gap (3 to 6 of them)
    AIR_MM = 12.0             # above this the ball is taken to be in free fall
    G = 9810.0                # mm/s^2
    E = 0.8                   # restitution used when a prediction runs through an impact

    def __init__(self, D_mm, r_rest_px, optical_center_px):
        self.D = float(D_mm)
        self.r_rest = float(r_rest_px)
        self.oc = (float(optical_center_px[0]), float(optical_center_px[1]))
        self.rows = deque(maxlen=900)
        self.events = deque(maxlen=300)          # (t, "short" | "jump")
        self.z = None
        self._rest_r = deque(maxlen=50)
        self._run_t0 = None                      # when the current reported track began
        self._prev = None                        # last raw detection (t, xm, ym, z)
        self._scale_i = 1
        self._hist = deque(maxlen=6)             # last reported (t, x, y, z) mm
        self._fit = None                         # motion fitted at the start of the current gap

    # ------------------------------------------------------------------ recording
    def _plane(self, x, y, z, mm_per_px, center):
        s = (self.D + max(z, 0.0)) / self.D if z is not None else 1.0
        return ((self.oc[0] + (x - self.oc[0]) * s - center[0]) * mm_per_px,
                (self.oc[1] + (y - self.oc[1]) * s - center[1]) * mm_per_px)

    def record(self, t, t_done, valid, det, filt, mm_per_px, center, z=None, r_rest=None):
        """One processed frame. t = sensor exposure time, t_done = when its detection was finished,
        det = this frame's raw circle (x, y, r) px or None, filt = the reported (filtered) centre px when
        valid. z / r_rest: bounce mode passes its own (one source for the height); otherwise both are
        worked out here."""
        if r_rest is not None:
            self.r_rest = r_rest
        r = det[2] if det is not None else None
        if z is None and valid and r:
            if r_rest is None:
                self._learn_rest(r)
            z = self.D * (self.r_rest / r - 1.0)
        self.z = z if valid else None
        xm = ym = xf = yf = NAN
        if det is not None:
            z_det = z if z is not None else (self.D * (self.r_rest / r - 1.0) if r else None)
            xm, ym = self._plane(det[0], det[1], z_det, mm_per_px, center)
            p = self._prev
            if p is not None and 0 < t - p[0] <= 0.1 and z_det is not None and p[3] is not None:
                dt = t - p[0]
                if (np.hypot(xm - p[1], ym - p[2]) / dt > self.JUMP_XY_MM_S
                        or abs(z_det - p[3]) / dt > self.JUMP_Z_MM_S):
                    self.events.append((t, "jump"))
            self._prev = (t, xm, ym, z_det)
        if valid and filt is not None:
            xf, yf = self._plane(filt[0], filt[1], z, mm_per_px, center)
        if valid and self._run_t0 is None:
            self._run_t0 = t
        elif not valid and self._run_t0 is not None:
            if self.rows and self.rows[-1][T] - self._run_t0 < self.SHORT_TRACK_S:
                self.events.append((t, "short"))
            self._run_t0 = None
        xp = yp = zp = NAN
        if valid and z is not None and xf == xf:
            self._hist.append((t, xf, yf, z))
            self._fit = None
        else:
            if self._fit is None:
                self._fit = self._fit_motion() or False
            if self._fit:
                xp, yp, zp = self._predict(t)
        self.rows.append((t, (t_done - t) * 1e3, float(valid), float(det is not None), xm, ym, xf, yf,
                          NAN if self.z is None else self.z, NAN if r is None else r, xp, yp, zp))

    def _fit_motion(self):
        h = [p for p in self._hist if self._hist[-1][0] - p[0] <= self.PRED_FIT_S]
        if len(h) < 3:
            return None
        a = np.array(h)
        t0 = a[-1, 0]
        tt = a[:, 0] - t0
        A = np.column_stack([np.ones_like(tt), tt])
        cx = np.linalg.lstsq(A, a[:, 1], rcond=None)[0]
        cy = np.linalg.lstsq(A, a[:, 2], rcond=None)[0]
        air = a[-1, 3] > self.AIR_MM
        if air:                                   # z = z0 + v t - g t^2 / 2
            cz = np.linalg.lstsq(A, a[:, 3] + 0.5 * self.G * tt * tt, rcond=None)[0]
        else:
            cz = (float(np.median(a[:, 3])), 0.0)
        return t0, cx, cy, cz, air

    def _predict(self, t):
        t0, cx, cy, cz, air = self._fit
        d = t - t0
        if d > self.PRED_MAX_S:
            return NAN, NAN, NAN
        z = cz[0]
        if air:
            z = cz[0] + cz[1] * d - 0.5 * self.G * d * d
            if z < 0.0:                           # it has reached the plate: one bounce
                th = (cz[1] + np.sqrt(cz[1] ** 2 + 2 * self.G * max(cz[0], 0.0))) / self.G
                v = self.E * (self.G * th - cz[1])
                z = max(v * (d - th) - 0.5 * self.G * (d - th) ** 2, 0.0)
        return cx[0] + cx[1] * d, cy[0] + cy[1] * d, z

    def _learn_rest(self, r):
        self._rest_r.append(r)
        if len(self._rest_r) == self._rest_r.maxlen:
            if max(self._rest_r) - min(self._rest_r) < 1.0:
                self.r_rest = float(np.median(self._rest_r))
            self._rest_r.clear()

    # ------------------------------------------------------------------ numbers
    def stats(self, a=None):
        """Numbers over the last WINDOW_S (a = rows as an array, newest last)."""
        if a is None:
            a = np.array(self.rows, dtype=float).reshape(-1, NCOL)
        if len(a) < 3:
            return None
        now = a[-1, T]
        a = a[a[:, T] > now - self.WINDOW_S]
        v = a[:, VALID] > 0
        t = a[:, T]
        # gaps = runs of frames without the ball that follow a frame with it (a gap still open counts)
        drops, gap_max, i = 0, 0.0, 0
        while i < len(v):
            if not v[i] and i > 0 and v[i - 1]:
                j = i
                while j < len(v) and not v[j]:
                    j += 1
                drops += 1
                gap_max = max(gap_max, (t[j] if j < len(v) else now) - t[i - 1])
                i = j
            else:
                i += 1
        dts = np.diff(t)
        ev = [k for te, k in self.events if te > now - self.EVENT_S]
        last = a[-1]
        return {
            "seen": float(v.mean()), "any": bool(v.any()), "drops": drops, "gap_ms": gap_max * 1e3,
            "age_med": float(np.median(a[:, AGE])), "age_p90": float(np.percentile(a[:, AGE], 90)),
            "fps": 1.0 / float(np.median(dts)) if len(dts) and np.median(dts) > 0 else 0.0,
            "dt_max_ms": float(dts.max()) * 1e3 if len(dts) else 0.0,
            "short": ev.count("short"), "jump": ev.count("jump"),
            "x": last[XF], "y": last[YF], "z": last[Z], "r": last[R],
        }

    # ------------------------------------------------------------------ drawing
    def panel(self, w, now, span_s, ahead_s=0.0, marks=()):
        """Image (w wide): three lines of numbers, a seen/not-seen strip, then x, y, height and latency
        over the last span_s, time running right, 'now' at the grey line. marks = [(t, bgr)] vertical
        lines on the height chart (bounce mode: impacts seen and predicted)."""
        CH, TOP = 76, 62
        H = TOP + 4 * (CH + 4)
        img = np.full((H, w, 3), 24, np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        put = lambda s, x, y, col=(230, 230, 230), sc=0.4: cv2.putText(img, s, (x, y), font, sc, col, 1, cv2.LINE_AA)
        a = np.array(self.rows, dtype=float).reshape(-1, NCOL)
        st = self.stats(a)
        if st is None:
            put("SENSE  waiting for frames", 6, 13)
            return img
        f = lambda v, fmt: "-" if np.isnan(v) else fmt % v
        put("seen %.0f%% (%g s)  drops %d  longest gap %s   suspect: short %d  jump %d" % (
            100 * st["seen"], self.WINDOW_S, st["drops"], "%.0f ms" % st["gap_ms"] if st["any"] else "-",
            st["short"], st["jump"]), 6, 13)
        put("latency %.0f / %.0f ms median / p90   %.0f fps   worst frame gap %.0f ms" % (
            st["age_med"], st["age_p90"], st["fps"], st["dt_max_ms"]), 6, 28)
        put("ball  x %s  y %s  z %s mm   r %s px (rest %.1f)" % (
            f(st["x"], "%+.1f"), f(st["y"], "%+.1f"), f(st["z"], "%.0f"), f(st["r"], "%.1f"), self.r_rest), 6, 43)

        a = a[a[:, T] > now - span_s]
        if len(a) == 0:
            return img
        t = a[:, T]
        xpix = lambda tt: np.round((np.asarray(tt) - (now - span_s)) / (span_s + ahead_s) * (w - 1)).astype(int)
        tx = np.clip(xpix(t), 0, w - 2)
        xn = int(xpix(now))

        # strip: green = ball reported, yellow = a circle found but not (yet) reported, red = nothing
        col = np.where((a[:, VALID] > 0)[:, None], (0, 200, 0),
                       np.where((a[:, HIT] > 0)[:, None], (0, 200, 220), (40, 40, 200))).astype(np.uint8)
        px = np.arange(tx[0], tx[-1] + 2)                           # each frame's colour until the next frame
        img[52:58, px] = col[np.searchsorted(tx, px, side="right") - 1][None, :, :]
        for te, k in self.events:                                   # suspect events: ticks above the strip
            if now - span_s < te <= now:
                cv2.line(img, (int(xpix(te)), 46), (int(xpix(te)), 51),
                         (255, 0, 255) if k == "jump" else (0, 140, 255), 1)

        gap_s = max(0.05, 2.5 * float(np.median(np.diff(t)))) if len(t) > 2 else 0.07

        def chart(i, lo, hi, title, dots=(), lines=(), zero=None, vmarks=()):
            y0, y1 = TOP + i * (CH + 4), TOP + i * (CH + 4) + CH
            cv2.rectangle(img, (0, y0), (w - 1, y1), (70, 70, 70), 1)
            ypix = lambda v: np.round(y1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (y1 - y0)).astype(int)
            if zero is not None:
                cv2.line(img, (0, int(ypix(zero))), (w - 1, int(ypix(zero))), (60, 60, 60), 1)
            cv2.line(img, (xn, y0), (xn, y1), (110, 110, 110), 1)
            for tm, c in vmarks:
                if now - span_s < tm < now + ahead_s:
                    cv2.line(img, (int(xpix(tm)), y0), (int(xpix(tm)), y1), c, 1)
            for c_i, c in dots:
                ok = ~np.isnan(a[:, c_i])
                yy = np.clip(ypix(a[ok, c_i]), y0, y1 - 1)
                for dx in (0, 1):
                    for dy in (0, 1):
                        img[yy + dy, tx[ok] + dx] = c
            for c_i, c in lines:
                ok = ~np.isnan(a[:, c_i])
                if ok.sum() < 2:
                    continue
                pts = np.stack([tx[ok], ypix(a[ok, c_i])], axis=1).astype(np.int32)
                parts = np.split(pts, np.where(np.diff(t[ok]) > gap_s)[0] + 1)    # a gap = not seen
                cv2.polylines(img, [p for p in parts if len(p) > 1], False, c, 1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(title, font, 0.36, 1)                # the title on a patch, clear of the curves
            cv2.rectangle(img, (2, y0 + 2), (6 + tw, y0 + 16), (24, 24, 24), -1)
            put(title, 4, y0 + 12, (170, 170, 170), 0.36)
            put("%g" % hi, w - 30, y0 + 12, (120, 120, 120), 0.34)
            put("%g" % lo, w - 30, y1 - 3, (120, 120, 120), 0.34)

        # x and y share one scale that follows the data in steps (and only shrinks with some margin)
        xy = a[:, [XF, YF]]
        m = float(np.nanmax(np.abs(xy))) if np.isfinite(xy).any() else 0.0
        S = self.XY_STEPS
        while self._scale_i < len(S) - 1 and m > S[self._scale_i]:
            self._scale_i += 1
        if self._scale_i > 0 and m < 0.6 * S[self._scale_i - 1]:
            self._scale_i -= 1
        s = S[self._scale_i]
        grey = (120, 120, 120)
        chart(0, -s, s, "ball x mm from centre (grey = raw, faint = predicted while not seen)",
              dots=[(XM, grey), (XP, (0, 90, 140))], lines=[(XF, (0, 165, 255))], zero=0.0)
        chart(1, -s, s, "ball y mm", dots=[(YM, grey), (YP, (140, 110, 0))], lines=[(YF, (255, 200, 0))], zero=0.0)
        chart(2, -10.0, 200.0, "ball height mm" + ("   white = impact seen, magenta = predicted" if marks else ""),
              lines=[(Z, (0, 255, 0))], dots=[(Z, (0, 255, 0)), (ZP, (0, 130, 0))], zero=0.0, vmarks=marks)
        chart(3, 0.0, 150.0, "latency ms: exposure -> detection done, each frame", lines=[(AGE, (255, 255, 255))])
        return img
