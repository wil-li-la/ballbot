"""The dashboard picture: camera view with what the detector reported, the sense panel (sense.py), and
the act / plan panel. Drawn from a snapshot of the runtime's telemetry (main.py live_snapshot), in the
dashboard's own process (tools/dashboard.py): drawing inside the runtime took the control loop from 48
to 62 ms exposure-to-servo and from 56 to 44 frames/s (2026-12-08), since Python threads share one lock.
"""
import math

import cv2
import numpy as np

RING_PX_PER_MM = 0.91          # measured 2026-12-07: 93.5 -> 81.6 px for 8.3 -> 9.6 cm
# The same two points as a distance: ring radius ~ 1 / (camera to ring), so the ring is ~88.6 mm from the
# camera at 8.26 cm and a rise of dz reads r0 / r = 1 + dz / 88.6. Used over the full travel (act test),
# where the straight-line px/mm above is ~15 % off at the ends. Rests on the commanded 13 mm being real.
RING_Z0_MM = 88.6
G_MM = 9810.0
SERVO_RANGE_DEG = 180.0        # as controller.py
LEG_COLS = ((80, 80, 255), (80, 220, 80), (255, 170, 60))     # s1 red, s2 green, s3 blue (BGR)
BG = 24


def pulse_us(angle):
    """Servo pulse width for an angle: 500-2500 us over the servo's range (controller.py)."""
    return 500.0 + 2000.0 * angle / SERVO_RANGE_DEG


def need_plate_speed(T, e):
    """Upward plate speed at the impact that keeps a bounce of flight time T going: the ball lands at
    g T / 2 and leaves at e v + (1 + e) u, which must again be g T / 2."""
    return 0.5 * G_MM * T * (1.0 - e) / (1.0 + e)


def _video(s):
    S = 2
    x, y, r, valid, st = s["x"], s["y"], s["r"], s["valid"], s["st"]
    big = cv2.resize(s["frame"], None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    win = s["win"]
    if win:                                              # grey: where the detector searched
        cv2.rectangle(big, (win[0] * S, win[1] * S), (win[2] * S - 1, win[3] * S - 1), (140, 140, 140), 1)
    cv2.drawMarker(big, (int(round(s["center"][0] * S)), int(round(s["center"][1] * S))),   # a float since level_ref
                   (255, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 1)
    if valid:
        cv2.circle(big, (int(x * S), int(y * S)), max(1, int(r * S)), (0, 255, 0), 2)
        cv2.drawMarker(big, (int(x * S), int(y * S)), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    # Is the plate over the camera? white = the picture's centre (the camera's axis), magenta = the
    # plate's centre computed from its ring this frame, with the ring it was fitted to.
    P = lambda px, py: (int(round(px * S)), int(round(py * S)))
    cam_c = (s["frame"].shape[1] / 2.0, s["frame"].shape[0] / 2.0)
    cv2.drawMarker(big, P(*cam_c), (255, 255, 255), cv2.MARKER_CROSS, 22, 1)
    cv2.circle(big, P(*cam_c), 5, (255, 255, 255), 1)
    lines = []
    pl = s.get("plate")
    if pl:
        cv2.circle(big, P(pl[0], pl[1]), int(round(pl[2] * S)), (255, 0, 255), 1)
        cv2.drawMarker(big, P(pl[0], pl[1]), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        cv2.line(big, P(*cam_c), P(pl[0], pl[1]), (255, 0, 255), 1)
        lines.append("plate centre %+.1f, %+.1f px from the camera centre" % (pl[0] - cam_c[0], pl[1] - cam_c[1]))
    k = s.get("stickers")
    if k and k.get("axis"):                             # the three stickers: inner edge, sides, corner height
        for (ang, d, w, mid, z) in k["legs"]:
            if d != d:
                continue
            ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            ex, ey = k["axis"][0] + d * ca, k["axis"][1] + d * sa
            col = (0, 220, 255)
            if w == w:
                for u in (mid - w / 2.0, mid + w / 2.0):
                    a_ = P(ex + 3 * ca - u * sa, ey + 3 * sa + u * ca)
                    b_ = P(ex + 11 * ca - u * sa, ey + 11 * sa + u * ca)
                    cv2.line(big, a_, b_, col, 2)
                cv2.line(big, P(ex - (mid - w / 2.0) * sa, ey + (mid - w / 2.0) * ca),
                         P(ex - (mid + w / 2.0) * sa, ey + (mid + w / 2.0) * ca), col, 2)
            if z == z:
                tx, ty = P(ex - 24 * ca, ey - 24 * sa)
                for c_, th in (((0, 0, 0), 3), (col, 1)):
                    cv2.putText(big, "%+.1f" % z, (tx - 18, ty + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c_, th, cv2.LINE_AA)
        zs = [z for (_, _, _, _, z) in k["legs"] if z == z]
        if len(zs) == 3:
            lines.append("corner heights (mm, stickers): %.1f apart = %s" % (max(zs) - min(zs), "LEVEL" if max(zs) - min(zs) < 2.0 else "TILTED"))
            if pl:
                lines[0] += " (sideways, not a tilt)" if max(zs) - min(zs) < 2.0 else ""
    for i, text in enumerate(lines):
        for c_, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(big, text, (6, big.shape[0] - 46 - 16 * (len(lines) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c_, th, cv2.LINE_AA)
    head = "BALL r=%.1f" % r if valid else "NO BALL"
    if s["z"] is not None:
        head += " z=%.0fmm" % s["z"]
    head += ("  %s n=%s" % (st, s["count"]) if st else "") + "  %.0f fps" % s["fps"]
    for col, th in (((0, 0, 0), 4), (((0, 255, 0) if valid else (0, 0, 255)), 1)):
        cv2.putText(big, head, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th)
    if s["msg"]:
        for col, th in (((0, 0, 0), 4), (((0, 255, 0) if st == "READY" else (0, 255, 255)), 1)):
            cv2.putText(big, s["msg"], (6, big.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th)
    return big


def _act(s, w, marks):
    """Servo commands and pulses; in bounce mode also the plate's commanded and real height, the three
    legs (sent so far, and beyond 'now' what the plan will send), and the push table."""
    b, hv = s["bounce"], s.get("heave")
    now, span, ahead = s["now"], s["span"], s["ahead"]
    H = 486 if b else (372 if hv else 38)
    img = np.full((H, w, 3), BG, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    put = lambda txt, x, y, col=(230, 230, 230), sc=0.4: cv2.putText(img, txt, (x, y), font, sc, col, 1, cv2.LINE_AA)
    put("ACT  tilt %.1f deg @ %.0f" % (s["theta"], s["phi"]), 6, 14)
    sv = s["last_servo"]
    for k in range(3):                                   # per leg: angle sent and the pulse that carries it
        if sv:
            put("s%d %5.1f deg  %4.0f us" % (k + 1, sv[k], pulse_us(sv[k])), 6 + k * 176, 30, LEG_COLS[k])
    if not (b or hv):
        return img
    tele = s["tele"]                                     # t_cmd, t_sensor, h cm, ring px, z
    r0, h0 = s["r0"], s["h0"]
    plan = b["plan"] if b else np.zeros((0, 5))
    cmd = np.column_stack([tele[:, 0], (tele[:, 2] - h0) * 10.0]) if (h0 and len(tele)) else np.zeros((0, 2))
    ok = ~np.isnan(tele[:, 3]) if len(tele) else np.zeros(0, bool)
    rise = (lambda r: RING_Z0_MM * (r0 / r - 1.0)) if hv else (lambda r: (r0 - r) / RING_PX_PER_MM)
    real = np.column_stack([tele[ok, 1], rise(tele[ok, 3])]) if (r0 and ok.any()) else np.zeros((0, 2))
    line = "plate cmd %+5.1f mm" % cmd[-1, 1] if len(cmd) else "plate cmd -"
    line += "   real %+5.1f mm" % real[-1, 1] if len(real) else "   real - (ring not seen)"
    if b:
        nxt = b["t_next"]
        line += "   T %.0f ms" % (1000 * b["T_pred"]) if b["T_pred"] else ""
        line += "   next impact in %+.0f ms" % (1000 * (nxt - now)) if nxt else ""
    elif h0:
        line += "   (0 mm = %.2f cm" % h0 + (", ring %.1f px)" % r0 if r0 else ")")
    put(line, 6, 46)
    x_of = lambda t: np.round((np.asarray(t) - (now - span)) / (span + ahead) * (w - 1)).astype(int)

    def chart(y0, y1, lo, hi, title, series, dotted=(), zero=None):
        y_of = lambda v: np.round(y1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (y1 - y0)).astype(int)
        cv2.rectangle(img, (0, y0), (w - 1, y1), (70, 70, 70), 1)
        if zero is not None:
            cv2.line(img, (0, int(y_of(zero))), (w - 1, int(y_of(zero))), (60, 60, 60), 1)
        cv2.line(img, (int(x_of(now)), y0), (int(x_of(now)), y1), (110, 110, 110), 1)
        for t, col in marks:
            if now - span < t < now + ahead:
                cv2.line(img, (int(x_of(t)), y0), (int(x_of(t)), y1), col, 1)
        for pts, col in series:
            pts = pts[pts[:, 0] > now - span]
            if len(pts) > 1:
                q = np.stack([x_of(pts[:, 0]), y_of(pts[:, 1])], axis=1).astype(np.int32)
                parts = np.split(q, np.where(np.diff(q[:, 0]) >= 40)[0] + 1)          # a gap = not seen
                cv2.polylines(img, [p for p in parts if len(p) > 1], False, col, 1, cv2.LINE_AA)
        for pts, col in dotted:                                                       # planned: dots
            if len(pts):
                xx, yy = np.clip(x_of(pts[:, 0]), 0, w - 2), np.clip(y_of(pts[:, 1]), y0, y1 - 1)
                for dx in (0, 1):
                    for dy in (0, 1):
                        img[yy + dy, xx + dx] = col
        (tw, th), _ = cv2.getTextSize(title, font, 0.36, 1)                # the title on a patch, clear of the curves
        cv2.rectangle(img, (2, y0 + 2), (6 + tw, y0 + 16), (24, 24, 24), -1)
        put(title, 4, y0 + 12, (170, 170, 170), 0.36)
        put("%g" % hi, w - 30, y0 + 12, (120, 120, 120), 0.34)
        put("%g" % lo, w - 30, y1 - 3, (120, 120, 120), 0.34)

    lim = 20.0 if hv else 14.0
    chart(54, 166, -lim, lim, "plate mm: yellow = commanded (dots = planned), cyan = real (from the ring)",
          [(cmd, (0, 255, 255)), (real, (255, 255, 0))],
          dotted=[(np.column_stack([plan[:, 0], (plan[:, 1] - h0) * 10.0]), (0, 255, 255))] if (h0 and len(plan)) else (),
          zero=0.0)
    # the three legs: what was sent, and beyond 'now' what the plan will send
    sent = s["servo"]
    sent = sent[sent[:, 0] > now - span] if len(sent) else sent
    vals = np.concatenate([sent[:, 1:].ravel(), plan[:, 2:].ravel() if len(plan) else np.zeros(0)])
    lo = 5.0 * math.floor(vals.min() / 5.0 - 0.2) if len(vals) else 0.0
    hi = 5.0 * math.ceil(vals.max() / 5.0 + 0.2) if len(vals) else 90.0
    chart(172, 316, lo, hi, "legs deg: s1 red, s2 green, s3 blue   line = sent, dots = planned",
          [(sent[:, [0, k + 1]], LEG_COLS[k]) for k in range(3)] if len(sent) else (),
          dotted=[(plan[:, [0, k + 2]], LEG_COLS[k]) for k in range(3)] if len(plan) else ())

    if not b:
        # act test: which legs sit on their calibration clamp, and how far the plate really went in this window
        y = 334
        for k in range(3):
            if sv:
                lo_k, hi_k = hv["limits"][k]
                at = "AT MIN" if sv[k] <= lo_k + 0.01 else ("AT MAX" if sv[k] >= hi_k - 0.01 else "")
                put("s%d %.1f (%.1f..%.1f) %s" % (k + 1, sv[k], lo_k, hi_k, at), 6 + k * 176, y,
                    (60, 60, 255) if at else (150, 150, 150), 0.36)
        c_in, r_in = cmd[cmd[:, 0] > now - span], real[real[:, 0] > now - span]
        if len(c_in) and len(r_in):
            put("last %.0f s: commanded %+.1f .. %+.1f mm (%.1f)   real %+.1f .. %+.1f mm (%.1f)" % (
                span, c_in[:, 1].min(), c_in[:, 1].max(), np.ptp(c_in[:, 1]),
                r_in[:, 1].min(), r_in[:, 1].max(), np.ptp(r_in[:, 1])), 6, y + 18)
        put("real = from the ring's size in the picture; check the ends with a ruler", 6, H - 6, (120, 120, 120), 0.34)
        return img
    # push table: was every contact from the second on pushed, and was the push on time
    e, lead, dead = b["e"], b["lead"], b["dead"]
    y = 334
    put("PUSH per contact (%s): UP is sent %.0f ms ahead; the plate needs %.0f ms to start" % (
        b["drive"], 1000 * lead, 1000 * dead), 6, y, (170, 170, 170), 0.36)
    y += 16
    put("   #  flight   need   UP sent   plate moved   rising at   predicted  push", 6, y, (170, 170, 170))
    y += 13
    put("          ms   mm/s   ms ahead   ms after UP   contact mm/s   ms off", 6, y, (120, 120, 120), 0.36)
    fmt = lambda v, f="%.0f": "-" if v is None else f % v
    row = "%4s  %6s  %5s  %8s  %11s  %10s  %9s  %s"
    T = b["T_pred"]
    if b["state"] == "FLIGHT" and T:
        y += 15
        put(row % ("next", fmt(1000 * T), fmt(need_plate_speed(T, e)), "", "", "",
                   "in %+.0f" % (1000 * (nxt - now)) if nxt else "", ""), 6, y, (255, 0, 255))
    for r in b["bounces"][::-1][:7]:
        y += 15
        T = r["T"]
        # on time = sent early enough for the plate to be moving, and not so early that it has finished
        if r["n"] < 2:
            verdict, col = "(first)", (150, 150, 150)
        elif r["lead"] is None:
            verdict, col = "NO PUSH", (60, 60, 255)
        elif dead + 0.01 <= r["lead"] <= lead + 0.08:
            verdict, col = "ok", (80, 220, 80)
        else:
            verdict, col = "early" if r["lead"] > lead + 0.08 else "late", (0, 200, 255)
        put(row % (r["n"], fmt(T and 1000 * T), fmt(T and need_plate_speed(T, e)),
                   fmt(r["lead"] and 1000 * r["lead"]), fmt(r["moved"] and 1000 * r["moved"]), fmt(r["u"], "%+.0f"),
                   fmt(None if r["err"] is None else 1000 * r["err"], "%+.0f"), verdict), 6, y, col)
    put("need = plate speed that would keep that flight time; predicted = predicted - seen contact time", 6, H - 6,
        (120, 120, 120), 0.34)
    return img


LEG_NAMES = ("s1 (out 13)", "s2 (out 11)", "s3 (out 14)")


def _legs_io(rows, w, h):
    """Per leg: input = the pulse sent to its servo (us), output = its corner's height from the sticker
    (mm, 0 = the reference at 8.26 cm). Green = while the pulse was falling (leg going up), orange =
    while it was rising (leg going down), white = now. The gap between the two colours at one pulse is
    that leg's lost motion; where a branch goes flat the leg has stopped following."""
    img = np.full((h, w, 3), BG, np.uint8)
    put = lambda text, x, y, col=(200, 200, 200), sc=0.4: cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)
    put("each leg: INPUT pulse (us) -> OUTPUT its corner's height (mm, sticker)", 6, 12)
    put("green = leg going up", 6, 26, (60, 200, 60))
    put("orange = going down", 160, 26, (0, 150, 255))
    put("white = now", 310, 26, (255, 255, 255))
    us = 500.0 + rows[:, 1:4] * (2000.0 / 180.0)
    z = rows[:, 4:7]
    ok = ~np.isnan(z)
    if not ok.any():
        return img
    zlo, zhi = float(np.nanmin(z)) - 1.0, float(np.nanmax(z)) + 1.0
    zlo, zhi = min(zlo, -3.0), max(zhi, 3.0)
    pw = w // 3
    top, bot = 66, h - 46
    for i in range(3):
        x0, x1 = i * pw + 34, (i + 1) * pw - 8
        u, zz, m = us[:, i], z[:, i], ok[:, i]
        ulo, uhi = float(u.min()) - 5.0, float(u.max()) + 5.0
        if uhi - ulo < 60.0:
            mid = 0.5 * (ulo + uhi)
            ulo, uhi = mid - 30.0, mid + 30.0
        X = lambda v: int(x0 + (v - ulo) / (uhi - ulo) * (x1 - x0))
        Y = lambda v: int(bot - (v - zlo) / (zhi - zlo) * (bot - top))
        cv2.rectangle(img, (x0, top), (x1, bot), (70, 70, 70), 1)
        if zlo < 0 < zhi:
            cv2.line(img, (x0, Y(0.0)), (x1, Y(0.0)), (70, 70, 70), 1)
        du = np.gradient(u) if len(u) > 2 else np.zeros_like(u)
        dirn = np.zeros(len(u))                       # last direction the pulse moved in
        last = 0.0
        for k in range(len(u)):
            if abs(du[k]) > 0.05:
                last = -1.0 if du[k] < 0 else 1.0
            dirn[k] = last
        n = len(u)
        px = (x0 + (u - ulo) / (uhi - ulo) * (x1 - x0)).astype(int)
        py = (bot - (np.where(m, zz, 0.0) - zlo) / (zhi - zlo) * (bot - top)).astype(int)
        fade = (0.45 + 0.55 * np.arange(n) / max(n - 1, 1))[:, None]
        cols = np.where(dirn[:, None] < 0, (60, 200, 60), np.where(dirn[:, None] > 0, (0, 150, 255), (150, 150, 150))) * fade
        keep = m & (py > top) & (py < bot - 1)
        for dx_, dy_ in ((0, 0), (1, 0), (0, 1), (1, 1)):                # 2 x 2 px a point, drawn in one go
            img[py[keep] + dy_, px[keep] + dx_] = cols[keep].astype(np.uint8)
        k = n - 1
        put(LEG_NAMES[i], x0, top - 16, (255, 255, 255), 0.45)
        if m[k]:
            cv2.circle(img, (X(u[k]), Y(zz[k])), 4, (255, 255, 255), 1)
            put("%.0f us -> %+.1f mm" % (u[k], zz[k]), x0, top - 3, (255, 255, 255))
        put("%.0f" % ulo, x0 - 4, bot + 13)
        put("%.0f us" % uhi, x1 - 46, bot + 13)
        put("%+.0f" % zhi, i * pw + 2, top + 8)
        put("%+.0f" % zlo, i * pw + 2, bot)
        # lost motion: the height gap between the two branches at the middle pulse
        mid = 0.5 * (float(u.min()) + float(u.max()))
        near = m & (np.abs(u - mid) < 0.08 * max(float(u.max() - u.min()), 1.0))
        up_, dn_ = near & (dirn < 0), near & (dirn > 0)
        if up_.sum() >= 3 and dn_.sum() >= 3:
            gap = float(np.mean(zz[dn_]) - np.mean(zz[up_]))
            put("gap up/down %.1f mm" % gap, x0 - 28, bot + 40, (0, 220, 255), 0.38)
        good = zz[m]
        if len(good) > 10:                                # robust ends: single bad readings do not count
            put("%.1f mm per %.0f us" % (float(np.percentile(good, 98) - np.percentile(good, 2)), float(u.max() - u.min())), x0 - 28, bot + 27, (0, 220, 255), 0.38)
    return img


def render(s, mon):
    """The whole dashboard picture for snapshot s. mon = a SenseMonitor to draw the sense panel with
    (its rows are replaced by the snapshot's)."""
    mon.rows, mon.events, mon.r_rest = s["sense_rows"], s["sense_events"], s["r_rest"]
    b = s["bounce"]
    marks = []
    if b:
        marks = [(t, (255, 255, 255)) for t in b["impacts"]] + [(t, (255, 0, 255)) for t in b["targets"] if t > s["now"] - 0.2]
    video = _video(s)
    w = video.shape[1]
    lower = mon.panel(w, s["now"], s["span"], s["ahead"], marks)
    if s.get("heave") and s.get("legs_io") is not None:      # act test with stickers: no ball charts
        lower = _legs_io(s["legs_io"], w, lower.shape[0])
    left = np.vstack([video, lower])
    act = _act(s, w, marks)
    if not (b or s.get("heave")):
        return np.vstack([left, act])
    right = np.full((left.shape[0], w, 3), BG, np.uint8)     # bounce: act / plan as a second column
    right[:min(act.shape[0], left.shape[0])] = act[:left.shape[0]]
    return np.hstack([left, right])
