import math
import time
import cv2
from picamera2 import Picamera2, Preview
from libcamera import Transform
import numpy as np
from collections import deque
import threading

from .plate import PlateTracker

def _load_camera_geometry():
    """config/camera.json: mm_per_px (frame scale on the plate) and plate_center_px (setpoint), both in the
    frame take_picture() returns. Measure again whenever the camera, its lens or its mount changes."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[3] / "config" / "camera.json"
    try:
        text = p.read_text().strip()
    except FileNotFoundError:
        text = ""
    return json.loads(text) if text else {}


def _load_camera_map():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[3] / "config" / "camera_map.json"
    try:
        return json.loads(p.read_text())
    except FileNotFoundError:
        return {}


def _circle_3pt(x1, y1, x2, y2, x3, y3):
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-6:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return ux, uy, math.hypot(x1 - ux, y1 - uy)


def _circle_lsq(x, y):
    """Algebraic (Kasa) least-squares circle fit."""
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a / 2, bb / 2
    return cx, cy, math.sqrt(max(c + cx * cx + cy * cy, 0.0))


class Camera:
    #1640, 1232
    def __init__(self, resolution=(1640, 1232), format="RGB888", detector="shape"):
        self.picam2 = Picamera2()
        model = self.picam2.camera_properties.get("Model", "")
        # The camera looks up through the plate, so its image can be a mirror of the top view the
        # kinematics assume. config/camera_map.json {"hflip": bool, "vflip": bool} flips it at the sensor.
        self.cam_map = _load_camera_map()
        transform = Transform(hflip=int(self.cam_map.get("hflip", False)), vflip=int(self.cam_map.get("vflip", False)))
        # Every Camera Module 3 variant: libcamera names them imx708, imx708_wide, imx708_noir and
        # imx708_wide_noir. An exact match sent the Wide module down the generic branch below (4:3 output
        # that crops the 16:9 sensor, and a 2 MP frame whose resize alone cost ~21 ms per loop).
        if model.startswith("imx708"):
            # Camera Module 3: its 120 fps mode is a 1536x864 centre crop that cuts off the plate, so use the
            # full field of view mode (2304x1296, up to 56 fps) instead of forcing 120 fps.
            # Ask for a 16:9 output too: a 4:3 output from this 16:9 mode crops 12.5 % off each side.
            # The ISP scales to 768x432, so take_picture() only resizes a small frame down to 267x150.
            # queue=False: capture_request() waits for the next frame instead of returning one already
            # finished and queued (up to a frame period older); 3 buffers keep the ISP busy without a backlog.
            # FrameDurationLimits: the mode's full 56 fps (AE otherwise picked ~46).
            config = self.picam2.create_preview_configuration(main={"size": (768, 432), "format": format},
                                                              sensor={"output_size": (2304, 1296)},
                                                              transform=transform, queue=False, buffer_count=3,
                                                              controls={"FrameDurationLimits": (17857, 17857)})
        else:
            config = self.picam2.create_preview_configuration(main={"size": resolution, "format": format}, controls={"FrameDurationLimits": (8333, 8333)},
                                                              transform=transform)
        self.picam2.configure(config)

        # "shape": round outline only (edges + RANSAC circle fit); "hough": plain HoughCircles;
        # "dark": the original black-ball mask
        # "color": the orange ball by its colour (bounce mode only, by the user's decision of 2026-12-08;
        # balance and circle find the ball by shape alone)
        if detector not in ("shape", "hough", "dark", "color"):
            raise ValueError(f"unknown detector {detector!r}")
        self.detector = detector
        self.debug = False
        self.debug_mask = False
        # Hough parameters, in the 200 px wide frame take_picture() returns
        self.hough_min_r = 6
        self.hough_max_r = 45
        self.hough_param1 = 60   # Canny high threshold
        self.hough_param2 = 18   # accumulator votes needed: lower finds fainter circles, and more false ones
        # Ball gating (see _pick_ball), in 200 px frame units
        # take_picture() frames are 150 px tall (200x150 on a 4:3 camera, 267x150 on Camera Module 3),
        # so pixel scale, PID gains and the y setpoint stay those of the original 200x150 frame.
        self.frame_h = 150
        aspect = config["main"]["size"][0] / config["main"]["size"][1]
        self.frame_w = int(round(self.frame_h * aspect))
        geo = _load_camera_geometry()
        # Scale of the frame on the plate. Every size and speed below is set in mm and converted with it,
        # so a new camera or lens only needs config/camera.json measured again.
        self.mm_per_px = float(geo.get("mm_per_px", 0.394))
        px = lambda mm: mm / self.mm_per_px
        # Setpoint = plate centre, which need not be the frame centre
        c = geo.get("plate_center_px", (self.frame_w // 2, self.frame_h // 2))
        self.center = (int(round(c[0])), int(round(c[1])))
        self.roi_center = self.center
        # Plate = inside the ring's inner edge. The wide camera also sees the ring, its clamps and the
        # light behind them, whose arcs pass as circles; a detection must lie wholly inside the plate.
        self.plate_radius_mm = float(geo.get("plate_radius_mm", 1e6))
        self.roi_radius = px(self.plate_radius_mm)
        # Image angle (atan2 in image x right, y down) of the kinematics' +x axis = servo s2 (channel 15)
        self.rotation_deg = float(geo.get("rotation_deg", 180.0))
        # The ring's inner edge, tracked every frame (see plate.py): where the plate really is in the image
        self.plate = PlateTracker(self.center, self.roi_radius) if "plate_radius_mm" in geo else None
        self.max_jump_px = px(13.8)      # per frame at ~50 Hz
        self.track_timeout_s = 0.3
        self._last_valid_t = 0.0
        self._radii = deque(maxlen=60)
        # "shape" detector parameters (150 px tall frame)
        self.ball_min_r = int(round(px(4.7)))    # ball radius limits, 4.7-29.6 mm
        self.ball_max_r = int(round(px(29.6)))
        self.canny_lo, self.canny_hi = 30, 80
        self.alt_circularity = 0.7       # HOUGH_GRADIENT_ALT param2: 1.0 = perfect circle
        self.hough_methods = ("alt", "grad")  # "alt" = HOUGH_GRADIENT_ALT, "grad" = HOUGH_GRADIENT
        self.max_candidates = 3
        self.ransac_iters = 24
        self.min_support = 0.6           # share of the visible circumference that must be edge
        self.interior_std_max = None     # see _smooth_inside; None = off
        self.interior_edge_max = 0.15
        # Tracking: the ball rolls with inertia, so predict it with a constant-velocity Kalman filter
        self.search_margin_px = px(7.9)  # search window = 1.5 r + margin around the prediction
        self.gate_px = px(7.1)           # accept detections this close to the prediction
        self.kf_accel_std = px(1182.0)   # 1.2 m/s^2 (rolling ball at ~10 deg tilt), in px/s^2
        self.kf_meas_std = 1.5           # px
        self._kf_s = None
        self._kf_P = None
        self._kf_t = 0.0
        self._kf_last_meas = 0.0
        self._dbg_window = None
        # for telemetry (sense.py): this frame's raw circle (x, y, r) px or None, and the reported centre
        # before it is rounded to whole pixels
        self.last_det = None
        self.last_xy = None
        # "color" detector: HSV ranges of the ball, measured 2026-12-08 on recorded drops. 55,000 ball
        # pixels (inside the shape detector's circles): H 11-18 (2-98 %), S 210-255 (10-90 %), V 60-153.
        # 133,000 hand and background pixels: H mostly 5-13 with S < 160; only ~0.3 % of them fall in
        # H 13-19 with S >= 160. So "core" finds the ball and nothing else, but loses the ball's rim
        # (pixels mixed with the background); "rim" takes those back, next to the core only.
        hsv = geo.get("ball_hsv", {"core": [[11, 160, 50], [20, 255, 255]], "rim": [[8, 90, 40], [22, 255, 255]]})
        self.ball_hsv_core = [np.array(v, np.uint8) for v in hsv["core"]]
        self.ball_hsv_rim = [np.array(v, np.uint8) for v in hsv["rim"]]
        self.last_fill = None            # blob area / fitted disc area: ~1 = whole ball, less = partly hidden
        self.color_confirm = 2           # consecutive frames with the ball before it is reported
        # A rolling ball has inertia: when a reported track misses a frame, its predicted position is
        # reported (valid) for up to coast_s instead of "no ball". Same for every detector and task; not in
        # flight, where a constant-velocity prediction is wrong at every bounce. coasted = this frame is one.
        self.coast_s = 0.25
        self.coasted = False
        self._color_n = 0
        self.acquire_support = 0.7       # stricter arc support to start a new track
        self.confirm_frames = 3          # consecutive detections before the track is reported
        # accepted radius vs the recent median; bounce mode widens it (a ball 15 cm up looks ~half the size)
        self.radius_gate = (0.6, 1.6)
        self.radius_ref = "median"
        self._trk_r = None               # radius of the track's last accepted measurement
        self.r_tol_px, self.r_tol_rel, self.r_pred_slope = 2.5, 0.25, False
        self._trk_rh = deque(maxlen=4)   # (t, r) of the track's last measurements, for _radius_pred
        self.acquire_r = None            # [(min, max), ...] px radii allowed to start a track; None = any
        self._roll = None                # the rolling-ball gates, kept while the flight profile is on
        self._last_meas_xy = None        # the track's last accepted measurement (px)
        self.track_min_support = 0.0     # extra arc support a detection needs to continue a track
        self._confirm = 0
        # A track stays reported only while the ball keeps being seen: of the last hit_window frames at
        # least min_hits must have a detection. A real ball is found in nearly every frame; a fragment of
        # something else (paper corner, glare) flickers in and out and would otherwise, once confirmed,
        # pass every later flicker within track_timeout_s.
        self.hit_window, self.min_hits = 10, 6
        self._hits = deque(maxlen=self.hit_window)
        self._established = False
        # What tells the ball from everything else that is round. The camera looks up through the clear
        # plate, so the frame holds the ceiling too, and a round thing up there (a vent, a lamp, a printed
        # circle) has as clean an outline as the ball (2026-12-08, room 547: a ceiling vent was reported as
        # the ball in every frame, arc support 0.99). Two facts about the ball the ceiling does not share:
        #   - it was not there when the plate was empty: set_background() keeps that view (the camera is
        #     fixed to the base, so the ceiling does not move in the frame), and a circle must cover
        #     pixels that differ from it;
        #   - its size is known: a ball resting on the plate has a fixed image radius relative to the
        #     plate's ring (config/camera.json ball_radius_per_ring_radius), whatever the plate's height.
        self.ball_ring_ratio = geo.get("ball_radius_per_ring_radius")
        # accepted radius / expected radius, ball on the plate. The real ball measured 0.90-1.03 of it in two
        # rooms and at two plate heights; arcs of a hand over the plate came out at 0.76-0.84 and, at
        # (0.8, 1.25), started tracks that kept the search window away from the ball.
        self.ball_r_window = (0.88, 1.14)
        self.on_plate_only = True         # bounce mode: False (the ball is held, dropped and flies)
        self.background = None            # empty-plate view: blurred grey, float32
        self.bg_unknown = None            # where that view was not empty when taken (a ball was there)
        self.bg_thr = 0.0                 # grey levels a pixel must differ by to count as changed
        self.bg_min_changed = 0.5         # share of a circle's inside that must have changed
        self.bg_changed_share = 0.0       # share of the plate that differs from the empty view now
        self._fg = None                   # this frame's changed pixels
        self._bg_stale_n = 0
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._rng = np.random.default_rng(0)
        self._dbg_edges = None
        self._dbg_candidates = []

        self.lower_black = np.array([0, 0, 0])
        self.upper_black = np.array([179, 255, 50])
        self.gray_threshold = 60

        self.queue = deque(maxlen=16)
        self.queue.append(self.center)
        
        self._last_debug_time = 0.0
        self.fps = 0.0
        self._fps_n, self._fps_t0 = 0, time.perf_counter()
        self.last_sensor_t = None
        self.last_exposure_us = None

        self.picam2.start()
        if "AfMode" in self.picam2.camera_controls:
            # Camera Module 3 has autofocus (V2 is fixed focus). Focus once on the plate and keep that lens
            # position, so focus does not hunt while the ball moves.
            if not self.picam2.autofocus_cycle():
                print("[CAM] autofocus did not converge; image may be soft", flush=True)

    def take_picture(self):
        # blocks until the next new frame. The request's SensorTimestamp (ns, the kernel's monotonic clock,
        # the same clock as time.perf_counter on Linux) says when the frame was exposed, so the frame's
        # age can be measured at every later stage (last_sensor_t, perf_counter seconds).
        req = self.picam2.capture_request()
        try:
            image = req.make_array("main")
            md = req.get_metadata()
            ts = md.get("SensorTimestamp")
            self.last_exposure_us = md.get("ExposureTime")
        finally:
            req.release()
        now = time.perf_counter()
        self.last_sensor_t = ts / 1e9 if ts else now
        self._fps_n += 1
        if now - self._fps_t0 >= 2.0:                 # frames actually delivered per second
            self.fps = self._fps_n / (now - self._fps_t0)
            self._fps_n, self._fps_t0 = 0, now
        return cv2.resize(image, (self.frame_w, self.frame_h), interpolation=cv2.INTER_AREA)

    def display(self, image, window_name="Camera Output"):
        cv2.imshow(window_name, image)
        cv2.waitKey(1) 

    def display_draw(self, image, center, window_name="Tracked Output"):
        x, y = center
        cv2.line(image, (x - 10, y), (x + 10, y), (0, 0, 255), 2)
        cv2.line(image, (x, y - 10), (x, y + 10), (0, 0, 255), 2)

    def terminate(self):
        self.picam2.stop()
        self.picam2.close()
        cv2.destroyAllWindows()

    def lock_exposure(self):
        """Freeze exposure time, gain and white balance at what auto exposure has settled on.
        The empty-plate view is only comparable with later frames taken the same way: with auto
        exposure left on, a head over the plate changed the gain and 90 % of the plate read as
        "changed" (2026-12-08), which switches the comparison off. Returns what was locked."""
        # Auto exposure and white balance must have settled first: locked 3 s after the camera started,
        # the picture once came out half as bright and blue (2026-12-08). Settled = total exposure and
        # colour gains within 3 % over 15 frames in a row; 4 s at most.
        def state(md):
            return (md["ExposureTime"] * md["AnalogueGain"] * md.get("DigitalGain", 1.0),) + tuple(md.get("ColourGains", ()))
        first, n, end, settled = None, 0, time.perf_counter() + 4.0, False
        while time.perf_counter() < end:
            md = self.picam2.capture_metadata()
            cur = state(md)
            if first is not None and all(abs(a - b) <= 0.03 * b for a, b in zip(cur, first)):
                n += 1
                if n >= 15:
                    settled = True
                    break
            else:
                first, n = cur, 0
        # the digital gain auto exposure was applying goes into the analogue gain: fixed exposure has none
        ctl = {"AeEnable": False, "ExposureTime": int(md["ExposureTime"]),
               "AnalogueGain": float(md["AnalogueGain"] * md.get("DigitalGain", 1.0))}
        if "ColourGains" in md:
            ctl.update(AwbEnable=False, ColourGains=tuple(float(v) for v in md["ColourGains"]))
        self.picam2.set_controls(ctl)
        return dict(ctl, settled=settled, digital_gain=float(md.get("DigitalGain", 1.0)), lux=md.get("Lux"))

    def set_background(self, frames, unknown=()):
        """Keep the view of the empty plate (frames: BGR frames taken with nothing on it).
        unknown: circles (x, y, r) where something already lay on the plate; there the view is not known
        and nothing is ruled out. The changed-pixel threshold comes from the frames' own noise."""
        g = np.stack([cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 1.2) for f in frames]).astype(np.float32)
        self.background = g.mean(axis=0)
        noise = float(np.median(g.std(axis=0))) if len(frames) > 1 else 1.0
        self.bg_thr = max(8.0, 6.0 * noise)
        self.bg_unknown = np.zeros(self.background.shape, bool)
        for cx, cy, r in unknown:
            cv2.circle(self.bg_unknown.view(np.uint8), (int(round(cx)), int(round(cy))), int(math.ceil(1.3 * r)), 1, -1)
        self._bg_stale_n = 0
        return noise

    def _plate_mask(self, shape):
        m = getattr(self, "_plate_mask_cache", None)
        key = (shape, self.roi_center, round(self.roi_radius, 1))
        if m is None or m[0] != key:
            yy, xx = np.mgrid[:shape[0], :shape[1]]
            inside = (xx - self.roi_center[0]) ** 2 + (yy - self.roi_center[1]) ** 2 < (0.9 * self.roi_radius) ** 2
            m = self._plate_mask_cache = (key, inside)
        return m[1]

    def _update_foreground(self, image):
        """Pixels of this frame that differ from the empty-plate view (self._fg), after matching the
        frame's brightness to it on the plate (auto exposure moves the whole frame)."""
        if self.background is None:
            self._fg = None
            return
        g = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.2).astype(np.float32)
        plate = self._plate_mask(g.shape)
        gain = float(np.median(self.background[plate])) / max(float(np.median(g[plate])), 1.0)
        self._fg = (np.abs(g * gain - self.background) > self.bg_thr) | self.bg_unknown
        self._fg_sum = cv2.integral(self._fg.view(np.uint8))      # box sums in O(1) for _new_here
        self.bg_changed_share = float(self._fg[plate].mean())
        # A ball covers ~6 % of the plate. When most of it differs for seconds, the view itself changed
        # (the robot was moved, the room's light changed): the empty-plate view no longer rules anything out.
        self._bg_stale_n = self._bg_stale_n + 1 if self.bg_changed_share > 0.5 else 0
        if self._bg_stale_n == 150:
            print(f"[VISION] WARN {100 * self.bg_changed_share:.0f} % of the plate differs from the empty-plate view "
                  "taken at start (robot moved? light changed?): restart with the plate empty", flush=True)

    def _new_here(self, cx, cy, r):
        """True when a circle covers something that was not in the empty-plate view (or no view is kept).
        Measured on the square inscribed in the inner 80 % of the disc, from the integral image: every
        Hough candidate is asked, so it must cost nothing (a per-candidate mask took the frame from
        35 to 105 ms on the Pi)."""
        if self._fg is None:
            return True
        h, w = self._fg.shape
        a = 0.8 * r / math.sqrt(2.0)
        x0, y0 = max(0, int(round(cx - a))), max(0, int(round(cy - a)))
        x1, y1 = min(w, int(round(cx + a)) + 1), min(h, int(round(cy + a)) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return False
        ii = self._fg_sum
        changed = int(ii[y1, x1]) - int(ii[y0, x1]) - int(ii[y1, x0]) + int(ii[y0, x0])
        return changed >= self.bg_min_changed * (x1 - x0) * (y1 - y0)

    def ball_r_expected(self):
        """Image radius (px) of the ball resting on the plate, from the ring's radius now; None if not configured."""
        if not self.ball_ring_ratio:
            return None
        ring = self.plate.r if self.plate is not None and self.plate.valid else self.roi_radius
        return float(self.ball_ring_ratio) * ring

    def set_flight(self, on):
        """Gates for a ball in the air (bounce mode) instead of one rolling on the plate.

        Recorded drops (2026-12-07) showed the circle finder returns the ball in every frame, impacts and
        motion blur included, with arc support 0.92-1.0; the ball was lost by the gates, which are sized
        for rolling: between two frames a falling ball's image radius grows up to ~40 % (allowed: 25 %),
        a bounce changes its direction and moves it 15 px (gate: 10 px), and after one miss the
        constant-velocity prediction coasts away. In flight: a wide gate around the last measurement,
        no radius continuity, and a detection must instead be a clean circle (support >= 0.8), which a
        hand's arcs mostly are not (0.65-0.85)."""
        if on == (self._roll is not None):
            return
        if on:
            self._roll = (self.gate_px, self.search_margin_px, self.kf_accel_std, self.track_min_support,
                          self.confirm_frames, self.min_hits)
            self.gate_px, self.search_margin_px = 3.0 * self.gate_px, 3.0 * self.search_margin_px
            self.kf_accel_std *= 6.0
            # 2 clean circles in a row are a ball; "6 of the last 10 frames" would take 0.2 s to get back
            self.track_min_support, self.confirm_frames, self.min_hits = 0.8, 2, 2
        else:
            (self.gate_px, self.search_margin_px, self.kf_accel_std, self.track_min_support,
             self.confirm_frames, self.min_hits) = self._roll
            self._roll = None

    def _coast(self, pred, now, tracked):
        """The track's predicted (x, y, r) for a frame without a detection, or None when there is nothing
        to coast on: no reported track, a ball in flight, or the last sighting older than coast_s."""
        if (pred is None or not tracked or self._roll is not None or self.last_radius is None
                or now - self._kf_last_meas > self.coast_s):
            return None
        h, w = self._frame_hw
        self.coasted = True
        return (min(max(pred[0], 0.0), w - 1.0), min(max(pred[1], 0.0), h - 1.0), self.last_radius)

    def coordinate(self, image, t=None):
        """t = when the frame was exposed (last_sensor_t, perf_counter seconds). The tracker's filter runs
        on that time, so its velocity does not depend on how long each frame waited to be processed."""
        self.frame_t = time.perf_counter() if t is None else t
        self.coasted = False
        self._frame_hw = image.shape[:2]
        if self.plate is not None:
            self.plate.update(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if self.detector == "shape":
            return self.coordinate_shape(image)
        if self.detector == "hough":
            return self.coordinate_hough(image)
        if self.detector == "color":
            return self.coordinate_color(image)
        return self.coordinate_dark(image)

    # ------------------------------------------------------------------
    # "shape": find the ball by its round outline only (no colour), and track it as a body with inertia.
    #   1. predict where the ball is now from a constant-velocity Kalman filter (the ball rolls, it
    #      cannot teleport), and search only a window around that prediction; search the whole frame
    #      only when the ball has been lost for longer than track_timeout_s
    #   2. grey + CLAHE (local contrast: a pale ball on a pale ceiling still has an edge) + blur, Canny
    #   3. circle candidates from HoughCircles (hough_methods)
    #   4. each candidate: RANSAC circle fit on the Canny points near it, scored by arc support = share
    #      of the visible circumference that lies on an edge (a ball cut by the frame edge still counts;
    #      straight wall corners and specks don't)
    #   5. while tracking, accept only candidates within gate_px of the prediction and of the ball's
    #      usual size; the Kalman update then gives a smoothed position and a velocity estimate
    # ------------------------------------------------------------------
    def coordinate_shape(self, image):
        now = self.frame_t
        h, w = image.shape[:2]
        pred = self._kf_predict(now)
        flight = self._roll is not None
        # Where to look and what to compare with. Rolling: the filter's prediction. In flight: the last
        # place the ball was actually seen, because a constant-velocity prediction is wrong at every
        # bounce (the ball reverses) and, after one missed frame, coasts away from a ball that is still
        # there (recorded: perfect circles 20-90 px from a prediction that had left the frame).
        ref = pred
        if flight and pred is not None and self._last_meas_xy is not None:
            ref = self._last_meas_xy
        x0, y0, x1, y1 = 0, 0, w, h
        if pred is not None:
            half = int(1.5 * self._r_est() + self.search_margin_px)
            px, py = int(ref[0]), int(ref[1])
            x0, y0 = max(0, px - half), max(0, py - half)
            x1, y1 = min(w, px + half), min(h, py + half)
            if x1 - x0 < 2 * self.ball_min_r or y1 - y0 < 2 * self.ball_min_r:
                x0, y0, x1, y1 = 0, 0, w, h
        self._dbg_window = (x0, y0, x1, y1)
        self._update_foreground(image)
        scored = self._detect_circles(image[y0:y1, x0:x1], (w, h), (x0, y0))
        r_plate = self.ball_r_expected() if self.on_plate_only and not flight else None
        self._dbg_candidates = scored

        best = None
        r_pred = self._radius_pred(now) if self.radius_ref == "last" and pred is not None else None
        r_med = None if r_pred is not None else self._radius_ref()
        if flight:
            # no radius continuity in flight: the radius changes by up to 40 % per frame and, after a
            # missed frame or two, bears no relation to the last one. Arc support does the rejecting.
            r_pred = r_med = None
        best_cost = None
        for support, cx, cy, r in scored:                      # best support first
            if r_plate is not None and not (self.ball_r_window[0] * r_plate <= r <= self.ball_r_window[1] * r_plate):
                continue                                       # not the size of the ball on the plate
            if r_pred is not None:
                # bounce mode: the radius changes fast but smoothly (height), so compare with the radius
                # this track's own recent radii predict for now, not with whatever was reported last
                r_tol = max(self.r_tol_px, self.r_tol_rel * r_pred)
                if abs(r - r_pred) > r_tol:
                    continue
            elif r_med is not None and not (self.radius_gate[0] * r_med <= r <= self.radius_gate[1] * r_med):
                continue
            if math.hypot(cx - self.roi_center[0], cy - self.roi_center[1]) + r > self.roi_radius + 2:
                continue                                       # not wholly on the plate
            if pred is not None:
                dpos = math.hypot(cx - ref[0], cy - ref[1])
                if dpos > self.gate_px or support < self.track_min_support:
                    continue
                # several circles can pass (the ball and an arc of the hand next to it): take the one that
                # best continues the track, not simply the one with the most edge support
                cost = dpos / self.gate_px + (abs(r - r_pred) / r_tol if r_pred is not None else 0.0) - support
                if best_cost is None or cost < best_cost:
                    best, best_cost = (cx, cy, r), cost
                continue
            else:
                # starting a new track needs a whole ball in view, not a fragment at the edge
                if not (r <= cx < w - r and r <= cy < h - r) or support < self.acquire_support:
                    continue
                # optional size window for a new track (bounce mode: the ball held in the fingers)
                if self.acquire_r is not None and not any(lo <= r <= hi for lo, hi in self.acquire_r):
                    continue
            best = (cx, cy, r)
            break

        if pred is None:                                       # no track: start afresh
            self._last_meas_xy = None
            self._hits.clear()
            self._established = False
            self._trk_rh.clear()
        self._hits.append(best is not None)
        self.last_det = best
        if best is None:
            if len(self._hits) == self.hit_window and sum(self._hits) < self.min_hits:
                self._established = False
            held = self._coast(pred, now, self._established)
            if held is None:
                self._confirm = 0
            return self._report(held, "shape")
        self._kf_update(best[0], best[1], now)
        self._last_meas_xy = (float(best[0]), float(best[1]))
        self._trk_r = float(best[2])
        self._trk_rh.append((now, float(best[2])))
        # a real ball is seen again and again where the filter expects it; a flicker is not.
        # Report the track only after confirm_frames consecutive detections, and only while it keeps
        # being seen (min_hits of the last hit_window frames).
        self._confirm += 1
        if self._confirm >= self.confirm_frames:
            self._established = True
        if len(self._hits) == self.hit_window and sum(self._hits) < self.min_hits:
            self._established = False
        if not self._established:
            return self._report(None, "shape")
        fx = min(max(float(self._kf_s[0]), 0.0), w - 1.0)
        fy = min(max(float(self._kf_s[1]), 0.0), h - 1.0)
        return self._report((fx, fy, best[2]), "shape")

    # ------------------------------------------------------------------
    # "color": the biggest ball-coloured blob, and a circle fitted to its outline.
    # No search window, no gates and no dependence on what the ball is doing (rolling, held, flying):
    # the 2026-12-08 replay of recorded drops showed the shape detector's circle finder had the free
    # ball in every frame, and that every loss came from gates switched by the bounce state machine.
    # The circle is fitted to the outline points on the blob's convex hull only, so fingers covering
    # part of the ball (bites out of the blob) and the frame edge cutting it do not shrink the radius.
    # ------------------------------------------------------------------
    def coordinate_color(self, image):
        now = self.frame_t
        h, w = image.shape[:2]
        self._dbg_window = None
        det = self._color_circle(image)
        self.last_det = det
        if det is None:
            pred = self._kf_predict(now)          # also lets the track time out
            held = self._coast(pred, now, self._color_n >= self.color_confirm)
            if held is None:
                self._color_n = 0
            return self._report(held, "color")
        cx, cy, r = det
        pred = self._kf_predict(now)
        if pred is not None and math.hypot(cx - pred[0], cy - pred[1]) > 3.0 * self.gate_px:
            self._kf_s = None                     # a bounce or a throw, not rolling: start the filter again
        self._kf_update(cx, cy, now)
        self._last_meas_xy = (cx, cy)
        self._color_n += 1
        if self._color_n < self.color_confirm:
            return self._report(None, "color")
        fx = min(max(float(self._kf_s[0]), 0.0), w - 1.0)
        fy = min(max(float(self._kf_s[1]), 0.0), h - 1.0)
        return self._report((fx, fy, r), "color")

    def _color_circle(self, image):
        """(x, y, r) of the ball in the frame, or None."""
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        core = cv2.inRange(hsv, *self.ball_hsv_core)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(core, connectivity=8)
        if n < 2:
            return None
        # Only what shows inside the ring can be the ball: a ball over the plate is further from the lens
        # than the ring, so it is always seen within it (the shape detector has the same rule). 2026-12-09,
        # another room: a brown door beyond the ring, ~100 px of the ball's colour at (260, 26), was the
        # biggest blob whenever the hand covered the real ball; it read as a ball held 25 cm up and
        # started attempts by itself.
        if self.plate is not None and self.plate.valid:
            pcx, pcy, pr = self.plate.cx, self.plate.cy, self.plate.r
        else:
            (pcx, pcy), pr = self.roi_center, self.roi_radius
        on_plate = (cents[1:, 0] - pcx) ** 2 + (cents[1:, 1] - pcy) ** 2 < pr * pr
        areas = np.where(on_plate, stats[1:, cv2.CC_STAT_AREA], 0)
        k = 1 + int(np.argmax(areas))
        if areas[k - 1] < 0.4 * math.pi * self.ball_min_r ** 2:
            return None
        # the ball = its core blob plus the rim-coloured pixels within 2 px of it, worked out in the
        # blob's bounding box only
        m = 3
        x0, y0 = max(0, int(stats[k, cv2.CC_STAT_LEFT]) - m), max(0, int(stats[k, cv2.CC_STAT_TOP]) - m)
        x1 = min(w, int(stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH]) + m)
        y1 = min(h, int(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT]) + m)
        blob = (labels[y0:y1, x0:x1] == k).astype(np.uint8)
        grown = cv2.dilate(blob, np.ones((5, 5), np.uint8))
        blob = blob | (grown & (cv2.inRange(hsv[y0:y1, x0:x1], *self.ball_hsv_rim) > 0))
        area = float(blob.sum())
        cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)
        hull = cv2.convexHull(c)[:, 0, :].astype(np.float64)
        px, py = hull[:, 0] + x0, hull[:, 1] + y0
        keep = (px > 0) & (px < w - 1) & (py > 0) & (py < h - 1)     # the frame edge is not the ball's edge
        px, py = px[keep], py[keep]
        if len(px) < 6:
            return None
        cx, cy, r = _circle_lsq(px, py)
        res = np.abs(np.hypot(px - cx, py - cy) - r)
        good = res < max(1.0, 2.0 * float(np.median(res)))
        if 6 <= good.sum() < len(px):
            cx, cy, r = _circle_lsq(px[good], py[good])
        cx, cy, r = float(cx), float(cy), float(r) + 0.5              # outline pixels' centres -> their outer edge
        if not (self.ball_min_r <= r <= 1.5 * self.ball_max_r):
            return None
        self.last_fill = area / (math.pi * r * r)
        return cx, cy, r

    def _detect_circles(self, img, frame_wh, offset):
        """Circles in img (a window of the frame), as (support, x, y, r) in frame coordinates, best first."""
        ox, oy = offset
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)             # picamera2 "RGB888" is BGR in memory
        raw = gray
        gray = self._clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
        edges = cv2.Canny(blur, self.canny_lo, self.canny_hi)
        if ox == 0 and oy == 0 and img.shape[1] == frame_wh[0] and img.shape[0] == frame_wh[1]:
            self._dbg_edges = edges
        else:
            full = np.zeros((frame_wh[1], frame_wh[0]), np.uint8)
            full[oy:oy + edges.shape[0], ox:ox + edges.shape[1]] = edges
            self._dbg_edges = full
        near = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(edges)
        max_r = min(self.ball_max_r, max(img.shape[:2]))

        cands = []
        for m in self.hough_methods:
            if m == "alt":
                c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=10, param1=3 * self.canny_hi,
                                     param2=self.alt_circularity, minRadius=self.ball_min_r, maxRadius=max_r)
            else:
                c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=10, param1=self.canny_hi,
                                     param2=self.hough_param2, minRadius=self.ball_min_r, maxRadius=max_r)
            if c is not None:
                # the first max_candidates that are not part of the empty-plate view: a ceiling full of
                # round things must not use up the places the ball needs
                new = [v for v in (tuple(map(float, v)) for v in c[0]) if self._new_here(v[0] + ox, v[1] + oy, v[2])]
                cands.extend(new[: self.max_candidates])

        scored = []
        for cx, cy, r in cands:
            fit = self._ransac_circle(xs, ys, cx, cy, r)
            if fit is None:
                continue
            fx, fy, fr = fit
            if not (self.ball_min_r <= fr <= self.ball_max_r):
                continue
            if not self._new_here(fx + ox, fy + oy, fr):
                continue                                       # it was there when the plate was empty
            # support is measured on the window, visibility on the whole frame
            support, _ = self._arc_support(near, fx, fy, fr, edges.shape[1], edges.shape[0])
            t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            vx, vy = fx + ox + fr * np.cos(t), fy + oy + fr * np.sin(t)
            visible = float(((vx >= 0) & (vx < frame_wh[0]) & (vy >= 0) & (vy < frame_wh[1])).mean())
            if visible >= 0.3 and support >= self.min_support and self._smooth_inside(raw, edges, fx, fy, fr):
                scored.append((support, fx + ox, fy + oy, fr))
        scored.sort(reverse=True)
        return scored

    def _smooth_inside(self, gray, edges, cx, cy, r):
        """The ball's inside is one smooth surface; a circle fitted to a hand, a fist or the fingers holding
        the ball has fingers, knuckles and their shadows inside it. Measured on 2026-12-07 recordings
        (inner 75 % of the disc, grey without CLAHE): see interior_std_max / interior_edge_max."""
        if self.interior_std_max is None:
            return True
        ri = 0.75 * r
        x0, y0 = max(0, int(cx - ri)), max(0, int(cy - ri))
        x1, y1 = min(gray.shape[1], int(cx + ri) + 1), min(gray.shape[0], int(cy + ri) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return True
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 < ri * ri
        if inside.sum() < 9:
            return True
        g = gray[y0:y1, x0:x1][inside]
        e = edges[y0:y1, x0:x1][inside]
        return float(g.std()) <= self.interior_std_max and float((e > 0).mean()) <= self.interior_edge_max

    def _ransac_circle(self, xs, ys, cx, cy, r, tol=1.5):
        """RANSAC circle on the edge points near a candidate (all hypotheses at once, vectorised)."""
        d = np.hypot(xs - cx, ys - cy)
        sel = np.abs(d - r) < 0.3 * r + 2
        px, py = xs[sel].astype(np.float64), ys[sel].astype(np.float64)
        n = len(px)
        if n < 12:
            return None
        idx = self._rng.integers(0, n, size=(self.ransac_iters, 3))
        x1, y1, x2, y2, x3, y3 = px[idx[:, 0]], py[idx[:, 0]], px[idx[:, 1]], py[idx[:, 1]], px[idx[:, 2]], py[idx[:, 2]]
        dd = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        ok = np.abs(dd) > 1e-6
        if not ok.any():
            return None
        x1, y1, x2, y2, x3, y3, dd = x1[ok], y1[ok], x2[ok], y2[ok], x3[ok], y3[ok], dd[ok]
        s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
        ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / dd
        uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / dd
        ur = np.hypot(x1 - ux, y1 - uy)
        res = np.abs(np.hypot(px[None, :] - ux[:, None], py[None, :] - uy[:, None]) - ur[:, None]) < tol
        counts = res.sum(axis=1)
        k = int(np.argmax(counts))
        if counts[k] < 12:
            return None
        inl = res[k]
        return _circle_lsq(px[inl], py[inl])

    # --- constant-velocity Kalman filter on the ball centre (state x, y, vx, vy; px and px/s) ---
    def _kf_predict(self, now):
        if self._kf_s is None or now - self._kf_last_meas > self.track_timeout_s:
            self._kf_s = None
            return None
        dt = max(1e-3, now - self._kf_t)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.kf_accel_std ** 2
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        self._kf_s = F @ self._kf_s
        self._kf_P = F @ self._kf_P @ F.T + G @ G.T * q
        self._kf_t = now
        return float(self._kf_s[0]), float(self._kf_s[1])

    def _kf_update(self, zx, zy, now):
        if self._kf_s is None:
            self._kf_s = np.array([zx, zy, 0.0, 0.0])
            self._kf_P = np.diag([4.0, 4.0, 1e4, 1e4])
        else:
            H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
            R = np.eye(2) * self.kf_meas_std ** 2
            y = np.array([zx, zy]) - H @ self._kf_s
            S = H @ self._kf_P @ H.T + R
            K = self._kf_P @ H.T @ np.linalg.inv(S)
            self._kf_s = self._kf_s + K @ y
            self._kf_P = (np.eye(4) - K @ H) @ self._kf_P
        self._kf_t = now
        self._kf_last_meas = now

    @property
    def ball_velocity(self):
        """Estimated ball velocity in px/s (vx, vy), or (0, 0) when not tracking."""
        if self._kf_s is None:
            return 0.0, 0.0
        return float(self._kf_s[2]), float(self._kf_s[3])

    def _radius_ref(self):
        """Radius a new detection is compared with (radius_gate): the median of the recent radii, or in
        bounce mode (radius_ref = "last") the last accepted radius, since a falling ball grows quickly but
        steadily from frame to frame."""
        if self.radius_ref == "last":
            # the track's own last measurement: _radii only grows once a track is reported, so a track
            # that is still being confirmed would be compared with a radius from an older, other object
            return self._trk_r if self._kf_s is not None else None
        return float(np.median(self._radii)) if len(self._radii) >= 10 else None

    def _radius_pred(self, now):
        """The track's radius extrapolated to now from its last few measurements (a falling or rising
        ball's image radius changes smoothly); the last radius if there is only one."""
        h = self._trk_rh
        if not h:
            return None
        if not self.r_pred_slope or len(h) < 3 or now - h[-1][0] > 0.1:
            return h[-1][1]
        t = np.array([p[0] for p in h]); r = np.array([p[1] for p in h])
        a, b = np.polyfit(t - t[-1], r, 1)
        return float(min(max(b + a * (now - t[-1]), 0.8 * r[-1]), 1.25 * r[-1]))

    def _r_est(self):
        if self.radius_ref == "last" and self._trk_r is not None and self._kf_s is not None:
            return self._trk_r
        return float(np.median(self._radii)) if self._radii else 0.5 * self.ball_max_r

    @staticmethod
    def _arc_support(near, cx, cy, r, w, h, n=72):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        x = np.round(cx + r * np.cos(t)).astype(int)
        y = np.round(cy + r * np.sin(t)).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        visible = inside.mean()
        if inside.sum() == 0:
            return 0.0, 0.0
        hits = near[y[inside], x[inside]] > 0
        return float(hits.mean()), float(visible)

    def _report(self, best, name):
        if best is not None:
            cx, cy, r = best
            self.last_radius = float(r)
            self.last_xy = (float(cx), float(cy))
            self._radii.append(float(r))
            self._last_valid_t = time.time()
            center = (int(round(cx)), int(round(cy)))
            self.queue.append(center)
            return center[0], center[1], True
        now = time.time()
        if self.debug and now - self._last_debug_time > 0.5:
            print(f"{now:.3f}  NO DETECTION  ({name})")
            self._last_debug_time = now
        last_center = self.queue[-1]
        self.queue.append(last_center)
        return last_center[0], last_center[1], False

    def coordinate_hough(self, image):
        gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 3)   # picamera2 "RGB888" is BGR in memory
        if getattr(self, "debug_mask", False):
            self._dbg_mask = cv2.Canny(gray, self.hough_param1 // 2, self.hough_param1)
            self._dbg_gray = gray
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=8,
                                   param1=self.hough_param1, param2=self.hough_param2,
                                   minRadius=self.hough_min_r, maxRadius=self.hough_max_r)
        cands = [] if circles is None else [tuple(c) for c in circles[0]]
        return self._report(self._pick_ball(cands, image.shape), "hough")

    def _pick_ball(self, circles, shape):
        """Choose the ball among candidates (best first), rejecting what the ball can't be.

        The camera looks up through the clear plate, so the frame also holds ceiling lights, LEDs and
        wall corners. Reject centres outside the frame or plate area, wrong sizes, and jumps away from
        where the ball was a moment ago.
        """
        h, w = shape[:2]
        sx, sy = self.roi_center
        now = time.time()
        tracking = now - self._last_valid_t < self.track_timeout_s
        lx, ly = self.queue[-1]
        r_med = self._radius_ref()
        best, best_d = None, None
        for cx, cy, r in circles:
            if not (0 <= cx < w and 0 <= cy < h):                      # centre must be in view
                continue
            if math.hypot(cx - sx, cy - sy) > self.roi_radius:         # off the plate
                continue
            if r_med is not None and not (self.radius_gate[0] * r_med <= r <= self.radius_gate[1] * r_med):
                continue
            d = math.hypot(cx - lx, cy - ly)
            if tracking:
                if d > self.max_jump_px:                               # the ball can't teleport
                    continue
                if best is None or d < best_d:
                    best, best_d = (cx, cy, r), d
            else:
                return cx, cy, r                                       # not tracking: best valid
        return best

    def coordinate_dark(self, image):
        frame_blurred = cv2.GaussianBlur(image, (3, 3), 0)

        frame_hsv = cv2.cvtColor(frame_blurred, cv2.COLOR_RGB2HSV)
        frame_gray = cv2.cvtColor(frame_blurred, cv2.COLOR_RGB2GRAY)

        mask_hsv = cv2.inRange(frame_hsv, self.lower_black, self.upper_black)
        mask_gray = cv2.threshold(frame_gray, self.gray_threshold, 255, cv2.THRESH_BINARY_INV)[1]
        mask_combined = cv2.bitwise_or(mask_hsv, mask_gray)

        mask_eroded = cv2.erode(mask_combined, None, iterations=1)
        mask_dilated = cv2.dilate(mask_eroded, None, iterations=1)
        
        if getattr(self, "debug_mask", False):
            # store for main thread to display
            self._dbg_mask = mask_dilated
            self._dbg_gray = frame_gray

        
        valid_detections = []
        contours, _ = cv2.findContours(mask_dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_dbg = None

        for contour in contours:
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            radius = int(radius)
            if radius < 5 or radius > 100:
                continue

            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            circularity = (4 * np.pi * area) / (perimeter ** 2)
            if circularity < 0.6:
                continue
            
            if best_dbg is None or area > best_dbg[0]:
                best_dbg = (area, radius, circularity)

            x, y, w, h = cv2.boundingRect(contour)
            valid_detections.append((area, (int(x + w / 2), int(y + h / 2))))

        if valid_detections:
            best_center = max(valid_detections, key=lambda item: item[0])[1]
            self.queue.append(best_center)
            return best_center[0], best_center[1], True
        else:
            now = time.time()
            last = getattr(self, "_last_debug_time", 0.0)
            if self.debug and now - last > 0.5:
                print(f"{now:.3f}  NO DETECTION  contours={len(contours)}")
                self._last_debug_time = now

        # Keep queue stable for drawing, but report invalid to control
        last_center = self.queue[-1]
        self.queue.append(last_center)
        return last_center[0], last_center[1], False



if __name__ == "__main__":
    cam = Camera()
    cam.debug = False           # prints
    cam.debug_mask = False      # show mask windows

    
    try:
        while True:
            img = cam.take_picture()
            x, y, valid = cam.coordinate(img)

            cam.display_draw(img, (x, y))

            if time.time() - getattr(cam, "_tprint", 0) > 0.5:
                print("center:", (x, y), "valid:", valid)
                cam._tprint = time.time()

            # Exit if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cam.terminate()

