"""Level the plate at every height, with the camera, and write config/level_map.json.

    BALLBOT_HW=1 PYTHONPATH=src python -m ballbot.tools.levelmap          (empty plate, ~1 min)

The servo offsets in calibration.json level the plate at 8.26 cm only: away from that height the plate
leans (seen 2026-12-07: waiting at 7.0 cm it was visibly tilted, its ring 7 px off the setpoint), because
the linkage is not exactly the one the kinematics describe. The ring's centre in the image moves by
ring_px_per_unit_tilt per unit sin(tilt), so the camera can see the lean: at each height the tool tilts
the plate until the ring's centre is back where a level plate's would be, and stores that tilt. main.py
adds the stored tilt (interpolated in height) to every command.

"Where a level plate's centre would be": the centre measured level at 8.26 cm, moved along the line to
the image centre by the ring's change of size (perspective; under 1 px over the whole range).
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ballbot.runtime import autocal
from ballbot.runtime.camera import Camera
from ballbot.runtime.controller import RobotController
from ballbot.runtime.robotKinematics import RobotKinematics

HEIGHTS = (7.0, 7.4, 7.8, 8.26, 8.6, 9.0, 9.3, 9.6)
OUT = Path(__file__).resolve().parents[3] / "config" / "level_map.json"


def measure(cam, n=20):
    rows = []
    for _ in range(n * 3):
        img = cam.take_picture()
        cam.plate.update(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if cam.plate.valid:
            rows.append((cam.plate.cx, cam.plate.cy, cam.plate.r))
        if len(rows) >= n:
            break
    return None if len(rows) < n // 2 else np.mean(rows, axis=0)


def settle(cam, s):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        cam.take_picture()


def main():
    cam = Camera()
    robot = RobotController(RobotKinematics())
    robot.arm()
    try:
        out = autocal.run(cam, robot, {"s": 0.18})
        gain = out.get("ring_px_per_unit_tilt")
        if not gain or "rest_center_px" not in out:
            raise SystemExit("[LEVEL] the startup calibration did not measure the ring: nothing written")
        c0, r0 = np.array(out["rest_center_px"]), out["ring_radius_px"]
        pp = np.array([cam.frame_w / 2.0, cam.frame_h / 2.0])
        rot = cam.rotation_deg

        def go(u, h):
            s = min(math.hypot(*u), 0.2)
            phi = (math.degrees(math.atan2(u[1], u[0])) - rot) % 360.0 if s > 1e-6 else 0.0
            robot.Goto_N_time_spherical(math.degrees(math.asin(s)), phi, h)

        rows = []
        for h in HEIGHTS:
            go((0.0, 0.0), h - 0.4)                       # always arrive from below
            settle(cam, 0.6)
            u = np.zeros(2)
            first = last = None
            for it in range(6):
                go(u, h)
                settle(cam, 0.5)
                m = measure(cam)
                if m is None:
                    break
                e = m[:2] - (pp + (c0 - pp) * m[2] / r0)  # px off a level plate's centre
                last = float(np.hypot(*e))
                first = last if first is None else first
                if last < 0.3:
                    break
                u = u - 0.8 * e / gain                    # a tilt towards image u moves the ring by gain * u
            if last is None:
                print(f"[LEVEL] h={h}: ring not seen, skipped", flush=True)
                continue
            rows.append([h, round(float(u[0]), 5), round(float(u[1]), 5), last])
            print(f"[LEVEL] h={h:.2f} cm: ring was {first:.1f} px off, now {last:.1f}; tilt "
                  f"{math.degrees(math.asin(min(np.hypot(*u), 1.0))):.2f} deg towards image "
                  f"{math.degrees(math.atan2(u[1], u[0])):.0f} deg", flush=True)
        go((0.0, 0.0), 8.26)
        # Relative to 8.26 cm: the servo offsets and the balance loop's integral already level the plate
        # there, and the plate does not come back to exactly the same rest from different sides (2.3 px
        # seen), so that row is the zero. Heights where the ring could not be brought back are left out.
        ref = next((r for r in rows if abs(r[0] - 8.26) < 1e-6), [8.26, 0.0, 0.0])
        rows = [[r[0], round(r[1] - ref[1], 5), round(r[2] - ref[2], 5)] for r in rows if r[3] < 1.5]
        OUT.write_text(json.dumps({"measured": time.strftime("%Y-%m-%d %H:%M"), "ring_px_per_unit_tilt": gain,
                                   "rows": rows}, indent=2) + "\n")
        print(f"[LEVEL] wrote {OUT}", flush=True)
    finally:
        robot.disarm()
        cam.terminate()


if __name__ == "__main__":
    main()
