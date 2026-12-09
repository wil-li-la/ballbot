"""Each leg alone, swept up and down in 3 deg steps: ring shift along that leg's own axis (px).

    BALLBOT_HW=1 PYTHONPATH=src python -m ballbot.tools.legsweep        (program stopped, plate empty, ~2 min)

A healthy leg gives the same ring position for the same angle whichever way it was approached ("worst spread
at one angle" 2-3 px). A leg that ignores the first degrees after a reversal shows a wide spread: put that
many degrees in calibration.json "backlash" for the servo and run again.
"""
import math, time, cv2, numpy as np
from ballbot.runtime.camera import Camera
from ballbot.runtime.controller import RobotController
from ballbot.runtime.robotKinematics import RobotKinematics
cam = Camera(); robot = RobotController(RobotKinematics()); robot.arm()
k = robot.robot; k.solve_inverse_kinematics_spherical(0.0, 0.0, 8.26)
base = [math.degrees(math.pi/2 - t) for t in (k.theta1, k.theta2, k.theta3)]
def ring(n=10):
    pts = []
    for _ in range(n * 3):
        img = cam.take_picture(); cam.plate.update(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if cam.plate.valid: pts.append((cam.plate.cx, cam.plate.cy, cam.plate.r))
        if len(pts) >= n: break
    return np.median(np.array(pts), axis=0)
def pose(a):
    robot._force_angles(*a); time.sleep(0.5)
    for _ in range(5): cam.take_picture()
    return ring()
seq = [0, 3, 6, 9, 6, 3, 0, -3, -6, -9, -6, -3, 0, 3, 6, 9, 6, 3, 0, -3, -6, -9, -6, -3, 0]
for i in range(3):
    pose(base); P = []
    for d in seq:
        a = base[:]; a[i] += d; P.append(pose(a))
    P = np.array(P); xy = P[:, :2] - P[0, :2]
    u, s, vt = np.linalg.svd(xy - xy.mean(0)); ax = vt[0]
    proj = xy @ ax
    if np.polyfit(seq, proj, 1)[0] < 0: proj, ax = -proj, -ax
    up = np.polyfit([d for d in seq if d >= 0], [p for d, p in zip(seq, proj) if d >= 0], 1)[0]
    dn = np.polyfit([d for d in seq if d <= 0], [p for d, p in zip(seq, proj) if d <= 0], 1)[0]
    by = {}
    for d, p in zip(seq, proj): by.setdefault(d, []).append(p)
    hyst = max(max(v) - min(v) for v in by.values())
    print(f"s{i+1}: axis {math.degrees(math.atan2(ax[1], ax[0])):6.1f} deg | px per deg: angle up {up:.2f}, angle down {dn:.2f} | worst spread at one angle {hyst:.1f} px | ring r {P[:,2].min():.1f}-{P[:,2].max():.1f}", flush=True)
    print("   ", " ".join(f"{d:+d}:{p:+.1f}" for d, p in zip(seq, proj)), flush=True)
pose(base); cam.terminate()
