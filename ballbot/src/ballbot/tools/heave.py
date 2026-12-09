"""Open-loop heave test: move the level plate straight up and down and log what the camera sees.

    BALLBOT_HW=1 PYTHONPATH=src python -m ballbot.tools.heave [sweep|kick] [options]

The camera sits on the base and looks up, so anything that rises looks smaller: the ring's radius
measures the plate's height, the ball's radius measures the ball's height. Both are logged every frame
to --out (CSV), with the commanded height, so the plate's real stroke and timing and the moment a
ping-pong ball leaves the plate can be read off afterwards.

  sweep  step the commanded height through --levels (cm), holding each --hold s: the static map
         command height -> ring radius (which turns ring radius into mm of heave)
  wobble tilt the level plate back and forth along image x, then image y, at each of --freqs: how an
         object fixed on the plate (a coin) moves in the image when the plate tilts
  static tilt --amp deg towards each of --dirs image directions in turn, --secs s each, level in between:
         the static shift of an object fixed on the plate per degree, along and across the tilt
  sine   heave h0 + --a mm * sin(2 pi f t) for --secs s at each of --freqs, plate level: the plate's real
         amplitude and phase lag at each frequency (analyse with tools/heave_fit.py), i.e. how fast the
         plate can be moving up when a bouncing ball lands on it
  kick   --n times: command h0 + --dh, hold --up s, command h0, wait --period s from the kick's start.
         Run it with the plate empty first (stroke, delay, rise time), then with the ball resting at the
         centre (does it leave the plate?)

The plate stays level throughout; nothing keeps the ball centred, so keep a hand near the plate.
"""
import argparse
import math
import time

from ballbot.runtime.camera import Camera
from ballbot.runtime.controller import RobotController
from ballbot.runtime.robotKinematics import RobotKinematics

H0 = 8.26                 # main.py's plate height, cm
H_MIN, H_MAX = 6.6, 9.6   # the kinematics solve 6.5-10.0 cm; servo commands stay inside the calibration clamps


class Logger:
    def __init__(self, cam, path):
        self.cam = cam
        self.f = open(path, "w", buffering=1)
        self.f.write("t,h_cmd,theta,phi,plate_ok,plate_x,plate_y,plate_r,ball_ok,ball_x,ball_y,ball_r,t_frame,t_cmd\n")
        self.t0 = time.perf_counter()
        self.h_cmd = H0
        self.t_cmd = None                 # when h_cmd was sent, if known (sine); else the row's own time
        self.theta = self.phi = 0.0

    def frame(self):
        cam = self.cam
        img = cam.take_picture()
        x, y, ok = cam.coordinate(img, cam.last_sensor_t)
        p = cam.plate
        pc = f"{int(p.valid)},{p.cx:.2f},{p.cy:.2f},{p.r:.3f}" if p is not None else "0,,,"
        r = getattr(cam, "last_radius", None) if ok else None
        bc = f"1,{x},{y},{r:.3f}" if r else "0,,,"
        # t = when the row was written; t_frame = when the frame was exposed; t_cmd = when h_cmd was sent
        now = time.perf_counter()
        self.f.write(f"{now - self.t0:.4f},{self.h_cmd:.4f},{self.theta:.3f},{self.phi:.1f},{pc},{bc},"
                     f"{cam.last_sensor_t - self.t0:.4f},{(self.t_cmd if self.t_cmd is not None else now) - self.t0:.4f}\n")

    def run_for(self, s):
        end = time.perf_counter() + s
        while time.perf_counter() < end:
            self.frame()


def go(robot, log, h):
    h = min(max(h, H_MIN), H_MAX)
    robot.Goto_N_time_spherical(0.0, 0.0, h)
    log.h_cmd = h


def wobble(robot, log, axis_img_deg, amp_deg, freq, secs, rotation_deg):
    """Tilt back and forth along one image axis: tilt = amp * sin(2 pi f t) towards axis (negative = the
    opposite side). phi is the kinematics' frame, = image direction - rotation_deg (as in main.py)."""
    t0 = time.perf_counter()
    while (t := time.perf_counter() - t0) < secs:
        a = amp_deg * math.sin(2 * math.pi * freq * t)
        phi = (axis_img_deg + (0.0 if a >= 0 else 180.0) - rotation_deg) % 360.0
        robot.Goto_N_time_spherical(abs(a), phi, H0)
        log.theta, log.phi = abs(a), phi
        log.frame()
    robot.Goto_N_time_spherical(0.0, 0.0, H0)
    log.theta = log.phi = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sweep", "kick", "wobble", "static", "sine"))
    ap.add_argument("--a", type=float, default=5.0, help="sine: commanded amplitude, mm")
    ap.add_argument("--dirs", type=int, default=8, help="static: tilt directions (image frame)")
    ap.add_argument("--amp", type=float, default=2.0, help="wobble: tilt amplitude, deg")
    ap.add_argument("--freqs", default="1,2,3.5", help="wobble: frequencies, Hz")
    ap.add_argument("--secs", type=float, default=4.0, help="wobble: s per frequency and axis")
    ap.add_argument("--out", default="/tmp/heave.csv")
    ap.add_argument("--levels", default="7.8,8.0,8.26,8.5,8.8,8.26", help="sweep: heights, cm")
    ap.add_argument("--hold", type=float, default=1.0, help="sweep: s per level")
    ap.add_argument("--h0", type=float, default=H0, help="kick, sine: resting / middle height, cm")
    ap.add_argument("--dh", type=float, default=0.3, help="kick: rise, cm")
    ap.add_argument("--up", type=float, default=0.06, help="kick: s at the top before coming back")
    ap.add_argument("--period", type=float, default=1.0, help="kick: s between kicks")
    ap.add_argument("--n", type=int, default=5, help="kick: number of kicks")
    a = ap.parse_args()

    cam = Camera()
    robot = RobotController(RobotKinematics())
    robot.arm()
    log = Logger(cam, a.out)
    try:
        go(robot, log, a.h0 if a.mode in ("kick", "sine") else H0)
        log.run_for(1.5)                              # settle; baseline radii
        if a.mode == "static":
            for i in range(a.dirs):
                img = 360.0 * i / a.dirs
                phi = (img - cam.rotation_deg) % 360.0
                robot.Goto_N_time_spherical(a.amp, phi, H0)
                log.theta, log.phi = a.amp, phi
                log.run_for(a.secs)
                robot.Goto_N_time_spherical(0.0, 0.0, H0)
                log.theta = log.phi = 0.0
                log.run_for(a.secs)
        elif a.mode == "wobble":
            for axis in (0.0, 90.0):                  # image x, then image y
                for fq in (float(v) for v in a.freqs.split(",")):
                    wobble(robot, log, axis, a.amp, fq, a.secs, cam.rotation_deg)
                    log.run_for(1.0)
        elif a.mode == "sine":
            # The command is sent from its own thread at ~200 Hz, so the sine the servos get does not
            # depend on the camera's frame rate; the camera loop only logs.
            import threading
            cmd = {"f": 0.0, "t0": 0.0, "run": True, "sent": (time.perf_counter(), a.h0)}

            def drive():
                while cmd["run"]:
                    t = time.perf_counter()
                    h = a.h0 + (0.1 * a.a * math.sin(2 * math.pi * cmd["f"] * (t - cmd["t0"])) if cmd["f"] else 0.0)
                    robot.Goto_N_time_spherical(0.0, 0.0, min(max(h, H_MIN), H_MAX))
                    cmd["sent"] = (t, h)
                    time.sleep(0.005)

            th = threading.Thread(target=drive, daemon=True)
            th.start()
            try:
                for fq in (float(v) for v in a.freqs.split(",")):
                    cmd["t0"], cmd["f"] = time.perf_counter(), fq
                    end = time.perf_counter() + a.secs
                    while time.perf_counter() < end:
                        log.t_cmd, log.h_cmd = cmd["sent"]
                        log.frame()
                    cmd["f"] = 0.0
                    log.t_cmd, log.h_cmd = None, a.h0
                    log.run_for(0.7)
            finally:
                cmd["run"] = False
                th.join()
        elif a.mode == "sweep":
            for h in (float(v) for v in a.levels.split(",")):
                go(robot, log, h)
                log.run_for(a.hold)
        else:
            for i in range(a.n):
                t = time.perf_counter()
                go(robot, log, a.h0 + a.dh)
                log.run_for(a.up)
                go(robot, log, a.h0)
                log.run_for(max(0.0, a.period - (time.perf_counter() - t)))
        go(robot, log, H0)
        log.run_for(1.0)
    finally:
        robot.disarm()
        cam.terminate()
        print(f"[heave] log: {a.out}", flush=True)


if __name__ == "__main__":
    main()
