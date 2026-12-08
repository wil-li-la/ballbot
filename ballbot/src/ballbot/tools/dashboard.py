"""The dashboard: camera view, sense charts, act / plan charts. Its own process, so drawing never takes
time from the control loop.

    PYTHONPATH=src python3 -m ballbot.tools.dashboard [http://127.0.0.1:8000/raw] [--port 8001] [--no-window]

Reads the runtime's telemetry snapshots (/raw, 15 a second; only the newest is kept), draws them
(runtime/panel.py), shows the picture in a window on this machine's screen when it has one, and serves it
to browsers at http://<this machine>:8001/ . The corner label is the picture's age: now - the camera
frame's exposure time (same clock when run on the robot itself).
"""
import os
import pickle
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from ballbot.runtime import panel
from ballbot.runtime.sense import SenseMonitor

args = [a for a in sys.argv[1:] if not a.startswith("--")]
url = args[0] if args else "http://127.0.0.1:8000/raw"
port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8001
window = "--no-window" not in sys.argv and bool(os.environ.get("DISPLAY"))
latest = {"snap": None, "n": 0}
out = {"jpg": None, "n": 0}
lock, out_cv = threading.Lock(), threading.Condition()


def reader():
    while True:
        try:
            s = urllib.request.urlopen(url, timeout=5)
            while True:
                line = s.readline()
                if not line:
                    break
                if not line.lower().startswith(b"content-length"):
                    continue
                n = int(line.split(b":")[1])
                s.readline()
                snap = pickle.loads(s.read(n))     # from the robot's own runtime on this machine
                with lock:
                    latest["snap"] = snap
                    latest["n"] += 1
        except Exception as e:                     # the runtime is restarting: try again
            print("[dashboard] reconnect:", e, flush=True)
            time.sleep(1.0)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/live":
            body = (b'<html><body style="margin:0;background:#181818;text-align:center">'
                    b'<img src="/live" style="max-width:100vw;max-height:100vh"></body></html>')
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()
        seen = 0
        while True:
            with out_cv:
                out_cv.wait_for(lambda: out["n"] != seen, timeout=1.0)
                seen, jpg = out["n"], out["jpg"]
            if jpg is None:
                continue
            try:
                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return


threading.Thread(target=reader, daemon=True).start()
server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"[dashboard] http://0.0.0.0:{port}/  window={'on' if window else 'off'}", flush=True)
mon = SenseMonitor(93.0, 23.1, (0.0, 0.0))        # only draws; its numbers come with each snapshot
if window:
    cv2.namedWindow("ballbot", cv2.WINDOW_NORMAL)
shown, ages, size = -1, [], None
while True:
    with lock:
        snap, n = latest["snap"], latest["n"]
    if snap is None or n == shown:
        if window:
            if cv2.waitKey(5) & 0xFF == 27:
                break
        else:
            time.sleep(0.005)
        continue
    shown = n
    img = panel.render(snap, mon)
    task = snap.get("task")
    if task:                                       # status bar: which task, and what it is doing now
        name, text, key = task
        colour = {"go": (60, 170, 60), "wait": (0, 150, 230), "idle": (110, 110, 110)}[key]
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), colour, -1)
        line = f"{name} | {text}"
        scale = min(0.7, 0.7 * (img.shape[1] - 24) / cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0])
        cv2.putText(img, line, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2 if scale > 0.55 else 1, cv2.LINE_AA)
    age = (time.monotonic() - snap["t"]) * 1e3
    ages = (ages + [age])[-30:]
    label = "picture age %.0f ms (median %.0f)" % (age, sorted(ages)[len(ages) // 2])
    cv2.putText(img, label, (img.shape[1] - 250, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    with out_cv:
        out["jpg"] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        out["n"] += 1
        out_cv.notify_all()
    if window:
        if img.shape[:2] != size:                  # fit the screen, keep the picture's shape
            size = img.shape[:2]
            k = min(1800 / size[1], 980 / size[0])
            cv2.resizeWindow("ballbot", int(size[1] * k), int(size[0] * k))
        cv2.imshow("ballbot", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break
