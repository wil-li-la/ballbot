"""Low-latency viewer for the runtime's /live stream, for the Pi's own screen.

    python3 -m ballbot.tools.liveview_local [http://127.0.0.1:8000/live]

Shows only the newest frame (a reader thread drops anything older), unlike ffplay, which assumes 25 fps
for MJPEG and queues frames that arrive faster, so its delay grows without bound. The title and a
corner label show each frame's age: now - the frame's sensor exposure time (X-Sensor-Time, the same
monotonic clock on the same machine).
"""
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/live"
latest = {"jpg": None, "t": None, "n": 0}
lock = threading.Lock()


def reader():
    while True:
        try:
            s = urllib.request.urlopen(url, timeout=5)
            while True:
                line = s.readline()
                if not line:
                    break
                if not line.startswith(b"--f"):
                    continue
                hdr = {}
                while True:
                    h = s.readline().strip()
                    if not h:
                        break
                    k, _, v = h.partition(b":")
                    hdr[k.strip().lower()] = v.strip()
                n = int(hdr.get(b"content-length", b"0"))
                jpg = s.read(n)
                with lock:
                    latest["jpg"], latest["t"] = jpg, float(hdr.get(b"x-sensor-time", b"0"))
                    latest["n"] += 1
        except Exception as e:                      # server restarting: retry
            print("[liveview] reconnect:", e, flush=True)
            time.sleep(1.0)


threading.Thread(target=reader, daemon=True).start()
cv2.namedWindow("ballbot-live", cv2.WINDOW_NORMAL)
cv2.resizeWindow("ballbot-live", 1068, 600)
shown, ages, size = -1, [], None
while True:
    with lock:
        jpg, t, n = latest["jpg"], latest["t"], latest["n"]
    if jpg is not None and n != shown:
        shown = n
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        age = (time.monotonic() - t) * 1e3 if t else 0.0
        ages = (ages + [age])[-30:]
        label = f"age {age:.0f} ms (median {sorted(ages)[len(ages) // 2]:.0f})"
        cv2.putText(img, label, (img.shape[1] - 230, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(img, label, (img.shape[1] - 230, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if img.shape[:2] != size:                # fit the screen, keep the frame's shape (video + panel)
            size = img.shape[:2]
            k = min(1800 / size[1], 980 / size[0])
            cv2.resizeWindow("ballbot-live", int(size[1] * k), int(size[0] * k))
        cv2.imshow("ballbot-live", img)
        if n % 150 == 0:
            print(f"[liveview] frame age median {sorted(ages)[len(ages) // 2]:.0f} ms", flush=True)
    if cv2.waitKey(5) & 0xFF == 27:
        break
