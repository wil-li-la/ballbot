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

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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


# ---- /jog: find the mechanism's own end stops by hand (act test, scripts/demo.sh heave) ----
# Buttons move all legs or one leg by a step, with the lost-motion compensation off and the software
# clamps open (heave.json "legs_deg", "clamp": false), so what stops the plate is the hardware. The page
# shows the plate's real height from the ring and how far the last press moved it; "mark" appends the
# position to config/act_limits.json.
REPO_ROOT = Path(__file__).resolve().parents[3]
HEAVE_PATH = Path(os.getenv("BALLBOT_HEAVE", str(REPO_ROOT / "config" / "heave.json")))
LIMITS_PATH = REPO_ROOT / "config" / "act_limits.json"
TRACE_PATH = os.getenv("BALLBOT_TRACE", "/tmp/trace.csv")
JOG_MID = 61.92                                   # model angle at 8.26 cm; a larger angle = lower
RING_Z0_MM = 88.6
jog = {"legs": [JOG_MID] * 3, "before": None, "t_press": 0.0, "r0": None}


def ring_now():
    """(ok, cx, cy, r) of the plate's ring from the runtime's trace, newest line."""
    try:
        with open(TRACE_PATH, "rb") as f:
            f.seek(0, 2)
            f.seek(max(f.tell() - 600, 0))
            c = f.read().decode(errors="replace").strip().splitlines()[-1].split(",")
        return c[10] == "1", float(c[11]), float(c[12]), float(c[13])
    except (OSError, ValueError, IndexError):
        return False, 0.0, 0.0, 0.0


def jog_state():
    ok, cx, cy, r = ring_now()
    with lock:
        snap = latest["snap"]
    if ok and jog["r0"] is None and jog["legs"] == [JOG_MID] * 3:
        jog["r0"] = r                              # the ring at the middle position: heights are relative to it
    mm = RING_Z0_MM * (jog["r0"] / r - 1.0) if ok and jog["r0"] else None
    moved = None
    if mm is not None and jog["before"] is not None and time.time() - jog["t_press"] > 0.6:
        moved = mm - jog["before"]
    servo = [round(float(v), 1) for v in snap["last_servo"]] if snap and snap.get("last_servo") else None
    return {"legs": jog["legs"], "servo": servo, "ring": ok, "mm": mm, "moved": moved, "cx": cx, "cy": cy, "r": r,
            "heave": bool(snap and snap.get("heave"))}


def jog_send():
    cfg = {"wave": "hold", "unit": "deg", "h_deg": JOG_MID, "legs_deg": jog["legs"], "lash": "none",
           "level": False, "balance": False, "clamp": False}
    tmp = HEAVE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg))
    tmp.replace(HEAVE_PATH)


def jog_do(path, q):
    if path == "/jog/step":
        leg, d = int(q["leg"][0]), max(-5.0, min(5.0, float(q["d"][0])))
        st = jog_state()
        jog["before"], jog["t_press"] = st["mm"], time.time()
        jog["legs"] = [round(a + d, 2) if leg in (0, k + 1) else a for k, a in enumerate(jog["legs"])]
        jog_send()
    elif path == "/jog/home":
        jog["legs"], jog["before"] = [JOG_MID] * 3, None
        jog_send()
    elif path == "/jog/mark":
        st = jog_state()
        rows = json.loads(LIMITS_PATH.read_text()) if LIMITS_PATH.exists() else []
        rows.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "which": q["w"][0], "legs_model_deg": st["legs"],
                     "servo_deg": st["servo"], "plate_mm_from_middle": None if st["mm"] is None else round(st["mm"], 1),
                     "ring": [round(st["cx"], 1), round(st["cy"], 1), round(st["r"], 2)] if st["ring"] else None})
        LIMITS_PATH.write_text(json.dumps(rows, indent=1))
    st = jog_state()
    st["marks"] = json.loads(LIMITS_PATH.read_text())[-6:] if LIMITS_PATH.exists() else []
    return st


JOG_PAGE = """<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{margin:0;background:#181818;color:#ddd;font:15px sans-serif}img{width:100%;max-width:900px}
button{font-size:20px;padding:12px 14px;margin:3px;border-radius:8px;border:0;background:#3a3a3a;color:#fff}
button:active{background:#777}.up{background:#1f6f3a}.dn{background:#8a4a14}.mk{background:#1d4ed8}
#s{font:15px monospace;white-space:pre;padding:6px 10px}.row{padding:2px 8px}b{display:inline-block;width:8.5em}</style></head>
<body><img src="/live"><div id="s">...</div>
<div class="row"><b>三支腳一起</b><button class="up" onclick="st(0,-3)">▲▲ 3°</button><button class="up" onclick="st(0,-1)">▲ 1°</button>
<button class="dn" onclick="st(0,1)">▼ 1°</button><button class="dn" onclick="st(0,3)">▼▼ 3°</button></div>
<div class="row"><b>s1 (輸出 13)</b><button class="up" onclick="st(1,-1)">▲</button><button class="dn" onclick="st(1,1)">▼</button></div>
<div class="row"><b>s2 (輸出 11)</b><button class="up" onclick="st(2,-1)">▲</button><button class="dn" onclick="st(2,1)">▼</button></div>
<div class="row"><b>s3 (輸出 14)</b><button class="up" onclick="st(3,-1)">▲</button><button class="dn" onclick="st(3,1)">▼</button></div>
<div class="row"><button class="mk" onclick="go('/jog/mark?w=top')">記錄：最高</button>
<button class="mk" onclick="go('/jog/mark?w=bottom')">記錄：最低</button><button onclick="go('/jog/home')">回中間</button></div>
<script>
function show(j){let f=v=>v==null?'--':v.toFixed(1);
 let t=(j.heave?'':'!! 目前不是 act 測試模式，按鈕不會動 (demo.sh heave)\n')+
 '盤面高度（相對中間）: '+(j.ring?f(j.mm)+' mm':'看不到圓環')+'    上一次按鍵移動: '+(j.moved==null?'--':f(j.moved)+' mm'+(Math.abs(j.moved)<0.3?'   ← 沒有動':''))+
 '\n模型角 s1/s2/s3: '+j.legs.map(f).join(' / ')+'    伺服角: '+(j.servo?j.servo.map(f).join(' / '):'--')+'  (0 或 180 = 伺服自己的極限)';
 if(j.marks)t+='\n'+j.marks.map(m=>m.time.slice(11)+' '+m.which+'  伺服 '+(m.servo_deg||[]).join('/')+'  盤面 '+m.plate_mm_from_middle+' mm').join('\n');
 document.getElementById('s').textContent=t}
let marks=null;
function go(u){fetch(u).then(r=>r.json()).then(j=>{marks=j.marks;show(j)})}
function st(l,d){go('/jog/step?leg='+l+'&d='+d)}
setInterval(()=>fetch('/jog/state').then(r=>r.json()).then(j=>{j.marks=marks;show(j)}),300);go('/jog/state2');
</script></body></html>""".encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/jog"):
            if u.path == "/jog":
                body, kind = JOG_PAGE, "text/html; charset=utf-8"
            else:
                st = jog_state() if u.path == "/jog/state" else jog_do(u.path, parse_qs(u.query))
                body, kind = json.dumps(st).encode(), "application/json"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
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
