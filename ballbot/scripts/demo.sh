#!/usr/bin/env bash
# Demo launcher: one command per demo. Stops a running balancer first, then starts the chosen one in the
# background with the debug stream on :8000.
#
#   scripts/demo.sh balance   hold the ball at the centre
#   scripts/demo.sh circle    balance, then 3, 2, 1 and 10 laps on the 5 cm circle (config/trajectory.json)
#   scripts/demo.sh bounce    hold the ball above the plate, release at "OK - release" (config/bounce.json);
#   scripts/demo.sh heave     act test: the empty plate goes up and down as config/heave.json says
#   scripts/demo.sh stop      stop the running demo
#
# Start with the plate empty (startup calibration tilts it), put the ball on after "[AUTOCAL] applied".
# Every mode also starts the dashboard (camera + sense + act / plan charts): Pi screen and http://<pi>:8001/
# Log: /tmp/run.log   trace: /tmp/trace.csv   stream: http://<pi>:8000/
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mode="${1:-}"

stop_running() {
  if pgrep -f "ballbot[.]runtime[.]main" >/dev/null; then
    pkill -INT -f "ballbot[.]runtime[.]main" || true
    for _ in $(seq 50); do pgrep -f "ballbot[.]runtime[.]main" >/dev/null || return 0; sleep 0.1; done
    echo "[demo] the old run did not stop in 5 s" >&2; exit 1
  fi
}

case "$mode" in
  balance|circle|bounce|heave) ;;
  stop) stop_running; echo "[demo] stopped"; exit 0 ;;
  *) echo "usage: $0 balance|circle|bounce|heave|stop" >&2; exit 2 ;;
esac

stop_running
pkill -f "tools[./]dashboar[d]" 2>/dev/null || true
# BALLBOT_DEBUG=1 prints three lines per frame; bounce needs every frame, so it runs without them
debug=1; { [ "$mode" = bounce ] || [ "$mode" = heave ]; } && debug=0
BALLBOT_MODE="$mode" BALLBOT_TRACE=/tmp/trace.csv BALLBOT_HW=1 BALLBOT_DEBUG=$debug BALLBOT_STREAM_PORT=8000 \
  PYTHONPATH=src setsid -f .venv/bin/python -u -m ballbot.runtime.main > /tmp/run.log 2>&1 < /dev/null
echo "[demo] $mode started; log /tmp/run.log, stream http://$(hostname -I 2>/dev/null | awk '{print $1}'):8000/"
# The dashboard (camera + sense + act / plan charts) is its own process: on the Pi's screen when it has
# one, and for browsers at http://<pi>:8001/
disp=""; [ -e /tmp/.X11-unix/X0 ] && disp=":0"
DISPLAY="$disp" XDG_RUNTIME_DIR=/run/user/$(id -u) PYTHONPATH=src setsid -f nice -n 5 .venv/bin/python -u -m ballbot.tools.dashboard \
  > /tmp/dashboard.log 2>&1 < /dev/null
echo "[demo] dashboard http://$(hostname -I 2>/dev/null | awk '{print $1}'):8001/"
