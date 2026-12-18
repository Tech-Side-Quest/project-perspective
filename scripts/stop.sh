#!/usr/bin/env bash
# Stop PERSPECTIVE. Only the process recorded in runtime/server.pid is stopped, and only
# after confirming it is this project's uvicorn server. Nothing else is touched.
set -euo pipefail
cd "$(dirname "$0")/.."
PIDF=runtime/server.pid
[ -f "$PIDF" ] || { echo "Not running (no runtime/server.pid)."; exit 0; }
PID=$(cat "$PIDF")
if kill -0 "$PID" 2>/dev/null && ps -o command= -p "$PID" | grep -q "backend.main:app"; then
  kill "$PID"
  for i in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 0.25; done
  kill -0 "$PID" 2>/dev/null && { echo "Still running; sending SIGKILL to $PID"; kill -9 "$PID"; }
  echo "Stopped PERSPECTIVE (pid $PID)."
else
  echo "pid $PID is not a PERSPECTIVE server (stale pid file); nothing stopped."
fi
rm -f "$PIDF" runtime/server.port
rm -rf runtime/sessions   # uploaded photos never outlive the server
