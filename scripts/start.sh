#!/usr/bin/env bash
# Start PERSPECTIVE on 127.0.0.1 (default port 8770). Never binds to a public interface.
# If 8770 is taken by something else, the next free port in 8771-8779 is used (nothing is killed).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
mkdir -p runtime
PIDF=runtime/server.pid; PORTF=runtime/server.port; LOG=runtime/server.log

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && ps -o command= -p "$(cat "$PIDF")" | grep -q "backend.main:app"; then
  echo "PERSPECTIVE is already running: http://127.0.0.1:$(cat "$PORTF")  (pid $(cat "$PIDF"))"; exit 0
fi
[ -x .venv/bin/python ] || { echo "Run ./scripts/setup.sh first"; exit 1; }
[ -f frontend/dist/index.html ] || { echo "Frontend not built: (cd frontend && npm run build)"; exit 1; }

port_free() { ! lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }
PORT=${PERSPECTIVE_PORT:-8770}
if ! port_free "$PORT"; then
  echo "Port $PORT is in use by another program (left untouched)."
  for p in $(seq 8771 8779); do if port_free "$p"; then PORT=$p; break; fi; done
  port_free "$PORT" || { echo "No free port in 8770-8779"; exit 1; }
fi

echo "Starting PERSPECTIVE on http://127.0.0.1:$PORT  (log: runtime/server.log)"
PERSPECTIVE_PORT=$PORT nohup .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "$PORT" \
  --log-level info --no-access-log >>"$LOG" 2>&1 &
echo $! > "$PIDF"; echo "$PORT" > "$PORTF"
for i in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    echo "Ready: http://127.0.0.1:$PORT  (pid $(cat "$PIDF")) — models load in the background; watch the status pill."; exit 0
  fi
  sleep 0.5
done
echo "Server did not answer within 30 s — see runtime/server.log"; exit 1
