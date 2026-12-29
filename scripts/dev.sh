#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_PY="$ROOT_DIR/backend/.venv/bin/python"

if [[ ! -x "$BACKEND_PY" ]]; then
  echo "Missing backend virtualenv at backend/.venv" >&2
  echo "Run: uv venv --python 3.13 backend/.venv && uv pip install --python backend/.venv/bin/python -r backend/requirements.txt" >&2
  exit 1
fi

MOCK_FLAG=""
if [[ "${1:-}" == "--mock" ]]; then
  MOCK_FLAG="--mock"
fi

cleanup() {
  trap - EXIT INT TERM
  echo ""
  echo "Stopping Ping..."
  [[ -n "${BACKEND_PY_PID:-}" ]] && kill "$BACKEND_PY_PID" 2>/dev/null || true
  [[ -n "${WEB_PID:-}" ]] && kill "$WEB_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

(
  cd "$ROOT_DIR/backend"
  exec "$BACKEND_PY" -m ping_backend.main --port 8000 $MOCK_FLAG
) &
BACKEND_PY_PID=$!

(
  cd "$ROOT_DIR/web"
  exec npm run dev -- --port 5173
) &
WEB_PID=$!

echo "Ping backend:  http://localhost:8000  (WS: ws://localhost:8000/ws/ping)"
echo "Ping frontend: http://localhost:5173"
echo "Press Ctrl+C to stop both services."

wait
