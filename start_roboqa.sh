#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

PY_BIN="${PYTHON:-python3}"
if ! command -v "$PY_BIN" >/dev/null 2>&1; then
  PY_BIN="python"
fi

echo "========================================================"
echo "  RoboQA Studio - Local Robotics Data Workbench"
echo "  URL: http://127.0.0.1:8000  (API Docs: /docs)"
echo "  Press Ctrl+C to stop."
echo "========================================================"

if command -v open >/dev/null 2>&1; then
  (sleep 2 && open "http://127.0.0.1:8000") &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:8000") &
fi

exec "$PY_BIN" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
