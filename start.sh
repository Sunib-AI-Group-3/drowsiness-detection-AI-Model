#!/usr/bin/env bash
# Native Linux/macOS launcher for VigilAI (No Docker)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[VigilAI] Creating Python virtual environment (.venv)..."
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.12
  elif command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv .venv
  elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv .venv
  else
    python3 -m venv .venv
  fi
fi

echo "[VigilAI] Installing Python dependencies..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python -r requirements.txt
else
  .venv/bin/pip install -r requirements.txt
fi

pushd Frontend >/dev/null
if [ ! -d "node_modules" ]; then
  echo "[VigilAI] Installing Frontend dependencies..."
  npm install
fi
echo "[VigilAI] Building Frontend production bundle..."
npm run build
popd >/dev/null

PORT="${PORT:-8000}"
echo "[VigilAI] Launching unified app on http://localhost:${PORT}"
exec .venv/bin/python run.py --port "${PORT}"
