#!/usr/bin/env bash
# One-time setup for V1/V2 (required): isolated .venv, verified model download (~160 MB), frontend build,
# synthetic test scenes. V3 and V4 are optional add-ons: ./scripts/setup_v3.sh and ./scripts/setup_v4.sh.
# Touches nothing outside this folder (no global pip, no system settings, no sudo).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=/dev/null
source scripts/_python.sh
if [ ! -x .venv/bin/python ]; then
  echo "· creating .venv with $PY ($("$PY" --version 2>&1))"; "$PY" -m venv .venv
fi
echo "· installing Python dependencies into .venv"
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
echo "· downloading + verifying V1/V2 models (pinned revisions, SHA-256)"
.venv/bin/python scripts/download_models.py
echo "· building the frontend"
command -v npm >/dev/null || { echo "npm not found: install Node.js 20+ (https://nodejs.org)"; exit 1; }
( cd frontend && npm ci --no-audit --no-fund && npm run build )
echo "· generating synthetic test scenes"
.venv/bin/python scripts/generate_test_scenes.py
echo
echo "Setup complete. Start with ./scripts/start.sh  ->  http://127.0.0.1:8770"
echo "Optional: ./scripts/setup_v3.sh (V3, ~9.1 GB of weights) · ./scripts/setup_v4.sh (V4, 2.8 GB checkpoint)"
