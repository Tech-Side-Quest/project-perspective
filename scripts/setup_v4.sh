#!/usr/bin/env bash
# Optional V4 (Apple SHARP, 3D Gaussians) add-on: isolated .venv-v4 (PyTorch + Apple ml-sharp at a pinned
# commit) and the SHARP checkpoint (2.8 GB from Apple), SHA-256 verified.
#   ./scripts/setup_v4.sh            # asks you to accept the research-only model licence
#   ./scripts/setup_v4.sh --yes      # you have read the Apple ML Research Model License and accept it
# Remove with: rm -rf .venv-v4 models/v4 runtime/v4   (V1/V2/V3 keep working)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=/dev/null
source scripts/_python.sh
ACCEPT=""
[ "${1:-}" = "--yes" ] && ACCEPT=1
if [ -z "$ACCEPT" ]; then
  python3 scripts/download_v4_model.py || true
  read -r -p "Type 'yes' to accept this licence and download: " ans
  [ "$ans" = "yes" ] || { echo "Not accepted; nothing downloaded."; exit 1; }
fi
command -v git >/dev/null || { echo "git is required to install Apple ml-sharp"; exit 1; }
[ -x .venv-v4/bin/python ] || { echo "· creating .venv-v4 with $PY"; "$PY" -m venv .venv-v4; }
echo "· installing V4 dependencies into .venv-v4 (PyTorch, Apple ml-sharp @ aed6527; about 1.1 GB)"
.venv-v4/bin/python -m pip install --quiet --upgrade pip
.venv-v4/bin/python -m pip install --quiet -r requirements-v4.txt
echo "· downloading + verifying the SHARP checkpoint"
.venv-v4/bin/python -I scripts/download_v4_model.py --accept-license
echo "V4 ready. Open http://127.0.0.1:8770/studio (no restart needed)."
