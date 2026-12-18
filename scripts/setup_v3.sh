#!/usr/bin/env bash
# Optional V3 (generative inpainting) add-on: isolated .venv-v3 (PyTorch + diffusers) and the pinned
# Stable Diffusion inpainting weights (~9.1 GB: SDXL 6.9 GB + SD 1.5 2.1 GB), SHA-256 verified.
#   ./scripts/setup_v3.sh            # asks you to accept the model licences
#   ./scripts/setup_v3.sh --yes      # you have read THIRD_PARTY_NOTICES.md and accept them
# Remove with: rm -rf .venv-v3 models/v3 runtime/v3   (V1/V2/V4 keep working)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=/dev/null
source scripts/_python.sh
ACCEPT=""
[ "${1:-}" = "--yes" ] && ACCEPT=1
if [ -z "$ACCEPT" ]; then
  python3 scripts/download_v3_models.py || true
  read -r -p "Type 'yes' to accept these licences and download: " ans
  [ "$ans" = "yes" ] || { echo "Not accepted; nothing downloaded."; exit 1; }
fi
[ -x .venv-v3/bin/python ] || { echo "· creating .venv-v3 with $PY"; "$PY" -m venv .venv-v3; }
echo "· installing V3 dependencies into .venv-v3 (PyTorch, diffusers; about 1.1 GB)"
.venv-v3/bin/python -m pip install --quiet --upgrade pip
.venv-v3/bin/python -m pip install --quiet -r requirements-v3.txt
echo "· downloading + verifying V3 weights"
.venv-v3/bin/python -I scripts/download_v3_models.py --accept-license
echo "V3 ready. Reload the dashboard and pick V3 MAX QUALITY (no restart needed)."
