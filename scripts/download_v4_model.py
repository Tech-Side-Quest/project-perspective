"""Optional V4 model download: the Apple SHARP checkpoint (NOT needed for V1, V2 or V3).

Downloads sharp_2572gikvuh.pt from Apple's own URL (the one in Apple's ml-sharp README), checks its size and
SHA-256 and stores it in models/v4/sharp/. Interrupted downloads resume. No account or token is needed.

    python3 scripts/download_v4_model.py --accept-license
    python3 scripts/download_v4_model.py --verify

Remove V4 assets at any time with:  rm -rf models/v4 .venv-v4 runtime/v4   (V1/V2/V3 are unaffected)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import DownloadError, fetch, human, is_valid  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
DEST = ROOT / "models" / "v4" / "sharp" / "sharp_2572gikvuh.pt"
SIZE = 2_809_738_232
SHA256 = "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d"

NOTICE = """\
V4 downloads Apple's SHARP checkpoint (2.8 GB). It is NOT covered by this project's MIT licence.
It is released under the Apple Machine Learning Research Model License Agreement:
  * use is limited to non-commercial scientific research ("Research Purposes");
  * commercial use, product development and use in commercial products or services are excluded.
Read the full text before downloading:
  https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL
Re-run with --accept-license to confirm you have read and accept it."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-license", action="store_true", help="confirm you accept the Apple ML Research Model License")
    ap.add_argument("--verify", action="store_true", help="verify only; do not download")
    a = ap.parse_args()
    if is_valid(DEST, SIZE, SHA256):
        print(f"[v4] ok  {DEST.relative_to(ROOT)}  ({human(SIZE)}, SHA-256 {SHA256[:12]}...)")
        return 0
    if a.verify:
        print(f"[v4] MISSING/INVALID  {DEST.relative_to(ROOT)}")
        return 1
    if not a.accept_license:
        print(NOTICE)
        return 2
    print(f"[v4] Apple SHARP checkpoint: {human(SIZE)} from {URL}")
    try:
        fetch(URL, DEST, SIZE, SHA256, label=DEST.name)
    except DownloadError as exc:
        print(f"[v4] FAILED  {exc}")
        return 1
    print(f"[v4] verified  {DEST.relative_to(ROOT)}  (SHA-256 {SHA256[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
