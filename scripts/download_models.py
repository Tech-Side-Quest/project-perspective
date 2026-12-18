"""Download the V1/V2 models listed in models/manifest.json (Depth Anything V2 Small + LaMa) from their pinned
Hugging Face revisions and verify every file by size and SHA-256.

    .venv/bin/python scripts/download_models.py               # the selected models (required, ~160 MB)
    .venv/bin/python scripts/download_models.py --candidates  # every benchmark candidate too (optional)
    .venv/bin/python scripts/download_models.py --verify      # check only, download nothing

Files that already exist with the right checksum are not downloaded again; interrupted downloads resume.
No account or token is needed. No remote code is executed: files are fetched as bytes over HTTPS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import DownloadError, fetch, human, is_valid  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.json"


def target_for(model: dict, file: dict) -> Path:
    local = ROOT / model["local_path"]
    if model["local_path"].endswith(".mlpackage"):
        # files are listed with their path inside the repo, e.g. X.mlpackage/Data/...
        inner = file["path"].split(".mlpackage/", 1)[1]
        return local / inner
    return local


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", action="store_true", help="also fetch non-selected benchmark candidates")
    ap.add_argument("--verify", action="store_true", help="verify only; do not download")
    a = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    models = [m for m in manifest["models"] if m["selected"] or a.candidates]
    todo = [(m, f) for m in models for f in m["files"] if not is_valid(target_for(m, f), f["size"], f["sha256"])]
    total = sum(int(f["size"]) for m in models for f in m["files"])
    need = sum(int(f["size"]) for _, f in todo)
    print(f"[models] {len(models)} model(s), {human(total)} on disk; {human(need)} to download")
    failures = 0
    for m in models:
        print(f"[models] {m['name']} · {m['variant']}  ({m['repo']} @ {m['revision'][:10]}, {m['license']})")
        for f in m["files"]:
            dest = target_for(m, f)
            if (m, f) not in todo:
                print(f"    ok  {f['path']}")
                continue
            if a.verify:
                print(f"    MISSING/INVALID  {f['path']}")
                failures += 1
                continue
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{f['path']}"
            try:
                fetch(url, dest, int(f["size"]), f["sha256"], label=f["path"])
                print(f"    verified  {f['path']}  (SHA-256 {f['sha256'][:12]}...)")
            except DownloadError as exc:   # network and checksum errors are reported, not hidden
                print(f"    FAILED  {exc}")
                failures += 1
    print("[models] all verified" if not failures else f"[models] {failures} problem(s); run the command again to resume")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
