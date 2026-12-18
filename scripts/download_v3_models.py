"""Optional V3 model download (NOT needed for V1, V2 or V4).

Fetches the fp16 safetensors files pinned in models/v3.lock.json from their pinned Hugging Face revisions
over HTTPS and checks every file's size and SHA-256 against that lock file. Writes models/v3/manifest.json,
which the app reads to see what is installed. Interrupted downloads resume. No account or token is needed.

    python3 scripts/download_v3_models.py --accept-license            # both models (~9.1 GB)
    python3 scripts/download_v3_models.py --accept-license sdxl       # SDXL only: HIGH and MAXIMUM presets
    python3 scripts/download_v3_models.py --accept-license sd15       # SD 1.5 only: QUICK preset
    python3 scripts/download_v3_models.py --verify                    # check what is installed

Remove V3 assets at any time with:  rm -rf models/v3   (V1/V2/V4 are unaffected)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import DownloadError, fetch, human, is_valid  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "models" / "v3.lock.json"
OUT = ROOT / "models" / "v3"
KEYS = {"sdxl": "sdxl-inpainting-0.1-fp16", "sd15": "sd15-inpainting-fp16"}

NOTICE = """\
V3 downloads third-party Stable Diffusion inpainting weights. They are NOT covered by this project's MIT licence:
  * SDXL 1.0 Inpainting 0.1 - CreativeML Open RAIL++-M
  * Stable Diffusion 1.5 Inpainting - CreativeML Open RAIL-M
Both licences carry use-based restrictions (Attachment A) that apply to every use and every output.
Read them before downloading: see THIRD_PARTY_NOTICES.md and the model pages:
  https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1
  https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting
Re-run with --accept-license to confirm you have read and accept them."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", help="sdxl, sd15 or all (default: all)")
    ap.add_argument("--accept-license", action="store_true", help="confirm you accept the model licences")
    ap.add_argument("--verify", action="store_true", help="verify only; do not download")
    a = ap.parse_args()
    bad = [k for k in a.which if k not in (*KEYS, "all")]
    if bad:
        ap.error(f"unknown model {bad[0]!r}: choose sdxl, sd15 or all")
    lock = json.loads(LOCK.read_text())["models"]
    want = [KEYS[k] for k in a.which if k != "all"] or list(KEYS.values())
    if not a.verify and not a.accept_license:
        print(NOTICE)
        return 2
    plan = {mid: [f for f in lock[mid]["files"] if not is_valid(OUT / mid / f["path"], f["size"], f["sha256"])] for mid in want}
    need = sum(f["size"] for fs in plan.values() for f in fs)
    print(f"[v3] {', '.join(want)}: {human(sum(lock[m]['total_bytes'] for m in want))} on disk; {human(need)} to download")
    man_p = OUT / "manifest.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else {"schema": 1, "models": {}}
    failures = 0
    for mid in want:
        m = lock[mid]
        print(f"[v3] {m['name']}  ({m['repo']} @ {m['revision'][:10]}, {m['license']})")
        ok_all = True
        for f in m["files"]:
            dest = OUT / mid / f["path"]
            if f not in plan[mid]:
                print(f"    ok  {f['path']}")
                continue
            if a.verify:
                print(f"    MISSING/INVALID  {f['path']}")
                ok_all = False
                continue
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{f['path']}"
            try:
                fetch(url, dest, f["size"], f["sha256"], label=f"{mid}/{f['path']}")
                print(f"    verified  {f['path']}  ({human(f['size'])}, SHA-256 {f['sha256'][:12]}...)")
            except DownloadError as exc:
                print(f"    FAILED  {exc}")
                ok_all = False
        if ok_all and not a.verify:
            manifest["models"][mid] = {k: m[k] for k in ("name", "repo", "revision", "license", "license_url")} | {
                "id": mid, "local_path": f"models/v3/{mid}", "files": m["files"], "total_bytes": m["total_bytes"],
                "downloaded": time.strftime("%Y-%m-%d %H:%M")}
            OUT.mkdir(parents=True, exist_ok=True)
            man_p.write_text(json.dumps(manifest, indent=1))
        failures += not ok_all
    print("[v3] all verified" if not failures else f"[v3] {failures} model(s) incomplete; run the command again to resume")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
