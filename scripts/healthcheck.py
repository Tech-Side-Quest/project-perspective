"""Check a running PERSPECTIVE server: API up, models loaded, UI served, bound to 127.0.0.1 only.

Usage: .venv/bin/python scripts/healthcheck.py [--full]
  --full  also runs one photo (synthetic gallery scene) through depth -> render -> AI repair.
Exit code 0 = healthy.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def get(url, method="GET", body=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"} if body is not None else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
        return json.loads(data) if r.headers.get("content-type", "").startswith("application/json") else data


def main() -> int:
    pf = ROOT / "runtime" / "server.port"
    port = pf.read_text().strip() if pf.exists() else "8770"
    base = f"http://127.0.0.1:{port}"
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  — ' + detail) if detail else ''}")

    print(f"PERSPECTIVE healthcheck · {base}")
    try:
        h = get(f"{base}/api/health")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  server not reachable: {e}")
        return 1
    for _ in range(60):
        if h["status"] != "LOADING MODELS":
            break
        time.sleep(1)
        h = get(f"{base}/api/health")
    check("API responds", h["ok"])
    check("models ready", h["status"] == "MODELS READY", h["status"])
    for m in h["models"]:
        check(f"{m['role']} model", m["state"] == "ready", f"{m['id']} ({m['runtime']}, {m['bytes'] / 1e6:.1f} MB)" if m["bytes"] else str(m))
    html = get(f"{base}/")
    check("UI served", b"PERSPECTIVE" in html)
    lsof = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
    listen = [ln.split()[8] for ln in lsof.splitlines()[1:] if len(ln.split()) > 8]
    check("bound to loopback only", listen and all(a.startswith("127.0.0.1:") for a in listen), ", ".join(listen))
    s = get(f"{base}/api/system")
    print(f"  info  server RSS {s['process_rss_mb']} MB · power {s['power']} · low power mode {s['low_power_mode']}")
    if "--full" in sys.argv:
        sid = get(f"{base}/api/sessions/gallery/synthetic_card_and_wall", "POST")["session"]
        t = time.time()
        d = get(f"{base}/api/sessions/{sid}/depth", "POST")
        check("depth + scene", d["scene"]["mesh"]["triangles"] > 0, f"{(time.time() - t) * 1000:.0f} ms, identity PSNR {d['scene']['identity_check']['psnr_db']} dB")
        v = get(f"{base}/api/sessions/{sid}/render", "POST", {"camera": {"tx": 0.06}})
        check("novel view render", v["stats"]["coverage"] > 0, f"missing {v['stats']['coverage'] * 100:.1f}% · {v['stats']['synthesis_level']}")
        a = get(f"{base}/api/sessions/{sid}/views/{v['view_id']}/inpaint", "POST")["ai"]
        check("AI reconstruction (valid pixels preserved)", a.get("preserved_valid_pixels"), f"{a['total_ms']:.0f} ms, {len(a['crops'])} crops")
        get(f"{base}/api/sessions/{sid}", "DELETE")
    print("HEALTHY" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
