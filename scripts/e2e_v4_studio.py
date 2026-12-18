"""Browser end-to-end test of V4 STUDIO through the real UI and the real app (no mocks).

    .venv/bin/python scripts/e2e_v4_studio.py --photo gallery/photos/indoor_living_room.jpg [--cancel]

Needs ./scripts/setup_v4.sh and a running server. A real SHARP build peaks at about 12 GB of memory: close
other heavy apps first. Chrome (ANGLE/Metal) via Playwright: file input upload -> photo check -> BUILD (real
SHARP inference) -> scene loads -> source view labelled -> move the camera -> label changes -> inspect the
source photo -> export (browser PNG, camera JSON, full-resolution reference render) -> delete the scene.
--cancel first starts a build and cancels it, and checks that no scene is shown as a result.
Prints one line per check and writes artifacts/e2e/v4/e2e_summary.json plus screenshots.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def _default_url() -> str:
    """The running server's URL: the port start.sh recorded in runtime/server.port, else 8770."""
    pf = ROOT / "runtime" / "server.port"
    return f"http://127.0.0.1:{pf.read_text().strip() if pf.exists() else '8770'}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", required=True)
    ap.add_argument("--url", default=_default_url() + "/studio", help="studio URL (default: from runtime/server.port, else 8770)")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "e2e" / "v4"))
    ap.add_argument("--cancel", action="store_true", help="also test cancelling a build")
    a = ap.parse_args()
    photo = Path(a.photo) if Path(a.photo).is_absolute() else ROOT / a.photo
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    api = a.url.rsplit("/studio", 1)[0]
    checks: list[tuple[str, bool, str]] = []
    logs: list[str] = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), str(detail)))
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)

    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal"])
        ctx = b.new_context(viewport={"width": 1470, "height": 900}, accept_downloads=True)
        pg = ctx.new_page()
        pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        pg.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
        ev = lambda js: pg.evaluate(js)  # noqa: E731

        def wait(js, timeout, step=0.5):
            t = time.time()
            while time.time() - t < timeout:
                try:
                    if ev(js):
                        return True
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(step)
            return False

        pg.goto(a.url)
        check("studio loads", wait("!!window.__v4", 20))
        check("single-photo picker", ev("!document.getElementById('file').multiple"))
        check("engine installed", wait("document.getElementById('build-engine').textContent.includes('SHARP') && !document.getElementById('build-engine').textContent.includes('NOT INSTALLED')", 15),
              ev("document.getElementById('build-engine').textContent"))

        def upload():
            pg.set_input_files("#file", str(photo))
            return wait("!!(window.__v4.S.scene && window.__v4.S.scene.photos.length === 1)", 60)

        if a.cancel:
            check("upload (cancel run)", upload())
            pg.click("#build")
            check("cancel button appears", wait("!document.getElementById('cancel').hidden", 30))
            time.sleep(4)
            pg.click("#cancel")
            ok = wait("window.__v4.S.job && window.__v4.S.job.state === 'cancelled'", 240, 1.0)
            check("build cancelled", ok, ev("window.__v4.S.job && window.__v4.S.job.state"))
            check("cancelled scene shows no 3D result", wait("window.__v4.S.scene && window.__v4.S.scene.status === 'cancelled' && !window.__v4.viewer.hasScene", 30))
            pg.screenshot(path=str(out / "00_cancelled.png"))
            sid = ev("window.__v4.S.scene.id")
            check("cancelled scene deleted", pg.request.delete(f"{api}/api/v4/scenes/{sid}").ok)
            ev("document.querySelector('[data-tool=new]').click()")

        check("upload creates a scene", upload())
        check("photo check shown (heuristic label)", wait("document.getElementById('capture').textContent.includes('heuristic')", 10))
        pg.screenshot(path=str(out / "01_uploaded.png"))
        t0 = time.time()
        pg.click("#build")
        check("build starts", wait("!!window.__v4.S.job", 30))
        pg.screenshot(path=str(out / "02_building.png"))
        done = wait("window.__v4.S.scene && window.__v4.S.scene.status === 'ready' && window.__v4.viewer.hasScene", 900, 2.0)
        check("build completes and the scene loads", done, f"{time.time() - t0:.0f} s")
        if not done:
            pg.screenshot(path=str(out / "XX_failed.png"))
        else:
            time.sleep(3)
            st = ev("({n: window.__v4.S.ply.count, cams: window.__v4.S.cams.length, fps: window.__v4.viewer.fps, cls: document.getElementById('view-class').textContent, coord: document.getElementById('scene-coord').textContent})")
            check("Gaussians loaded", st["n"] > 0, st["n"])
            check("one source camera", st["cams"] == 1, st["cams"])
            check("coordinate system labelled metric estimate", "METRIC ESTIMATE" in st["coord"].upper(), st["coord"])
            check("source view labelled", "SOURCE" in st["cls"], st["cls"])
            check("interactive frame rate", st["fps"] >= 20, f"{st['fps']} fps")
            pg.screenshot(path=str(out / "03_ready.png"))
            ev("window.__v4.animateTo({...window.__v4.IDENTITY, pivot_z: window.__v4.S.pivot, tx: 0.08, orbit_az: 8}, 300)")
            time.sleep(1.5)
            cls = ev("document.getElementById('view-class').textContent")
            check("moved view is not labelled source", "SOURCE" not in cls, cls)
            pg.screenshot(path=str(out / "04_moved.png"))
            ev("window.__v4.inspectPhoto(window.__v4.S.scene.reference)")
            check("inspect the source photo", wait("!document.getElementById('inspect').hidden && document.getElementById('inspect-img').naturalWidth > 0", 10))
            pg.click("#inspect-close")
            downloads = []
            pg.on("download", lambda d: downloads.append(d))
            ev("window.__v4.exportView()")
            ok = wait("document.body.textContent.includes('Full-resolution render')", 300, 1.0)
            time.sleep(1)
            names = [d.suggested_filename for d in downloads]
            for d in downloads:
                d.save_as(str(out / d.suggested_filename))
            check("export: browser PNG + camera JSON + full-resolution render", ok and any("full" in x for x in names) and any(x.endswith(".json") for x in names), names)
        sid = ev("window.__v4.S.scene && window.__v4.S.scene.id")
        if sid:
            check("scene deleted (photo removed)", pg.request.delete(f"{api}/api/v4/scenes/{sid}").ok)
        errs = [entry for entry in logs if entry.startswith("PAGEERROR") or entry.startswith("error")]
        check("no page errors", not errs, errs[:3])
        b.close()
    fails = sum(1 for _, ok, _ in checks if not ok)
    summary = {"checks": len(checks), "failed": fails, "results": [{"check": n, "ok": ok, "detail": d} for n, ok, d in checks]}
    (out / "e2e_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"checks": len(checks), "failed": fails}))
    return fails


if __name__ == "__main__":
    raise SystemExit(main())
