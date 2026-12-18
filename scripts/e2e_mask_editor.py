"""Browser end-to-end test of the V3.1 MASK EDITOR (real app, real mouse events, real server).

    .venv/bin/python scripts/e2e_mask_editor.py --image gallery/photos/desk.jpg [--camera '{"orbit_az":-8}'] [--generate]

What is checked (each check is recorded in result.json; failures are listed, never hidden):
  * strokes painted with REAL pointer events at known target-image pixels land at exactly those pixels
    in the server's final mask (difference to the automatic mask = the brush capsule, +-1 px), at FIT and 4x zoom
  * the editor's live pixel count equals the server's count for the uploaded edit (verify = ok)
  * protect removes only valid authorized pixels; undo / redo restore the previous counts
  * the REGION box is stored in target-image pixels
  * with --generate: a real QUICK job (SD 1.5, local) with the edit; outside the final mask the output is
    byte-identical to the render, and the job records the edit id
Screenshots go to artifacts/e2e/mask_editor/<stamp>_<image>/ and must be looked at.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def _default_url() -> str:
    """The running server's URL: the port start.sh recorded in runtime/server.port, else 8770."""
    pf = ROOT / "runtime" / "server.port"
    return f"http://127.0.0.1:{pf.read_text().strip() if pf.exists() else '8770'}"
ST = "window.__perspective.state()"
MED = "window.__perspective.med()"


def capsule(w: int, h: int, a: tuple[float, float], b: tuple[float, float], r: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    px, py = xx + 0.5, yy + 0.5
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = np.clip(((px - a[0]) * dx + (py - a[1]) * dy) / L2, 0, 1) if L2 > 0 else np.zeros_like(px)
    qx, qy = a[0] + t * dx - px, a[1] + t * dy - py
    return qx * qx + qy * qy <= r * r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=_default_url(), help="server URL (default: from runtime/server.port, else 8770)")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--camera", default='{"orbit_az": -8, "orbit_el": -3}')
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--generate", action="store_true", help="also run a real QUICK job with the edit (~1 min)")
    a = ap.parse_args()
    img = a.image if a.image.is_absolute() else ROOT / a.image
    out = ROOT / "artifacts" / "e2e" / "mask_editor" / f"{time.strftime('%Y%m%d_%H%M%S')}_{img.stem}"
    out.mkdir(parents=True)
    from playwright.sync_api import sync_playwright

    checks: list[dict] = []
    errors: list[str] = []

    def check(name: str, ok: bool, **info) -> None:
        checks.append({"check": name, "ok": bool(ok), **info})
        print(("PASS " if ok else "FAIL ") + name, json.dumps(info, default=str)[:300])

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal"])
        pg = browser.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=2).new_page()
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))

        def shot(name: str) -> None:
            pg.wait_for_timeout(500)
            pg.screenshot(path=str(out / f"{name}.png"))

        def png(url: str) -> np.ndarray:
            r = pg.request.get(a.url + url)
            assert r.ok, (url, r.status, r.text()[:200])
            return np.asarray(Image.open(io.BytesIO(r.body())).convert("RGB"))

        def med() -> dict:
            return pg.evaluate(MED)

        def wait_verified(t: float = 30) -> dict:
            pg.wait_for_timeout(450)   # the editor debounces its server check by 350 ms
            pg.wait_for_function(f"() => {{ const m = {MED}; return m.rev === m.uploadedRev && ['ok','bad','error'].includes(m.verify); }}",
                                 timeout=t * 1000)
            return med()

        def stroke(pts: list[tuple[float, float]]) -> None:
            cl = [pg.evaluate(f"window.__perspective.medToClient({x}, {y})") for x, y in pts]
            pg.mouse.move(*cl[0])
            pg.mouse.down()
            for c in cl[1:]:
                pg.mouse.move(*c, steps=12)
            pg.mouse.up()

        pg.goto(a.url)
        pg.wait_for_function("() => document.querySelector('#status-text').textContent === 'MODELS READY'", timeout=180_000)
        pg.set_input_files("#file", str(img))
        pg.wait_for_function(f"() => {ST}.scene && !{ST}.busy", timeout=240_000)
        pg.evaluate(f"window.__perspective.setCamera({a.camera})")
        pg.wait_for_function("() => window.__perspective.settled()", timeout=60_000)
        pg.click("[data-version='v3']")
        pg.wait_for_function(f"() => {ST}.v3Mask", timeout=60_000)
        s = pg.evaluate(ST)
        sid, vid = s["session"]["session"], s["view"]["view_id"]
        w, h = s["view"]["stats"]["size"]
        pg.click("#med-open")
        pg.wait_for_function(f"() => {MED}.ready", timeout=60_000)
        shot("01_editor_open")
        auto = png(f"/api/sessions/{sid}/views/{vid}/v3/strict/preserve/mask.png")[..., 0] > 127
        cats = png(f"/api/sessions/{sid}/views/{vid}/v3/strict/preserve/auto.png")[..., 0]
        m0 = med()
        check("editor matches the view size", (m0["w"], m0["h"]) == (w, h), editor=[m0["w"], m0["h"]], view=[w, h])
        check("automatic count matches server", m0["counts"]["final"] == int(auto.sum()), editor=m0["counts"]["final"], server=int(auto.sum()))

        # ---- 1. REPAIR stroke at FIT: find a horizontal run of KEPT pixels to paint over
        kept = ~auto & (cats == 0)
        size = 30
        pg.fill("#med-size", str(size)); pg.dispatch_event("#med-size", "input")
        best = None
        for y in range(h // 4, 3 * h // 4, 7):
            row = kept[max(0, y - 20):y + 20].all(0)
            xs = np.nonzero(row)[0]
            if len(xs) > 140:
                best = (y, xs)
                break
        assert best is not None, "no kept area large enough for the test stroke"
        y, xs = best
        A, B = (float(xs[20]) + 0.3, float(y) + 0.6), (float(xs[20] + 90) + 0.3, float(y) + 0.6)
        pg.click("[data-tool-med='repair']")
        stroke([A, B])
        m1 = wait_verified()
        shot("02_repair_stroke")
        final = png(f"/api/sessions/{sid}/views/{vid}/v3/strict/preserve/mask.png?edit={m1['uploaded']}")[..., 0] > 127
        added = final & ~auto
        exp = capsule(w, h, A, B, size / 2) & ~auto
        inner = capsule(w, h, A, B, size / 2 - 1.5) & ~auto
        outer = capsule(w, h, A, B, size / 2 + 1.5)
        check("repair stroke lands at the painted target pixels (FIT)", not (inner & ~added).any() and not (added & ~outer).any(),
              added=int(added.sum()), expected=int(exp.sum()), missing_inner=int((inner & ~added).sum()), stray=int((added & ~outer).sum()))
        check("editor count == server count after repair", m1["verify"] == "ok", msg=m1["verifyMsg"])

        # ---- 2. the same at 4x zoom, elsewhere in the kept area
        pg.click("[data-mz='4']")
        pg.wait_for_timeout(300)
        # pan so the target is on screen: zoom keeps the centre; pick a point near the frame centre that is kept
        cy, cx = h // 2, w // 2
        cand = np.argwhere(kept & ~added)
        d = np.abs(cand[:, 0] - cy) + np.abs(cand[:, 1] - cx)
        ty, tx = cand[np.argmin(d)]
        C, D = (float(tx) + 0.5, float(ty) + 0.5), (float(tx) + 6.5, float(ty) + 4.5)
        pg.fill("#med-size", "6"); pg.dispatch_event("#med-size", "input")
        stroke([C, D])
        m2 = wait_verified()
        shot("03_zoom4_stroke")
        final2 = png(f"/api/sessions/{sid}/views/{vid}/v3/strict/preserve/mask.png?edit={m2['uploaded']}")[..., 0] > 127
        add2 = final2 & ~final
        inner2 = capsule(w, h, C, D, 3 - 1.0) & ~auto & ~final
        outer2 = capsule(w, h, C, D, 3 + 1.0)
        check("4x-zoom stroke lands at the painted target pixels", not (inner2 & ~add2).any() and not (add2 & ~outer2).any(),
              added=int(add2.sum()), missing_inner=int((inner2 & ~add2).sum()), stray=int((add2 & ~outer2).sum()), at=[int(tx), int(ty)])
        pg.click("[data-mz='1']")

        # ---- 3. undo / redo
        before = m2["counts"]["final"]
        pg.click("#med-undo")
        mu = wait_verified()
        check("undo restores the previous count", mu["counts"]["final"] == m1["counts"]["final"] and mu["verify"] == "ok", undo=mu["counts"]["final"], prev=m1["counts"]["final"])
        pg.click("#med-redo")
        mr = wait_verified()
        check("redo re-applies", mr["counts"]["final"] == before and mr["verify"] == "ok", redo=mr["counts"]["final"], expected=before)

        # ---- 4. PROTECT over automatic pixels: valid ones (seam/boundary) leave the mask, unsupported ones cannot
        ys, xs2 = np.nonzero(auto & np.isin(cats, [4, 5]))
        if len(ys):
            P = (float(xs2[len(xs2) // 2]) + 0.5, float(ys[len(ys) // 2]) + 0.5)
            pg.click("[data-tool-med='protect']")
            pg.fill("#med-size", "24"); pg.dispatch_event("#med-size", "input")
            stroke([P, (P[0] + 3, P[1] + 3)])
            mp = wait_verified()
            shot("04_protect")
            check("protect removes valid authorized pixels, editor == server", mp["counts"]["protect"] > 0 and mp["verify"] == "ok",
                  protect=mp["counts"]["protect"], ignored=mp["counts"]["protectIgnored"], msg=mp["verifyMsg"])
        else:
            check("protect test skipped: no valid authorized pixels in STRICT for this view", True)

        # ---- 5. REGION box in target-image pixels
        pg.click("[data-tool-med='region']")
        R0, R1 = (w * 0.30, h * 0.35), (w * 0.62, h * 0.70)
        stroke([R0, R1])
        pg.wait_for_timeout(200)
        roi = med()["roi"]
        expr = [round(R0[0]), round(R0[1]), round(R1[0]) - round(R0[0]), round(R1[1]) - round(R0[1])]
        check("region stored in target-image pixels", roi is not None and all(abs(u - v) <= 1 for u, v in zip(roi, expr)), roi=roi, expected=expr)
        pg.check("#med-roi-only")
        shot("05_region")

        # ---- 6. diagnostics + reliability background
        pg.click("#med-rel-box summary")
        pg.wait_for_function("() => document.querySelectorAll('#med-rel .rl').length === 5", timeout=60_000)
        pg.check("#med-rel-show")
        pg.wait_for_timeout(1200)
        shot("06_reliability")
        pg.uncheck("#med-rel-show")
        pg.wait_for_timeout(600)

        # ---- 7. optional: real QUICK job with the edit
        if a.generate:
            pg.uncheck("#med-roi-only")
            pg.click("#med-roi-clear")
            pg.click("[data-preset-v3='quick']")
            pg.wait_for_timeout(500)
            mfin = wait_verified()
            pg.click("#gen-run")
            pg.wait_for_function(f"() => {ST}.v3Job && ['done','error','cancelled'].includes({ST}.v3Job.state)", timeout=900_000)
            j = pg.evaluate(f"{ST}.v3Job")
            check("QUICK job finished", j["state"] == "done", state=j["state"], error=j.get("error"))
            if j["state"] == "done":
                fm = png(f"/api/sessions/{sid}/views/{vid}/v3/strict/preserve/mask.png?edit={mfin['uploaded']}")[..., 0] > 127
                raw = png(f"/api/sessions/{sid}/views/{vid}/raw.png")
                res = png(f"/api/v3/jobs/{j['id']}/candidates/0/final.png")
                check("job used the edit", j["edit"] == mfin["uploaded"], job_edit=j["edit"], editor=mfin["uploaded"])
                check("outside the edited mask: byte-identical to the render", np.array_equal(res[~fm], raw[~fm]),
                      changed_outside=int((res != raw).any(-1)[~fm].sum()))
                check("the repair stroke was regenerated", (res != raw).any(-1)[added].mean() > 0.5,
                      changed_fraction_in_stroke=float((res != raw).any(-1)[added].mean()))
                pg.click("[data-tab='reconstructed']")
                shot("07_v3_result")
                pg.click("[data-tab='mask']")
                shot("08_editor_after_job")

        browser.close()

    rec = {"image": img.name, "camera": json.loads(a.camera), "checks": checks, "console_errors": errors,
           "passed": sum(c["ok"] for c in checks), "failed": sum(not c["ok"] for c in checks)}
    (out / "result.json").write_text(json.dumps(rec, indent=2, default=str))
    print(f"{rec['passed']} passed, {rec['failed']} failed, {len(errors)} console errors -> {out}")
    return 0 if rec["failed"] == 0 and not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
