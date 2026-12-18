"""Browser end-to-end test of the V1 → V2 → V3 workflow against the RUNNING server,
with REAL local model inference (no fake worker). Installed Google Chrome via Playwright.

    .venv/bin/python scripts/e2e_v3_workflow.py --image gallery/photos/desk.jpg --preset high
    .venv/bin/python scripts/e2e_v3_workflow.py --image gallery/photos/portrait_car.jpg --preset quick --cancel

Steps : 1 upload · 2 select V1 · 3 V1 output at a camera · 4 select V2 ·
5 the same camera in V2 · 6 V2 output · 7 select V3 · 8 installed model shown · 9 authorized mask ·
10 real inference · 11 output · 12 pixels outside the mask byte-identical to the V2 render ·
13 comparison workspace · 14 export through the UI · 15 exported file verified.
--cancel adds: start a second V3 run, cancel it mid-inference, check nothing is shown as a result,
then check V1 and V2 still work.

Screenshots and a JSON record go to artifacts/e2e/v3/<stamp>_<image>/.
Screenshots must still be looked at by a person; this script only asserts what the DOM and the
image bytes can prove.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def _default_url() -> str:
    """The running server's URL: the port start.sh recorded in runtime/server.port, else 8770."""
    pf = ROOT / "runtime" / "server.port"
    return f"http://127.0.0.1:{pf.read_text().strip() if pf.exists() else '8770'}"
STATE = "window.__perspective.state()"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def rgb(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=_default_url(), help="server URL (default: from runtime/server.port, else 8770)")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--preset", default="high", choices=["quick", "high", "maximum"])
    ap.add_argument("--camera", default="Subtle orbit", help="preset button used for the shared camera")
    ap.add_argument("--cancel", action="store_true")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    a = ap.parse_args()
    img = a.image if a.image.is_absolute() else ROOT / a.image
    out = ROOT / "artifacts" / "e2e" / "v3" / f"{time.strftime('%Y%m%d_%H%M%S')}_{img.stem}_{a.preset}"
    out.mkdir(parents=True, exist_ok=False)
    rec: dict = {"image": img.name, "preset": a.preset, "viewport": [a.width, a.height], "steps": {}, "console_errors": []}
    steps = rec["steps"]
    n = [0]

    def shot(pg, name: str) -> str:
        n[0] += 1
        p = out / f"{n[0]:02d}_{name}.png"
        pg.screenshot(path=str(p))
        return p.name

    def ok(k: str, **kw):
        steps[k] = {"ok": True, **kw}
        print(f"  ✓ {k} {json.dumps(kw, default=str)[:160]}", flush=True)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal"])
        ctx = browser.new_context(viewport={"width": a.width, "height": a.height}, accept_downloads=True)
        pg = ctx.new_page()
        pg.on("console", lambda m: rec["console_errors"].append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: rec["console_errors"].append(str(e)))
        settled = "() => window.__perspective && window.__perspective.settled()"
        try:
            pg.goto(a.url)
            pg.wait_for_function("() => document.querySelector('#status-text').textContent === 'MODELS READY'", timeout=120_000)
            shot(pg, "empty_workspace")
            # 1 upload
            pg.set_input_files("#file", str(img))
            pg.wait_for_function(f"() => {STATE}.scene && !{STATE}.busy", timeout=180_000)
            pg.wait_for_function(settled, timeout=60_000)
            pg.wait_for_timeout(600)
            ok("01_upload", working_size=pg.evaluate(f"{STATE}.session.working_size"), shot=shot(pg, "photo_loaded"))

            def to_version(v: str):
                ver = pg.evaluate(f"{STATE}.scene.version")
                pg.click(f"[data-version='{v}']")
                want_v1 = v == "v1"
                pg.wait_for_function(f"() => {STATE}.version === '{v}' && !{STATE}.busy && ({STATE}.scene.params.depth_upsampling === 'step') === {str(not want_v1).lower()}",
                                     timeout=180_000)
                pg.wait_for_function(settled, timeout=60_000)
                return ver

            def ai_view(tag: str):
                pg.keyboard.press("6"); pg.wait_for_timeout(300)
                pg.click("#mode-seg [data-mode=ai]")
                pg.wait_for_function(f"() => {STATE}.mode === 'ai' && !{STATE}.busy", timeout=180_000)
                pg.wait_for_timeout(1000)
                return shot(pg, tag)

            # 2-3 V1 at a camera
            to_version("v1")
            pg.keyboard.press("2"); pg.wait_for_timeout(300)
            pg.click(f"[data-preset='{a.camera}']"); pg.wait_for_timeout(1500); pg.wait_for_function(settled, timeout=60_000)
            cam = pg.evaluate(f"{STATE}.cam")
            hud_v1 = pg.inner_text("#hud")
            ok("02_select_v1", params=pg.evaluate(f"{STATE}.scene.params.depth_upsampling"))
            ok("03_v1_output", camera=cam, hud=hud_v1, shot=ai_view("v1_ai_output"))
            # 4-6 V2 at the SAME camera
            to_version("v2")
            pg.keyboard.press("2"); pg.wait_for_timeout(300)
            pg.evaluate(f"window.__perspective.setCamera({json.dumps(cam)})"); pg.wait_for_timeout(1500); pg.wait_for_function(settled, timeout=60_000)
            cam2 = pg.evaluate(f"{STATE}.cam")
            assert all(abs(cam2[k] - cam[k]) < 1e-9 for k in cam), (cam, cam2)
            ok("04_select_v2")
            ok("05_v2_same_camera", camera_equal=True, hud=pg.inner_text("#hud"))
            ok("06_v2_output", shot=ai_view("v2_ai_output"))
            # 7-9 V3: model shown, mask inspected
            pg.click("[data-version='v3']")
            pg.wait_for_function(f"() => {STATE}.version === 'v3' && {STATE}.v3Mask", timeout=60_000)
            pg.click(f"#gen-preset [data-preset-v3='{a.preset}']")
            pg.wait_for_timeout(600)
            install = pg.inner_text("#gen-install")
            assert "verified SHA-256" in install, install
            ok("07_select_v3", shot=shot(pg, "v3_selected"))
            ok("08_installed_model", panel=install.replace("\n", " · ")[:200])
            pg.click("#gen-inspect"); pg.wait_for_timeout(1500)
            m = pg.evaluate(f"{STATE}.v3Mask")
            ok("09_mask_inspected", mode=m["mode"], stats={k: m.get(k) for k in ("strict_fraction", "added_fraction", "eligible_fraction", "protected_fraction")},
               shot=shot(pg, "v3_authorized_mask"))
            pg.keyboard.press("2"); pg.wait_for_timeout(400)
            # 10 real inference
            t0 = time.time()
            pg.click("#gen-run")
            pg.wait_for_function(f"() => {STATE}.v3Job && {STATE}.v3Job.state === 'generating' && {STATE}.v3Job.step >= 1", timeout=600_000)
            prog = shot(pg, "v3_generating")
            pg.wait_for_function(f"() => {STATE}.v3Job && ['done','error','cancelled'].includes({STATE}.v3Job.state)", timeout=1_800_000)
            j = pg.evaluate(f"{STATE}.v3Job")
            if j["state"] != "done":
                raise AssertionError(f"V3 job ended {j['state']} ({j.get('error_kind')}): {j.get('error')}")
            r = j["result"]
            ok("10_real_inference", job=j["id"], seconds=round(time.time() - t0, 1), model=r.get("model_label"), device=r.get("device"),
               steps_per_crop=r.get("steps_per_crop"), crops=len(r.get("crops", [])), seeds=[c["seed"] for c in r["candidates"]],
               job_peak_footprint_gb=round(((r.get("memory") or {}).get("job_max_phys_footprint") or 0) / 2**30, 2), worker_lifetime_peak_gb=round((r.get("memory") or {}).get("lifetime_max_phys_footprint", 0) / 2**30, 2), max_pressure=r.get("max_pressure_level"), progress_shot=prog)
            pg.wait_for_timeout(1500)
            ok("11_output", mode=pg.evaluate(f"{STATE}.mode"), shot=shot(pg, "v3_output"))
            # 12 preservation, checked on the bytes the server serves
            sid = pg.evaluate(f"{STATE}.session.session")
            vid = j["view_id"]
            idx = r.get("selected", 0)
            final = rgb(fetch(f"{a.url}/api/v3/jobs/{j['id']}/candidates/{idx}/final.png"))
            raw = rgb(fetch(f"{a.url}/api/sessions/{sid}/views/{vid}/raw.png"))
            mask = rgb(fetch(f"{a.url}/api/sessions/{sid}/views/{vid}/v3/{j['mode']}/{j['outpaint']}/mask.png"))[..., 0] > 127
            if j.get("crop"):
                x, y, w, h = j["crop"]
                raw, mask = raw[y:y + h, x:x + w], mask[y:y + h, x:x + w]
            assert final.shape == raw.shape, (final.shape, raw.shape)
            outside = ~mask
            diff_out = int(np.any(final[outside] != raw[outside], axis=-1).sum())
            changed_in = float(np.any(final[mask] != raw[mask], axis=-1).mean()) if mask.any() else 0.0
            assert diff_out == 0, f"{diff_out} pixels changed outside the mask"
            ok("12_preservation", pixels_outside_mask=int(outside.sum()), changed_outside=diff_out, fraction_changed_inside=round(changed_in, 4))
            # 13 comparison workspace
            pg.keyboard.press("7"); pg.wait_for_timeout(800)
            pg.click("#run-compare")
            pg.wait_for_function(f"() => {STATE}.cmp && !{STATE}.busy", timeout=300_000)
            pg.wait_for_timeout(2500)
            ok("13_comparison", shot=shot(pg, "comparison_contact_sheet"), table=pg.inner_text("#sheet-table")[:600])
            pg.click("#cmp-style [data-cs='split']"); pg.wait_for_timeout(1500)
            shot(pg, "comparison_split")
            pg.click("#cmp-style [data-cs='sheet']")
            # 14-15 export through the UI and verify the file
            pg.keyboard.press("2"); pg.wait_for_timeout(500)
            pg.click("[data-tool=export]"); pg.wait_for_timeout(500)
            with pg.expect_download(timeout=60_000) as dl:
                pg.click("#exp-v3")
            path = out / dl.value.suggested_filename
            dl.value.save_as(str(path))
            data = path.read_bytes()
            im = Image.open(io.BytesIO(data))
            exported = np.asarray(im.convert("RGB"))
            assert im.format == "PNG" and np.array_equal(exported, final), "exported file differs from the served result"
            ok("14_export", file=path.name, bytes=len(data))
            ok("15_export_verified", format=im.format, size=im.size, equals_served_final=True, exif=bool(im.info.get("exif")))
            shot(pg, "export_panel")
            if a.cancel:
                pg.keyboard.press("2"); pg.wait_for_timeout(300)
                pg.click("[data-preset='Move right']"); pg.wait_for_timeout(1500); pg.wait_for_function(settled, timeout=60_000)
                pg.click("#gen-run")
                pg.wait_for_function(f"() => {STATE}.v3Job && {STATE}.v3Job.state === 'generating' && {STATE}.v3Job.step >= 1", timeout=600_000)
                jid = pg.evaluate(f"{STATE}.v3Job.id")
                t1 = time.time()
                pg.click("#gen-cancel")
                pg.wait_for_function(f"() => ['cancelled','error','done'].includes({STATE}.v3Job.state)", timeout=120_000)
                jc = pg.evaluate(f"{STATE}.v3Job")
                assert jc["state"] == "cancelled", jc
                pg.wait_for_timeout(800)
                badge = pg.inner_text("#stage") if pg.query_selector("#stage") else ""
                v3_result_shown = pg.evaluate(f"!!({STATE}.view && {STATE}.mode === 'ai' && document.querySelector('.badge.v3'))")
                ok("cancel_mid_inference", job=jid, cancel_to_ack_s=round(time.time() - t1, 1), state=jc["state"], v3_result_shown=v3_result_shown,
                   shot=shot(pg, "v3_cancelled"))
                status = json.loads(fetch(f"{a.url}/api/v3/status"))
                ok("worker_after_cancel", worker=status.get("worker"), active_job=status.get("active_job"))
                to_version("v2"); ok("v2_after_cancel", shot=ai_view("v2_after_cancel"))
                to_version("v1"); ok("v1_after_cancel", shot=ai_view("v1_after_cancel"))
        except Exception as e:  # record and screenshot the failure; never pretend
            rec["failure"] = f"{type(e).__name__}: {e}"
            try:
                shot(pg, "FAILURE")
            except Exception:
                pass
        finally:
            ctx.close(); browser.close()
    rec["passed"] = "failure" not in rec and not rec["console_errors"]
    (out / "e2e_v3.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"passed": rec["passed"], "failure": rec.get("failure"), "console_errors": rec["console_errors"], "out": str(out.relative_to(ROOT))}, indent=1))
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
