"""Browser end-to-end test against the RUNNING server (./scripts/start.sh), using the installed
Google Chrome via Playwright (channel="chrome"; no browser download).

Checks: page loads with no console errors; gallery photo -> depth -> live WebGL view; the
WebGL preview matches the Python reference renderer (validity IoU + colour MAE); AI repair
from the UI; every tab renders; a portrait-aspect photo; a real file upload; preview FPS.
Screenshots go to artifacts/screenshots/e2e/, measurements to artifacts/test_runs/e2e.json.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SHOTS = ROOT / "artifacts" / "screenshots" / "e2e"
REPORT = ROOT / "artifacts" / "test_runs" / "e2e.json"


def base_url() -> str:
    pf = ROOT / "runtime" / "server.port"
    port = pf.read_text().strip() if pf.exists() else "8770"
    url = f"http://127.0.0.1:{port}"
    try:
        urllib.request.urlopen(url + "/api/health", timeout=3)
    except Exception:
        pytest.skip("server not running — start it with ./scripts/start.sh")
    return url


def png_from_data_url(u: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGBA"))


def fetch_png(url: str) -> np.ndarray:
    with urllib.request.urlopen(url, timeout=60) as r:
        return np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB"))


@pytest.fixture(scope="module")
def page():
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu"])
        ctx = browser.new_context(viewport={"width": 1600, "height": 960}, device_scale_factor=1)
        pg = ctx.new_page()
        pg.console_errors = []
        pg.on("console", lambda m: m.type == "error" and pg.console_errors.append(m.text))
        pg.on("pageerror", lambda e: pg.console_errors.append(str(e)))
        yield pg
        ctx.close()
        browser.close()


def wait_settled(pg, timeout=60):
    pg.wait_for_function("() => window.__perspective && window.__perspective.settled()", timeout=timeout * 1000)


def load_gallery(pg, item_id: str):
    pg.click("[data-tool=gallery]")
    pg.wait_for_selector("#gallery-grid button")
    pg.click(f"#gallery-grid button:has(img[src$='{item_id}.jpg'])")
    pg.wait_for_function("() => window.__perspective.state().scene && !window.__perspective.state().busy", timeout=120_000)
    wait_settled(pg)


def test_end_to_end(page):
    url = base_url()
    results: dict = {"url": url, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    pg = page
    pg.goto(url)
    pg.wait_for_function("() => document.querySelector('#status-text').textContent === 'MODELS READY'", timeout=120_000)
    results["webgl_renderer"] = pg.evaluate("""() => { const gl = document.createElement('canvas').getContext('webgl2');
        const ext = gl && gl.getExtension('WEBGL_debug_renderer_info'); return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown'; }""")
    pg.screenshot(path=str(SHOTS / "01_empty.png"))

    # --- landscape photo from the gallery
    load_gallery(pg, "desk")
    assert pg.evaluate("window.__perspective.state().tab") == "perspective"
    pg.screenshot(path=str(SHOTS / "02_perspective_identity.png"))
    st = pg.evaluate("window.__perspective.state()")
    results["desk_identity_check"] = st["scene"]["identity_check"]

    # --- move the camera, compare WebGL preview with the Python reference render
    cam = {"tx": 0.05, "orbit_az": 3.0}
    pg.evaluate(f"window.__perspective.setCamera({json.dumps(cam)})")
    wait_settled(pg)
    st = pg.evaluate("window.__perspective.state()")
    v = st["view"]
    w, h = v["stats"]["size"]
    snap = png_from_data_url(pg.evaluate(f"window.__perspective.snapshot({json.dumps(cam)}, {w}, {h}, 'validity')"))
    sid = st["session"]["session"]
    py_raw = fetch_png(f"{url}/api/sessions/{sid}/views/{v['view_id']}/raw.png")
    py_valid = fetch_png(f"{url}/api/sessions/{sid}/views/{v['view_id']}/valid.png")[..., 0] > 127
    gl_valid = snap[..., 3] > 127
    inter = (gl_valid & py_valid).sum()
    union = (gl_valid | py_valid).sum()
    # colour compared away from validity boundaries (1 px erosion of the common set)
    import cv2
    both = cv2.erode((gl_valid & py_valid).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    mae = float(np.abs(snap[..., :3].astype(float) - py_raw.astype(float))[both].mean())
    results["webgl_vs_python"] = {"size": [w, h], "validity_iou": round(inter / union, 4), "colour_mae_on_common_valid": round(mae, 3),
                                  "gl_valid_fraction": round(float(gl_valid.mean()), 4), "py_valid_fraction": round(float(py_valid.mean()), 4)}
    Image.fromarray(snap).save(SHOTS / "webgl_snapshot_validity.png")
    assert inter / union > 0.97, results["webgl_vs_python"]
    assert mae < 6.0, results["webgl_vs_python"]
    pg.screenshot(path=str(SHOTS / "03_perspective_moved.png"))
    pg.keyboard.press("m")
    pg.wait_for_timeout(200)
    pg.screenshot(path=str(SHOTS / "04_perspective_missing_overlay.png"))
    pg.keyboard.press("m")

    # --- every tab
    for key, name in [("1", "original"), ("3", "depth"), ("4", "geometry"), ("5", "mask")]:
        pg.keyboard.press(key)
        pg.wait_for_timeout(700)
        pg.screenshot(path=str(SHOTS / f"05_tab_{name}.png"))
        assert pg.evaluate("window.__perspective.state().tab") == name

    # --- quick repair, then AI repair from the UI
    pg.keyboard.press("6")
    pg.click("#mode-seg [data-mode=quick]")
    pg.wait_for_timeout(700)
    pg.screenshot(path=str(SHOTS / "06_reconstructed_quick.png"))
    t = time.time()
    pg.keyboard.press("a")
    pg.wait_for_function("() => window.__perspective.state().mode === 'ai' && !window.__perspective.state().busy", timeout=120_000)
    results["ui_ai_seconds"] = round(time.time() - t, 2)
    pg.wait_for_timeout(800)
    pg.screenshot(path=str(SHOTS / "07_reconstructed_ai.png"))
    pg.keyboard.press("7")
    pg.wait_for_timeout(800)
    pg.screenshot(path=str(SHOTS / "08_compare.png"))

    # --- preset + lab FPS
    pg.keyboard.press("2")
    pg.click("[data-preset='Subtle orbit']")
    pg.wait_for_timeout(1200)
    pg.keyboard.press("l")
    pg.wait_for_timeout(3500)
    results["preview_fps_headless"] = pg.evaluate("window.__perspective.state().fps")
    pg.screenshot(path=str(SHOTS / "09_lab_open.png"))
    pg.keyboard.press("l")
    pg.keyboard.press("r")
    pg.wait_for_timeout(400)
    pg.screenshot(path=str(SHOTS / "10_recording_mode.png"))
    pg.keyboard.press("Escape")

    # --- portrait aspect ratio
    load_gallery(pg, "portrait_car")
    pg.evaluate("window.__perspective.setCamera({tx: -0.04})")
    wait_settled(pg)
    pg.screenshot(path=str(SHOTS / "11_portrait_aspect.png"))
    results["portrait_view"] = pg.evaluate("window.__perspective.state().view.stats")

    # --- real upload through the file input
    pg.set_input_files("#file", str(ROOT / "tests" / "fixtures" / "synthetic" / "disc_layers" / "source.png"))
    pg.wait_for_function("() => window.__perspective.state().scene && window.__perspective.state().session.name === 'source.png' && !window.__perspective.state().busy", timeout=120_000)
    wait_settled(pg)
    pg.evaluate("window.__perspective.setCamera({tx: 0.07})")
    wait_settled(pg)
    pg.screenshot(path=str(SHOTS / "12_upload_synthetic.png"))

    # --- invalid upload shows a sanitised error, app survives
    bad = ROOT / "runtime" / "not_an_image.jpg"
    bad.write_bytes(b"definitely not a jpeg")
    pg.set_input_files("#file", str(bad))
    pg.wait_for_selector("#toast.error", timeout=20_000)
    results["bad_upload_toast"] = pg.inner_text("#toast")
    bad.unlink()

    results["console_errors"] = pg.console_errors
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    # the deliberate bad upload logs a 415 resource error; anything else is a failure
    unexpected = [e for e in pg.console_errors if "415" not in e]
    assert not unexpected, unexpected
