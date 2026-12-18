"""V3 API integration: real app, real depth + render + masks + compare (LaMa), and the job flow
against a PROTOCOL DOUBLE of the worker (tests/unit/test_v3_masks.FAKE). The double paints masked
pixels magenta; it exists to test bookkeeping (binding, stale detection, preservation, errors) and is
never reported as model integration. The real model is exercised by tests/v3 (-m model) and
scripts/v3_smoke.py."""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from tests.unit.test_v3_masks import FAKE


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from backend.v3 import jobs as J
    d = tmp_path_factory.mktemp("v3")
    fake = d / "fake_worker.py"
    fake.write_text(FAKE)
    J.MANAGER = None
    orig = (J.V3_PYTHON, J.WORKER, J.JOBS_DIR)
    J.V3_PYTHON, J.WORKER, J.JOBS_DIR = Path(sys.executable), fake, d / "jobs"
    yield TestClient(create_app(preload=False))
    if J.MANAGER:
        J.MANAGER.stop_worker()
    J.V3_PYTHON, J.WORKER, J.JOBS_DIR = orig
    J.MANAGER = None


@pytest.fixture(scope="module")
def view(client):
    sid = client.post("/api/sessions/gallery/desk").json()["session"]
    assert client.post(f"/api/sessions/{sid}/depth").status_code == 200
    r = client.post(f"/api/sessions/{sid}/render", json={"camera": {"orbit_az": 6, "orbit_el": 2, "pivot_z": 2.0}}).json()
    return sid, r["view_id"], r


def _png(resp) -> np.ndarray:
    assert resp.status_code == 200, resp.text
    return np.asarray(Image.open(io.BytesIO(resp.content)).convert("RGB"))


def test_status_reports_installation(client):
    st = client.get("/api/v3/status").json()
    assert set(st["presets"]) >= {"quick", "high", "maximum"}
    assert "removal" in st and st["worker"] in ("stopped", "ready", "booting")
    assert st["memory"]["pressure_level"] in (0, 1, 2, 4)


def test_mask_modes_are_nested(client, view):
    sid, vid, r = view
    strict = client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "strict"}).json()
    adaptive = client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "adaptive"}).json()
    assert abs(strict["eligible_fraction"] - r["stats"]["coverage"]) < 1e-9
    assert adaptive["eligible_fraction"] >= strict["eligible_fraction"]
    assert abs(adaptive["eligible_fraction"] - strict["eligible_fraction"] - adaptive["added_fraction"]) < 1e-9
    crop = client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "strict", "outpaint": "crop"}).json()
    assert crop["out_of_frame_fraction"] == 0 and (crop["crop"] is None or crop["cropped_away_fraction"] >= 0)
    regions = _png(client.get(f"/api/sessions/{sid}/views/{vid}/v3/adaptive/preserve/regions.png"))
    assert regions.shape[:2] == tuple(reversed(r["stats"]["size"]))


def _wait(client, jid, t=30):
    t0 = time.time()
    while time.time() - t0 < t:
        j = client.get(f"/api/v3/jobs/{jid}").json()
        if j["state"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_preserves_every_unmasked_pixel(client, view):
    sid, vid, _ = view
    j = client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"preset": "quick", "mode": "adaptive", "steps": 8}).json()
    assert j["view_id"] == vid and j["state"] in ("starting", "generating", "loading")
    j = _wait(client, j["id"])
    assert j["state"] == "done" and not j["stale"]
    final = _png(client.get(f"/api/v3/jobs/{j['id']}/candidates/0/final.png"))
    raw = _png(client.get(f"/api/sessions/{sid}/views/{vid}/raw.png"))
    mask = _png(client.get(f"/api/sessions/{sid}/views/{vid}/v3/adaptive/preserve/mask.png"))[..., 0] > 127
    assert np.array_equal(final[~mask], raw[~mask])
    assert (final[mask] == (255, 0, 255)).all()  # the double's marker: exactly the authorized pixels changed


def test_prefill_preset_sends_the_v2_lama_fill(client, view):
    """Presets with init='prefill' start from the V2 LaMa reconstruction of the SAME view: the worker must
    receive it (and it must equal what /inpaint returns), never a silent substitute."""
    sid, vid, _ = view
    j = _wait(client, client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"preset": "high", "steps": 8}).json()["id"])
    assert j["state"] == "done" and j["settings"]["init"] == "prefill"
    from backend.v3 import jobs as J
    pre = np.asarray(Image.open(J.JOBS_DIR / j["id"] / "prefill.png").convert("RGB"))
    ai = _png(client.get(f"/api/sessions/{sid}/views/{vid}/ai.png"))
    assert np.array_equal(pre, ai)


def test_second_job_refused_while_running(client, view):
    sid, vid, _ = view
    a = client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"preset": "quick", "steps": 50}).json()
    b = client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"preset": "quick"})
    assert b.status_code == 409
    c = client.post(f"/api/v3/jobs/{a['id']}/cancel").json()
    assert _wait(client, c["id"])["state"] == "cancelled"
    assert client.get(f"/api/v3/jobs/{a['id']}/candidates/0/final.png").status_code == 409  # no image for a cancelled job


def test_result_becomes_stale_after_scene_rebuild(client, view):
    sid, vid, _ = view
    j = _wait(client, client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"preset": "quick", "steps": 8}).json()["id"])
    assert j["stale"] is False
    assert client.post(f"/api/sessions/{sid}/scene", json={"engine": "v2", "depth_range": 5.0}).status_code == 200
    assert client.get(f"/api/v3/jobs/{j['id']}").json()["stale"] is True


def test_bad_requests(client, view):
    sid, vid, _ = view
    assert client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"preset": "nope"}).status_code == 422
    assert client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs", json={"candidates": 9}).status_code == 422
    assert client.get("/api/v3/jobs/doesnotexist").status_code == 404


def test_compare_v1_v2_same_camera(client):
    sid = client.post("/api/sessions/gallery/desk").json()["session"]
    client.post(f"/api/sessions/{sid}/depth")
    before = client.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": 0.05}}).json()
    c = client.post(f"/api/sessions/{sid}/compare", json={"camera": {"tx": 0.05}}).json()
    assert set(c["versions"]) == {"v1", "v2"}
    assert c["versions"]["v1"]["params"]["depth_upsampling"] == "bicubic" and c["versions"]["v2"]["params"]["depth_upsampling"] == "step"
    assert c["versions"]["v1"]["preserved"] and c["versions"]["v2"]["preserved"]
    # V2 of the compare equals the live V2 view (same camera, same profile) and the live scene is untouched
    assert abs(c["versions"]["v2"]["coverage"] - before["stats"]["coverage"]) < 1e-9
    v2 = _png(client.get(f"/api/compare/{c['id']}/v2/raw.png"))
    live = _png(client.get(f"/api/sessions/{sid}/views/{before['view_id']}/raw.png"))
    assert np.array_equal(v2, live)
    after = client.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": 0.05}}).json()
    assert after["view_id"] == before["view_id"]
