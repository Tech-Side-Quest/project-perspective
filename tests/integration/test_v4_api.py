"""V4 STUDIO API: scene store, upload validation, the single-photo check, file-serving guards, cancellation
bookkeeping and (opt-in) a REAL SHARP build through the .venv-v4 worker.

A real SHARP build peaks at ~12 GB and drives a 16 GB Mac to CRITICAL memory pressure, so it only runs when
PERSPECTIVE_V4_REAL_SHARP=1 (see docs/BENCHMARKS.md)."""
import io
import os
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from backend.v4 import jobs as J

ROOT = Path(__file__).resolve().parents[2]


def _jpeg(w=640, h=480, seed=0, exif_focal=None) -> bytes:
    rng = np.random.default_rng(seed)
    a = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(a).resize((w, h), Image.NEAREST)
    b = io.BytesIO()
    kw = {}
    if exif_focal:
        ex = Image.Exif()
        ex.get_ifd(0x8769)[0x920A] = exif_focal
        kw["exif"] = ex.tobytes()
    im.save(b, "JPEG", quality=92, **kw)
    return b.getvalue()


@pytest.fixture(scope="module")
def client():
    J.MANAGER = None
    yield TestClient(create_app(preload=False))
    if J.MANAGER:
        J.MANAGER.stop_worker()
    J.MANAGER = None


def _upload(client, files, mode="single"):
    return client.post("/api/v4/scenes", data={"mode": mode}, files=[("files", (n, b, "image/jpeg")) for n, b in files])


def test_status_reports_engine(client):
    s = client.get("/api/v4/status").json()
    assert set(s) == {"single", "worker", "active_job", "memory", "total_memory_gb", "removal", "environment"}
    assert "non-commercial" in s["single"]["license"]
    assert s["worker"] == "stopped"            # nothing starts until a build is requested
    if not s["single"]["available"]:
        assert s["single"]["install"] == "./scripts/setup_v4.sh"   # missing model: the UI says how to install


def test_takes_exactly_one_photo(client):
    r = _upload(client, [("a.jpg", _jpeg()), ("b.jpg", _jpeg(seed=1))])
    assert r.status_code == 400 and "exactly one" in r.json()["detail"]


def test_only_single_mode_exists(client):
    r = _upload(client, [("a.jpg", _jpeg())], mode="multi")
    assert r.status_code == 400


def test_bad_file_gives_400_and_no_scene_left(client):
    before = {s["id"] for s in client.get("/api/v4/scenes").json()["scenes"]}
    r = _upload(client, [("x.jpg", b"junk")])
    assert r.status_code == 400 and "no readable photos" in r.json()["detail"]
    assert {s["id"] for s in client.get("/api/v4/scenes").json()["scenes"]} == before


def test_photo_check_runs_on_upload(client):
    m = _upload(client, [("a.jpg", _jpeg())]).json()
    rep = m["capture_report"]
    assert rep["note"].startswith("heuristic") and rep["usable"] == 1 and len(rep["photos"]) == 1
    assert any("EXIF focal" in w for w in rep["warnings"])      # the synthetic JPEG has no EXIF focal length
    m2 = _upload(client, [("f.jpg", _jpeg(exif_focal=4.2))]).json()
    assert not any("EXIF focal" in w for w in m2["capture_report"]["warnings"])


def test_exif_is_preserved_in_the_working_copy(client):
    m = _upload(client, [("f.jpg", _jpeg(exif_focal=4.2))]).json()
    p = J.SCENES / m["id"] / "inputs" / m["photos"][0]["name"]
    ex = Image.open(p).getexif().get_ifd(0x8769)
    assert abs(float(ex[0x920A]) - 4.2) < 1e-6
    assert m["photos"][0]["focal_mm"] is not None
    orig = list((J.SCENES / m["id"] / "inputs" / "originals").iterdir())
    assert len(orig) == 1 and orig[0].read_bytes() == _jpeg(exif_focal=4.2)   # original bytes untouched


def test_file_serving_guards(client):
    m = _upload(client, [("g.jpg", _jpeg())]).json()
    sid, name = m["id"], m["photos"][0]["name"]
    assert client.get(f"/api/v4/scenes/{sid}/file/meta.json").status_code == 404     # not whitelisted
    assert client.get(f"/api/v4/scenes/{sid}/file/scene.ply").status_code == 404     # not built yet
    assert client.get(f"/api/v4/scenes/{sid}/photo/..%2Fmeta.json").status_code == 404
    assert client.get("/api/v4/scenes/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/v4/scenes/not-a-scene").status_code == 404
    assert client.get(f"/api/v4/scenes/{sid}/photo/{name}?size=64").status_code == 200


def test_render_requires_a_built_scene(client):
    m = _upload(client, [("r.jpg", _jpeg())]).json()
    r = client.post(f"/api/v4/scenes/{m['id']}/render", json={"viewmat": np.eye(4).tolist(), "K": np.eye(3).tolist(), "size": [64, 64]})
    assert r.status_code == 409


def test_delete_removes_photos(client):
    m = _upload(client, [("d.jpg", _jpeg())]).json()
    assert (J.SCENES / m["id"]).exists()
    assert client.delete(f"/api/v4/scenes/{m['id']}").status_code == 200
    assert not (J.SCENES / m["id"]).exists()


def test_cancel_unknown_job_is_404(client):
    assert client.post("/api/v4/jobs/doesnotexist/cancel").status_code == 404


def test_cancelled_build_leaves_no_viewable_scene(client):
    """A cancel that lands while the worker is saving must not leave a 'cancelled' scene with a scene.ply."""
    m = _upload(client, [("c.jpg", _jpeg())]).json()
    (J.SCENES / m["id"] / "scene.ply").write_bytes(b"ply\n")            # what the worker had already written
    job = J.Job(id="testcancel01", scene_id=m["id"], kind="sharp", settings={})
    job.state = "cancelled"
    J.manager()._finish_scene(job)
    meta = client.get(f"/api/v4/scenes/{m['id']}").json()
    assert meta["status"] == "cancelled" and not meta["has_scene"]
    assert not (J.SCENES / m["id"] / "scene.ply").exists()


def _wait(client, jid, timeout=900):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/v4/jobs/{jid}").json()
        if j["state"] in ("done", "error", "cancelled"):
            return j
        time.sleep(1)
    raise AssertionError("job timed out")


@pytest.mark.skipif(os.environ.get("PERSPECTIVE_V4_REAL_SHARP") != "1", reason="real SHARP build peaks at ~12 GB (opt-in)")
def test_real_single_photo_build_and_render(client):
    data = (ROOT / "gallery" / "photos" / "desk.jpg").read_bytes()
    m = client.post("/api/v4/scenes", data={"mode": "single"}, files=[("files", ("desk.jpg", data, "image/jpeg"))]).json()
    job = client.post(f"/api/v4/scenes/{m['id']}/build", json={}).json()
    busy = client.post(f"/api/v4/scenes/{m['id']}/build", json={})
    assert busy.status_code == 409                                       # one job at a time, never queued silently
    j = _wait(client, job["id"])
    assert j["state"] == "done", j
    meta = client.get(f"/api/v4/scenes/{m['id']}").json()
    assert meta["result"]["gaussians"] == 1536 * 1536 // 2 and meta["coordinate_system"].startswith("metric estimate")
    cam = meta["cameras"][0]
    w, h = cam["size"]
    K = (np.array(cam["K"]) * np.array([[0.25], [0.25], [1.0]])).tolist()      # same camera at quarter size
    rj = client.post(f"/api/v4/scenes/{m['id']}/render", json={"viewmat": cam["viewmat"], "K": K, "size": [w // 4, h // 4]})
    assert rj.status_code == 200
    rj = _wait(client, rj.json()["id"], 300)
    assert rj["state"] == "done" and rj["result"]["coverage"] > 0.8, rj
