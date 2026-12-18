"""API integration tests with the REAL models (in-process app; does not touch the running server)."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config
from backend.main import create_app
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(preload=False))


@pytest.fixture(scope="module")
def session(client):
    r = client.post("/api/sessions/gallery/desk")
    assert r.status_code == 200, r.text
    sid = r.json()["session"]
    d = client.post(f"/api/sessions/{sid}/depth")
    assert d.status_code == 200, d.text
    return sid, d.json()


def test_health_and_models(client):
    h = client.get("/api/health").json()
    assert h["bind"].startswith("127.0.0.1")
    m = client.get("/api/models").json()
    sel = [x for x in m["models"] if x["selected"]]
    assert {x["role"] for x in sel} == {"depth", "inpainting"}
    assert sum(x["bytes"] for x in sel) < 200e6


def test_depth_and_identity(session):
    _, d = session
    assert d["depth"]["output"].startswith("relative inverse depth")
    ic = d["scene"]["identity_check"]
    assert ic["valid_fraction"] == 1.0 and ic["psnr_db"] > 40 and ic["ssim"] > 0.99


def test_render_inpaint_and_preservation(client, session):
    sid, _ = session
    r = client.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": 0.05}}).json()
    vid = r["view_id"]
    assert 0 < r["stats"]["coverage"] < 0.5
    a = client.post(f"/api/sessions/{sid}/views/{vid}/inpaint").json()["ai"]
    assert a["preserved_valid_pixels"] is True and a["crops"]
    again = client.post(f"/api/sessions/{sid}/views/{vid}/inpaint").json()["ai"]
    assert again["cached"] is True
    raw = np.asarray(Image.open(io.BytesIO(client.get(f"/api/sessions/{sid}/views/{vid}/raw.png").content)))
    ai = np.asarray(Image.open(io.BytesIO(client.get(f"/api/sessions/{sid}/views/{vid}/ai.png").content)))
    mask = np.asarray(Image.open(io.BytesIO(client.get(f"/api/sessions/{sid}/views/{vid}/mask.png").content)))[..., 0] > 0
    assert np.array_equal(raw[~mask], ai[~mask])


def test_identity_view_needs_no_inference(client, session):
    sid, _ = session
    r = client.post(f"/api/sessions/{sid}/render", json={"camera": {}}).json()
    assert r["stats"]["coverage"] == 0 and r["stats"]["identity_metrics"]["psnr_db"] > 40
    a = client.post(f"/api/sessions/{sid}/views/{r['view_id']}/inpaint").json()["ai"]
    assert a["inference_ms"] == 0 and "skipped" in a


@pytest.mark.parametrize("kind", ["raw", "quick", "ai", "mask", "categories", "geometry", "depth_gray", "depth_colour", "comparison"])
def test_exports_have_no_metadata(client, session, kind):
    sid, _ = session
    vid = client.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": 0.05}}).json()["view_id"]
    for fmt in ("png", "jpeg"):
        r = client.post(f"/api/sessions/{sid}/export", json={"view_id": vid, "kind": kind, "format": fmt})
        assert r.status_code == 200, r.text
        im = Image.open(io.BytesIO(r.content))
        assert len(im.getexif()) == 0 and "icc_profile" not in im.info
        assert "attachment" in r.headers["content-disposition"]


def test_scene_rebuild_and_validation(client, session):
    sid, _ = session
    r = client.post(f"/api/sessions/{sid}/scene", json={"depth_range": 3.0, "mesh_density": 384})
    assert r.status_code == 200 and r.json()["scene"]["mesh"]["grid"][0] == 385
    assert client.post(f"/api/sessions/{sid}/scene", json={"depth_range": 99}).status_code == 422
    r = client.post(f"/api/sessions/{sid}/scene", json={"context_px": 12})
    assert r.status_code == 200 and r.json()["scene"]["params"]["context_px"] == 12
    r = client.post(f"/api/sessions/{sid}/scene", json={"engine": "v1"})
    prm = r.json()["scene"]["params"]
    assert (prm["depth_upsampling"], prm["edge_snap"], prm["context_px"]) == ("bicubic", True, 0)
    assert client.post(f"/api/sessions/{sid}/scene", json={"context_px": 99}).status_code == 422
    assert client.post(f"/api/sessions/{sid}/render", json={"camera": {"orbit_az": 180}}).status_code == 422
    mesh = client.get(f"/api/sessions/{sid}/mesh.bin").content
    nv, nt, nr, ver = np.frombuffer(mesh[:16], "<u4")
    assert len(mesh) == 16 + nv * 20 + (nt + nr) * 12


def test_identical_rebuild_keeps_version_and_view_ids(client, session):
    """V2 -> V1 -> V2 at one camera: the V2 build comes back with its version, view id and bytes,
    so results tied to that view (LaMa, V3) stay valid; a different build gets a new version."""
    sid, _ = session
    cam = {"camera": {"orbit_az": 4.0, "orbit_el": 1.5, "pivot_z": 2.0}}

    def build(body):
        ver = client.post(f"/api/sessions/{sid}/scene", json=body).json()["scene"]["version"]
        vid = client.post(f"/api/sessions/{sid}/render", json=cam).json()["view_id"]
        return ver, vid, client.get(f"/api/sessions/{sid}/views/{vid}/raw.png").content

    a = build({"engine": "v2"})
    b = build({"engine": "v1"})
    c = build({"engine": "v2"})
    assert b[0] != a[0] and b[1] != a[1]
    assert c[0] == a[0] and c[1] == a[1] and c[2] == a[2]
    fov = client.post(f"/api/sessions/{sid}/scene", json={"engine": "v2"}).json()["scene"]["intrinsics"]["diagonal_fov_deg"]
    e = build({"engine": "v2", "source_fov_deg": fov})     # explicit FOV equal to the automatic one: same build
    assert e[0] == a[0] and e[1] == a[1] and e[2] == a[2]
    d = build({"engine": "v2", "depth_range": 5.0})
    assert d[0] not in (a[0], b[0])


def test_bad_inputs(client, monkeypatch):
    assert client.post("/api/sessions", files={"file": ("x.jpg", b"nope", "image/jpeg")}).status_code == 415
    assert client.post("/api/sessions", files={"file": ("x.jpg", b"", "image/jpeg")}).status_code == 400
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    big = io.BytesIO(); Image.new("RGB", (400, 400), (1, 2, 3)).save(big, "PNG", compress_level=0)
    assert client.post("/api/sessions", files={"file": ("x.png", big.getvalue(), "image/png")}).status_code == 413
    assert client.post("/api/sessions/deadbeef/depth").status_code == 404
    assert client.post("/api/sessions/gallery/../../etc").status_code == 404
    r = client.get("/api/health", headers={"host": "evil.example"})
    assert r.status_code == 400   # DNS-rebinding protection


def test_upload_heic_or_png_and_delete(client):
    b = io.BytesIO(); Image.new("RGB", (320, 240), (90, 120, 200)).save(b, "PNG")
    r = client.post("/api/sessions", files={"file": ("plain.png", b.getvalue(), "image/png")})
    assert r.status_code == 200
    sid = r.json()["session"]
    assert (config.SESSIONS_DIR / sid / "original.png").read_bytes() == b.getvalue()   # original preserved byte-for-byte
    assert client.delete(f"/api/sessions/{sid}").json()["deleted"] is True
    assert not (config.SESSIONS_DIR / sid).exists()


def test_stale_inpaint_is_rejected(client, session):
    from backend.services import pipeline as P
    sid, _ = session
    s = P.STORE.get(sid)
    v1 = client.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": 0.03}}).json()["view_id"]
    v2 = client.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": -0.03}}).json()["view_id"]
    from backend.services import registry
    registry.INPAINT.ensure()
    with registry.INPAINT.lock:             # simulate: v1 queued while the user moved on to v2
        import threading
        res = {}
        t = threading.Thread(target=lambda: res.setdefault("r", client.post(f"/api/sessions/{sid}/views/{v1}/inpaint")))
        t.start()
        import time; time.sleep(0.3)
        s.latest_inpaint = v2
    t.join(30)
    assert res["r"].status_code == 409 and res["r"].json()["stale"] is True
