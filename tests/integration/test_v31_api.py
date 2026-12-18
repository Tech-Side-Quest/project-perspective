"""V3.1 API integration: mask edits (target-image coordinates), the edited mask reaching the worker,
LaMa prefill over the EDITED mask, contextual ROI settings, result reuse keyed on every input, and the
geometric-reliability diagnostics. Real app, real depth + render + LaMa; the worker is the protocol
double from tests/unit/test_v3_masks.FAKE (paints authorized pixels magenta), never reported as a model."""
import io

import numpy as np
import pytest
from PIL import Image

from tests.integration.test_v3_api import _png, _wait, client  # noqa: F401  (module-scoped fixture)


@pytest.fixture(scope="module")
def eview(client):  # noqa: F811
    sid = client.post("/api/sessions/gallery/desk").json()["session"]
    assert client.post(f"/api/sessions/{sid}/depth").status_code == 200
    r = client.post(f"/api/sessions/{sid}/render", json={"camera": {"orbit_az": 8, "orbit_el": 3, "pivot_z": 2.0}}).json()
    return sid, r["view_id"], r


def _edit_png(e: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(e.astype(np.uint8), "L").save(b, "PNG")
    return b.getvalue()


def _mask(client, sid, vid, mode="strict", edit=None):  # noqa: F811
    q = f"?edit={edit}" if edit else ""
    return _png(client.get(f"/api/sessions/{sid}/views/{vid}/v3/{mode}/preserve/mask.png{q}"))[..., 0] > 127


def _paint(client, eview):  # noqa: F811
    """Repair a block of KEPT pixels and protect a block of AUTHORIZED valid pixels. Returns (sha, auto, e)."""
    sid, vid, r = eview
    auto = _mask(client, sid, vid)
    raw = _png(client.get(f"/api/sessions/{sid}/views/{vid}/raw.png"))
    h, w = auto.shape
    e = np.zeros((h, w), np.uint8)
    e[h // 3:h // 3 + 40, w // 3:w // 3 + 60] = 1                       # repair: mostly kept, valid pixels
    # protect: rows that hold BOTH authorized pixels and kept pixels next to them (a boundary band)
    ys, xs = np.nonzero(auto)
    e[ys[len(ys) // 2] - 10:ys[len(ys) // 2] + 10, :] = np.where(e[ys[len(ys) // 2] - 10:ys[len(ys) // 2] + 10, :] == 0, 2, 1)
    res = client.put(f"/api/sessions/{sid}/views/{vid}/v3/edits", content=_edit_png(e),
                     headers={"Content-Type": "image/png"})
    assert res.status_code == 200, res.text
    j = res.json()
    assert j["repair_pixels"] == int((e == 1).sum()) and j["protect_pixels"] == int((e == 2).sum())
    return j["edit"], auto, e, raw


def test_edit_upload_is_validated(client, eview):  # noqa: F811
    sid, vid, r = eview
    w, h = r["stats"]["size"]
    url = f"/api/sessions/{sid}/views/{vid}/v3/edits"
    assert client.put(url, content=b"not a png").status_code == 400
    assert client.put(url, content=_edit_png(np.zeros((h // 2, w), np.uint8))).status_code == 400   # wrong size
    assert client.put(url, content=_edit_png(np.full((h, w), 3, np.uint8))).status_code == 400      # bad value
    a = client.put(url, content=_edit_png(np.zeros((h, w), np.uint8))).json()["edit"]
    b = client.put(url, content=_edit_png(np.zeros((h, w), np.uint8))).json()["edit"]
    assert a == b                                                                                   # content addressed
    assert client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "strict", "edit": "0" * 16}).status_code == 404


def test_edited_mask_is_exact_in_target_coordinates(client, eview):  # noqa: F811
    sid, vid, r = eview
    sha, auto, e, _ = _paint(client, eview)
    final = _mask(client, sid, vid, edit=sha)
    cats = _png(client.get(f"/api/sessions/{sid}/views/{vid}/v3/strict/preserve/auto.png"))[..., 0]
    # STRICT holds unsupported pixels (1-3: no source data, cannot be protected) and VALID but unreliable
    # pixels (4 seam, 5 stretched boundary): protect removes exactly the painted pixels of the latter
    protectable = (e == 2) & auto & np.isin(cats, [4, 5])
    assert np.array_equal(final, (auto | (e == 1)) & ~protectable)
    st = client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "strict", "edit": sha}).json()
    st0 = client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "strict"}).json()
    assert st["eligible_pixels"] == int(final.sum()) and st["mask_sha"] != st0["mask_sha"]
    assert st["manual_repair_pixels"] == int(((e == 1) & ~auto).sum())
    assert st["manual_protect_pixels"] == int(protectable.sum())
    assert st["protect_ignored_pixels"] == int(((e == 2) & auto & ~np.isin(cats, [4, 5])).sum()) > 0


def test_protect_removes_adaptive_pixels(client, eview):  # noqa: F811
    """In ADAPTIVE mode the added band is VALID: protecting it really removes it from the mask."""
    sid, vid, r = eview
    auto = _mask(client, sid, vid, "adaptive")
    cats = _png(client.get(f"/api/sessions/{sid}/views/{vid}/v3/adaptive/preserve/auto.png"))[..., 0]
    added = cats == 6
    assert added.any()
    e = np.where(added, 2, 0).astype(np.uint8)
    sha = client.put(f"/api/sessions/{sid}/views/{vid}/v3/edits", content=_edit_png(e)).json()["edit"]
    final = _mask(client, sid, vid, "adaptive", sha)
    assert np.array_equal(final, auto & ~added)
    st = client.post(f"/api/sessions/{sid}/views/{vid}/v3/mask", json={"mode": "adaptive", "edit": sha}).json()
    assert st["manual_protect_pixels"] == int(added.sum()) and st["protect_ignored_pixels"] == 0


def test_job_with_edit_changes_exactly_the_edited_mask(client, eview):  # noqa: F811
    from backend.v3 import jobs as J
    sid, vid, r = eview
    sha, auto, e, raw = _paint(client, eview)
    final_mask = _mask(client, sid, vid, edit=sha)
    j = client.post(f"/api/sessions/{sid}/views/{vid}/v3/jobs",
                    json={"preset": "quick", "mode": "strict", "steps": 8, "edit": sha}).json()
    j = _wait(client, j["id"])
    assert j["state"] == "done" and j["edit"] == sha
    sent = np.asarray(Image.open(J.JOBS_DIR / j["id"] / "mask.png")) > 127
    assert np.array_equal(sent, final_mask)                                   # the worker got the EDITED mask
    pre = np.asarray(Image.open(J.JOBS_DIR / j["id"] / "prefill.png").convert("RGB"))
    assert np.array_equal(pre[~final_mask], raw[~final_mask])                 # LaMa over the edited mask only
    assert not np.array_equal(pre[(e == 1) & ~auto], raw[(e == 1) & ~auto])   # ... and it did fill the repair area
    out = _png(client.get(f"/api/v3/jobs/{j['id']}/candidates/0/final.png"))
    assert np.array_equal(out[~final_mask], raw[~final_mask])                 # protected pixels byte-identical
    assert (out[final_mask] == (255, 0, 255)).all()
    regions = _png(client.get(f"/api/v3/jobs/{j['id']}/candidates/0/regions.png"))
    assert regions.shape == out.shape


def test_identical_request_reuses_and_any_change_runs_again(client, eview):  # noqa: F811
    sid, vid, r = eview
    url = f"/api/sessions/{sid}/views/{vid}/v3/jobs"
    base = {"preset": "quick", "mode": "strict", "steps": 8, "seed": 4242}
    a = _wait(client, client.post(url, json=base).json()["id"])
    b = client.post(url, json=base).json()
    assert b["id"] == a["id"] and b["reused"] == 1 and b["state"] == "done"
    seen = {a["id"]}
    sha = _paint(client, eview)[0]
    for change in ({"steps": 9}, {"prompt": "a desk"}, {"negative_prompt": "blur"}, {"seed": 4243},
                   {"strength": 0.7}, {"guidance": 5.0}, {"mode": "adaptive"}, {"edit": sha},
                   {"roi": [10, 10, 64, 64]}, {"force": True}):
        k = _wait(client, client.post(url, json={**base, **change}).json()["id"])
        assert k["state"] == "done" and k["id"] not in seen, change
        seen.add(k["id"])


def test_roi_settings_reach_the_worker_and_are_validated(client, eview):  # noqa: F811
    sid, vid, r = eview
    url = f"/api/sessions/{sid}/views/{vid}/v3/jobs"
    j = _wait(client, client.post(url, json={"preset": "quick", "mode": "strict", "steps": 8, "roi": [40, 30, 120, 90],
                                             "roi_pad": 0.4, "roi_only": True, "strength": 0.5, "guidance": 6.0}).json()["id"])
    s = j["settings"]
    assert s["roi"] == [40, 30, 120, 90] and s["roi_pad"] == 0.4 and s["roi_only"] is True
    assert s["strength"] == 0.5 and s["guidance"] == 6.0 and j["effective_steps"] == 4
    assert client.post(url, json={"preset": "quick", "roi": [0, 0, 4, 4]}).status_code == 400      # too small
    assert client.post(url, json={"preset": "quick", "roi": [1, 2, 3]}).status_code == 422          # malformed
    assert client.post(url, json={"preset": "quick", "strength": 0.05}).status_code == 422


def test_reliability_diagnostics(client, eview):  # noqa: F811
    sid, vid, r = eview
    st = client.get(f"/api/sessions/{sid}/views/{vid}/reliability").json()
    assert set(st["layers"]) == {"tear_leak", "stretched", "edge_source", "fragment", "grazing"}
    n = r["stats"]["size"][0] * r["stats"]["size"][1]
    for k, L in st["layers"].items():
        assert 0 <= L["pixels"] <= n and L["outside_strict_mask"] <= L["pixels"], k
    v = _png(client.get(f"/api/sessions/{sid}/views/{vid}/reliability/view.png"))
    m = _png(client.get(f"/api/sessions/{sid}/views/{vid}/reliability/tear_leak.png"))
    assert v.shape[:2] == m.shape[:2] == (r["stats"]["size"][1], r["stats"]["size"][0])
    assert int((m[..., 0] > 127).sum()) == st["layers"]["tear_leak"]["pixels"]
    assert client.get(f"/api/sessions/{sid}/views/{vid}/reliability/nope.png").status_code == 404
