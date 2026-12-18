"""V3 mask modes, presets and the app-side job manager (no torch, no model)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from backend.geometry import masks as base
from backend.v3 import masks as M
from backend.v3 import presets as PR


def scene(h=120, w=160):
    """A near box (depth 1) in front of a far wall (depth 4); the box moved right leaves a
    disocclusion on its left; the left 6 columns are out of frame."""
    valid = np.ones((h, w), bool)
    depth = np.full((h, w), 4.0, np.float32)
    depth[40:80, 70:110] = 1.0
    hole = np.zeros((h, w), bool)
    hole[40:80, 58:70] = True           # disocclusion beside the box
    oof = np.zeros((h, w), bool)
    oof[:, :6] = True
    valid &= ~hole & ~oof
    depth[~valid] = np.inf
    disocc = hole.copy()
    stretch = np.ones((h, w), np.float32)
    stretch[90:94, 20:60] = 2.5          # a smeared strip (between ADAPTIVE 2.0 and BOUNDARY 3.0)
    r = base.build(valid, disocc, 2, depth=depth, stretch=stretch, artifact_stretch=3.0, bg_only=True)
    return valid, r.categories, depth, stretch


def test_strict_equals_v2_mask():
    valid, cats, depth, stretch = scene()
    m = M.build(valid, cats, depth, stretch, "strict")
    assert np.array_equal(m.mask, cats > 0)
    assert m.stats["added_fraction"] == 0


def test_adaptive_adds_only_background_and_smeared_pixels():
    valid, cats, depth, stretch = scene()
    m = M.build(valid, cats, depth, stretch, "adaptive")
    added = m.categories == M.ADAPTIVE_ADDED
    assert added.any()
    assert not (added & (cats > 0)).any(), "added pixels never overlap the V2 mask"
    assert (depth[added] >= 4.0 / base.FG_RATIO).all(), "never grows into the near object"
    assert added[90:94, 20:60].all(), "smeared strip is authorised"
    prot = m.categories == M.PROTECTED
    assert prot.any() and not (prot & m.mask).any(), "protected pixels are never generated"
    assert (depth[prot] < 4.0 / base.FG_RATIO).all()
    assert m.mask.sum() == (cats > 0).sum() + added.sum()
    assert abs(m.stats["eligible_fraction"] - m.mask.mean()) < 1e-9


def test_maximum_mask_equals_adaptive():
    valid, cats, depth, stretch = scene()
    a = M.build(valid, cats, depth, stretch, "adaptive")
    x = M.build(valid, cats, depth, stretch, "maximum")
    assert np.array_equal(a.mask, x.mask)


def test_crop_removes_unsupported_borders():
    valid, cats, depth, stretch = scene()
    m = M.build(valid, cats, depth, stretch, "strict", "crop")
    x, y, w, h = m.crop
    assert x >= 6 and w > 0 and h > 0
    assert not (cats[y:y + h, x:x + w] == base.OUT_OF_FRAME).any()
    assert not m.mask[:, :x].any(), "nothing generated outside the crop"
    assert (m.categories[:, :x] == M.CROPPED).all()
    assert m.stats["out_of_frame_fraction"] == 0 and m.stats["cropped_away_fraction"] > 0


def test_mask_polarity_and_empty():
    valid = np.ones((50, 60), bool)
    cats = np.zeros((50, 60), np.uint8)
    m = M.build(valid, cats, np.ones((50, 60), np.float32), None, "adaptive")
    assert not m.mask.any() and m.stats["eligible_pixels"] == 0


def test_region_view_colours():
    rgb = np.full((4, 4, 3), 100, np.uint8)
    cats = np.array([[0, 1, 6, 7]] * 4, np.uint8)
    out = M.region_view(rgb, cats)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert out[0, 1, 0] > out[0, 1, 2]  # mustard: red > blue
    assert not np.array_equal(out[0, 0], out[0, 1])


def test_presets_validate_overrides():
    s = PR.settings_for("high", {"seed": 7, "prompt": "  ", "candidates": 2})
    assert s["seed"] == 7 and s["prompt"] == PR.DEFAULT_PROMPT and s["candidates"] == 2
    with pytest.raises(ValueError):
        PR.settings_for("high", {"model": "something-else"})
    with pytest.raises(ValueError):
        PR.settings_for("high", {"candidates": 9})
    with pytest.raises(ValueError):
        PR.settings_for("nope")


# ---------------------------------------------------------------- job manager against a protocol double
FAKE = r'''
import json, sys, time, threading
from pathlib import Path
from PIL import Image
import numpy as np
out = sys.stdout
def emit(**e): out.write(json.dumps(e) + "\n"); out.flush()
cancel = set()
cmds = []
def reader():
    for line in sys.stdin:
        c = json.loads(line)
        if c["cmd"] == "cancel": cancel.add(c["job_id"])
        else: cmds.append(c)
threading.Thread(target=reader, daemon=True).start()
emit(event="ready", device="test-double", dtype="none")
while True:
    if not cmds: time.sleep(0.01); continue
    c = cmds.pop(0)
    if c["cmd"] == "shutdown": emit(event="bye"); break
    jid = c["job_id"]; steps = int(c["settings"].get("steps", 5))
    emit(event="started", job_id=jid, total_steps=steps)
    ok = True
    for i in range(steps):
        time.sleep(0.05)
        if jid in cancel: emit(event="cancelled", job_id=jid); ok = False; break
        emit(event="progress", job_id=jid, step=i + 1, total_steps=steps)
    if not ok: continue
    if c["settings"].get("seed") == 666: emit(event="error", job_id=jid, kind="out_of_memory", message="MPS backend out of memory (simulated)"); continue
    if c["settings"].get("seed") == 777: sys.exit(3)
    r = np.asarray(Image.open(c["render"]).convert("RGB")); m = np.asarray(Image.open(c["mask"])) > 127
    f = r.copy(); f[m] = (255, 0, 255)
    Path(c["out_dir"]).mkdir(parents=True, exist_ok=True); p = Path(c["out_dir"]) / "candidate_0.png"; Image.fromarray(f).save(p)
    emit(event="done", job_id=jid, result={"candidates": [{"seed": c["settings"]["seed"], "path": str(p), "preserved": True}], "selected": 0})
'''


@pytest.fixture
def manager(tmp_path, monkeypatch):
    from backend.v3 import jobs as J
    fake = tmp_path / "fake_worker.py"
    fake.write_text(FAKE)
    monkeypatch.setattr(J, "V3_PYTHON", Path(sys.executable))
    monkeypatch.setattr(J, "WORKER", fake)
    monkeypatch.setattr(J, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(J, "CANCEL_GRACE_S", 2.0)
    mgr = J.Manager()
    yield mgr
    mgr.stop_worker()


def _submit(mgr, seed=1, steps=5):
    render = np.full((32, 48, 3), 90, np.uint8)
    mask = np.zeros((32, 48), bool)
    mask[10:20, 10:30] = True
    return mgr.submit(session_id="s", view_id="v", scene_version=1, camera={}, render=render, mask=mask, mask_stats={},
                      crop=None, mode="strict", outpaint="preserve", preset="quick", overrides={"seed": seed, "steps": max(steps, 8)})


def _wait(j, states=("done", "error", "cancelled"), t=20):
    t0 = time.time()
    while j.state not in states and time.time() - t0 < t:
        time.sleep(0.02)
    return j.state


def test_job_runs_and_reports_progress(manager):
    j = _submit(manager)
    assert _wait(j) == "done", j.error
    assert j.step == j.total_steps == 8
    assert manager.image_path(j.id, 0).exists()


def test_one_job_at_a_time(manager):
    from backend.v3.jobs import V3Error
    j = _submit(manager, steps=40)
    with pytest.raises(V3Error) as e:
        _submit(manager)
    assert e.value.status == 409
    manager.cancel(j.id)
    assert _wait(j) == "cancelled"


def test_cancel_then_new_job(manager):
    j = _submit(manager, steps=40)
    time.sleep(0.2)
    manager.cancel(j.id)
    assert _wait(j) == "cancelled"
    k = _submit(manager)
    assert _wait(k) == "done"


def test_errors_are_reported_not_hidden(manager):
    j = _submit(manager, seed=666)
    assert _wait(j) == "error" and j.error_kind == "out_of_memory"
    from backend.v3.jobs import V3Error
    with pytest.raises(V3Error):
        manager.image_path(j.id, 0)  # no image for a failed job, ever


def test_worker_crash_marks_job_failed_and_recovers(manager):
    j = _submit(manager, seed=777)
    assert _wait(j) == "error" and j.error_kind == "worker_exit"
    k = _submit(manager)  # a fresh worker is started
    assert _wait(k) == "done"


def test_server_shutdown_kills_a_busy_worker(manager):
    j = _submit(manager, steps=50)
    time.sleep(0.3)
    p = manager.proc
    assert p is not None and p.poll() is None
    t = time.time()
    manager.shutdown()
    assert p.poll() is not None and time.time() - t < 10
    assert _wait(j) in ("error", "cancelled")  # never "done"


def test_empty_mask_refused(manager):
    from backend.v3.jobs import V3Error
    with pytest.raises(V3Error):
        manager.submit(session_id="s", view_id="v", scene_version=1, camera={}, render=np.zeros((8, 8, 3), np.uint8),
                       mask=np.zeros((8, 8), bool), mask_stats={}, crop=None, mode="strict", outpaint="preserve",
                       preset="quick", overrides={})


def test_app_environment_never_imports_torch():
    """V1/V2 must not depend on the V3 stack: importing the whole app (incl. V3 routes) loads no torch."""
    import subprocess
    code = ("import sys; sys.path.insert(0, '.'); from backend.main import create_app; create_app(preload=False); "
            "import backend.v3.jobs, backend.v3.masks, backend.v3.compare, backend.api.v3_routes; "
            "print('torch' in sys.modules, 'diffusers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2],
                         env={**__import__('os').environ, "PERSPECTIVE_NO_PRELOAD": "1"})
    assert out.stdout.strip().endswith("False False"), out.stdout + out.stderr


def test_interval_peak_resets_per_job():
    """The worker's per-job peak: after a reset the interval max forgets an earlier, larger allocation."""
    import mmap
    import sys
    from backend.v3 import sysmem
    if sys.platform != "darwin":
        pytest.skip("macOS probe")
    big = mmap.mmap(-1, 300 * 2 ** 20)
    for i in range(0, len(big), 4096):
        big[i] = 1
    big.close()
    before = sysmem.footprint()
    assert sysmem.reset_interval_peak()
    after = sysmem.footprint()
    assert after["interval_max_phys_footprint"] < before["interval_max_phys_footprint"] - 200 * 2 ** 20
    assert after["lifetime_max_phys_footprint"] >= before["lifetime_max_phys_footprint"]
