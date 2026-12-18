"""V3 engine contract tests. Run with the ISOLATED environment:
    .venv-v3/bin/python -m pytest tests/v3 -q            (stubbed diffusion: fast, no model)
    .venv-v3/bin/python -m pytest tests/v3 -q -m model   (real-model smoke tests; slow, ~7 GB)
The stub replaces only Engine._diffuse (the single diffusers call); planning, resizing, crop
placement, seam refinement and compositing are the real code."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.v3 import engine as E  # noqa: E402


class StubEngine(E.Engine):
    """Diffusion stub: returns the model-sized input with masked pixels painted a known colour,
    and outside pixels shifted by +3 (like a VAE round trip that drifts slightly)."""
    colour = (200, 40, 10)

    def __init__(self):
        super().__init__(device="cpu")
        self.calls = []

    def load(self, model_id, attention_slicing=False, vae_tiling=False):
        self.model_id = model_id
        return 0.0

    def embeddings(self, prompt, negative, unload_after):
        return {}

    def _diffuse(self, image, mask, size, st, emb, seed, on_step, cancel):
        self.calls.append({"in": image.shape, "size": size, "seed": seed, "mask_px": int(mask.sum())})
        W, H = size
        img = np.asarray(Image.fromarray(image).resize((W, H), Image.LANCZOS)).astype(np.int16)
        m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 127
        out = np.clip(img + 3, 0, 255)
        out[m] = self.colour
        for i in range(st.steps):
            if cancel and cancel():
                raise E.Cancelled("cancelled")
            if on_step:
                on_step(i + 1)
        return out.astype(np.uint8)


def case(h=300, w=420, seed=0):
    rng = np.random.default_rng(seed)
    render = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), bool)
    mask[50:120, 60:100] = True
    mask[200:260, 300:400] = True
    mask[:, :5] = True  # border strip
    render[mask] = 0
    return render, mask


@pytest.mark.parametrize("crop", ["full", "expanded", "regional"])
def test_byte_identical_outside_mask(crop):
    render, mask = case()
    r = StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=3, crop=crop))
    f = r["candidates"][0]["final"]
    assert f.dtype == np.uint8 and f.shape == render.shape
    assert np.array_equal(f[~mask], render[~mask])


def test_lossless_png_round_trip_keeps_contract(tmp_path):
    render, mask = case()
    r = StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2))
    p = tmp_path / "final.png"
    Image.fromarray(r["candidates"][0]["final"]).save(p)
    back = np.asarray(Image.open(p))
    assert np.array_equal(back[~mask], render[~mask])


def test_mask_polarity_and_colour_order():
    """White = generate. The stub paints RGB (200, 40, 10): channel order must survive."""
    render, mask = case()
    st = E.Settings(model="sd15-inpainting-fp16", steps=2, crop="regional", seam_refine=False)
    f = StubEngine().inpaint(render, mask, st)["candidates"][0]["final"]
    inner = mask.copy()
    inner[:, :8] = False
    inner = inner & np.roll(inner, 4, 0) & np.roll(inner, -4, 0) & np.roll(inner, 4, 1) & np.roll(inner, -4, 1)
    px = f[inner].astype(int)
    assert abs(px[:, 0].mean() - 200) < 3 and abs(px[:, 1].mean() - 40) < 3 and abs(px[:, 2].mean() - 10) < 3


def test_crop_coordinates_cover_every_mask_pixel():
    render, mask = case(400, 640)
    for strategy in ("full", "expanded", "regional"):
        boxes = E.plan(mask, strategy, 256, 0.5, 6)
        cov = np.zeros_like(mask)
        for b in boxes:
            assert 0 <= b.x0 < b.x1 <= mask.shape[1] and 0 <= b.y0 < b.y1 <= mask.shape[0]
            cov[b.y0:b.y1, b.x0:b.x1] = True
        assert cov[mask].all(), strategy


def test_model_dims_are_multiples_of_64_and_keep_aspect():
    for bw, bh in ((1021, 1024), (768, 1024), (1024, 684), (300, 90)):
        for kind, res in (("sdxl", 1024), ("sd15", 512)):
            W, H = E.model_dims(bw, bh, res, kind)
            assert W % 64 == 0 and H % 64 == 0
            assert abs(W / H - bw / bh) / (bw / bh) < 0.25


def test_empty_mask_is_a_no_op():
    render, _ = case()
    mask = np.zeros(render.shape[:2], bool)
    eng = StubEngine()
    r = eng.inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2))
    assert np.array_equal(r["candidates"][0]["final"], render) and eng.calls == []


def test_candidates_use_recorded_distinct_seeds_and_selection_is_disclosed():
    render, mask = case()
    eng = StubEngine()
    r = eng.inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2, candidates=3, seed=41))
    assert [c["seed"] for c in r["candidates"]] == [41, 42, 43]
    assert 0 <= r["selected"] < 3 and "seam_error" in r["selection_rule"]
    assert len({c["seed"] for c in eng.calls}) == len(eng.calls)


def test_cancellation_stops_generation():
    render, mask = case()
    n = {"k": 0}

    def cancel():
        n["k"] += 1
        return n["k"] > 2
    with pytest.raises(E.Cancelled):
        StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=10), cancel=cancel)


def test_progress_counts_every_step():
    render, mask = case()
    seen = []
    eng = StubEngine()
    st = E.Settings(model="sd15-inpainting-fp16", steps=4, candidates=2)
    r = eng.inpaint(render, mask, st, on_progress=seen.append)
    assert seen[-1]["step"] == seen[-1]["total_steps"] == 4 * len(r["crops"]) * 2


def test_seam_refine_only_changes_masked_pixels_and_reduces_drift():
    render, mask = case()
    render = np.full_like(render, 120)
    render[mask] = 0
    st = E.Settings(model="sd15-inpainting-fp16", steps=1, crop="full")
    eng = StubEngine()
    eng.colour = (123, 123, 123)  # the 'generated' area matches the scene, but the decode drifts +3 outside
    a = eng.inpaint(render, mask, st)["candidates"][0]
    b = StubEngine()
    b.colour = (123, 123, 123)
    raw = b.inpaint(render, mask, E.Settings(**{**st.__dict__, "seam_refine": False}))["candidates"][0]
    assert np.array_equal(a["final"][~mask], render[~mask])
    assert 1.5 <= a["model_colour_drift"] <= 4.5  # true drift 3.0; Lanczos ringing of the stub resize blurs the estimate
    # refined fill moves toward the true surround (120) from the drifted 123
    assert abs(a["final"][mask].astype(float).mean() - 120) < abs(raw["final"][mask].astype(float).mean() - 120)


def test_pressure_guard_raises_when_sustained(monkeypatch):
    from backend.v3 import sysmem
    levels = iter([4, 4, 1, 4, 4, 4])
    monkeypatch.setattr(sysmem, "pressure_level", lambda: next(levels))
    g = sysmem.PressureGuard(E.MemoryPressure, sustain=3)
    g(); g(); g(); g(); g()
    with pytest.raises(E.MemoryPressure):
        g()


def test_worker_protocol_rejects_bad_requests(tmp_path):
    """The real worker process, without loading a model: bad JSON / unknown model / missing file."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    p = subprocess.Popen([sys.executable, "-I", str(ROOT / "backend" / "v3" / "worker.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    p.stdin.write("not json\n")
    p.stdin.write(json.dumps({"cmd": "run", "job_id": "a", "render": "/nonexistent.png", "mask": "/nonexistent.png",
                              "out_dir": str(tmp_path), "settings": {"model": "nope"}}) + "\n")
    p.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
    p.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
    p.stdin.flush()
    out, _ = p.communicate(timeout=120)
    events = [json.loads(line) for line in out.splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "booting" and "ready" in kinds and kinds[-1] == "bye"
    errs = [e for e in events if e["event"] == "error"]
    assert errs[0]["kind"] == "bad_request" and errs[1]["kind"] == "bad_request" and errs[1]["job_id"] == "a"
    assert any(e["event"] == "pong" for e in events)


# ------------------------------------------------------------------ V3.1 localized reconstruction
def _prefilled():
    render, mask = case()
    prefill = render.copy()
    prefill[mask] = (77, 120, 33)          # stands in for the LaMa fill of THIS mask
    return render, mask, prefill


ROI = [40, 30, 100, 110]                   # covers the first hole [50:120, 60:100] and part of the border strip


def test_roi_only_writes_only_inside_the_roi_and_keeps_the_prefill_elsewhere():
    render, mask, prefill = _prefilled()
    eng = StubEngine()
    r = eng.inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2, init="prefill", roi=ROI, roi_pad=0.3,
                                             roi_only=True), prefill=prefill)
    f = r["candidates"][0]["final"]
    x, y, w, h = ROI
    inside = np.zeros_like(mask)
    inside[y:y + h, x:x + w] = True
    assert np.array_equal(f[~mask], render[~mask])                         # protected: byte-identical
    assert np.array_equal(f[mask & ~inside], prefill[mask & ~inside])      # rest of the mask: the LaMa fill, untouched
    assert not np.array_equal(f[mask & inside], prefill[mask & inside])    # the model wrote the ROI
    assert len(eng.calls) == 1 and [c["role"] for c in r["crops"]] == ["roi"]
    c = r["candidates"][0]
    assert c["model_written_px"] == int((mask & inside).sum()) and c["prefill_kept_px"] == int((mask & ~inside).sum())
    # the ROI crop is padded by roi_pad x its size and keeps its aspect (until the frame edge clips it)
    bx, by, bw, bh = r["crops"][0]["box"]
    assert (bx, by) == (max(0, x - 30), max(0, y - 33)) and (bx + bw, by + bh) == (x + w + 30, y + h + 33)


def test_roi_with_rest_processes_the_remaining_mask_then_the_roi():
    render, mask, prefill = _prefilled()
    r = StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2, init="prefill", roi=ROI),
                             prefill=prefill)
    f = r["candidates"][0]["final"]
    roles = [c["role"] for c in r["crops"]]
    assert roles[-1] == "roi" and set(roles[:-1]) == {"mask"} and len(roles) >= 2
    assert np.array_equal(f[~mask], render[~mask])
    assert r["candidates"][0]["prefill_kept_px"] == 0                      # every mask pixel was generated


def test_roi_errors_are_explicit():
    render, mask, prefill = _prefilled()
    with pytest.raises(ValueError, match="roi_only needs init='prefill'"):
        StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2, roi=ROI, roi_only=True))
    with pytest.raises(ValueError, match="no authorized pixels"):
        StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2, init="prefill",
                                                      roi=[200, 10, 60, 30]), prefill=prefill)
    bad = prefill.copy()
    bad[0, 200] = (1, 2, 3)                                                # differs OUTSIDE the mask
    with pytest.raises(ValueError, match="differs from the render outside the mask"):
        StubEngine().inpaint(render, mask, E.Settings(model="sd15-inpainting-fp16", steps=2, init="prefill"), prefill=bad)


def test_preset_model_defaults_mirror_the_engine():
    from backend.v3 import presets as PR
    for mid, m in E.MODELS.items():
        assert PR.MODEL_DEFAULTS[mid] == {"steps": m["steps"], "strength": m["strength"], "guidance": m["guidance"]}
    st = E.Settings(model="sdxl-inpainting-0.1-fp16", steps=50, strength=0.6).resolved()
    assert PR.effective_steps({"model": st.model, "steps": st.steps, "strength": st.strength}) == int(st.steps * st.strength) == 30


def test_roi_is_feathered_into_the_prefill_without_a_hard_seam():
    """roi_only: along the ROI's inner edge the output equals the prefill (weight 0) and moves to the model's
    colour over ~1/64 of the long side; deep inside it is the model's output."""
    render, mask, prefill = _prefilled()
    st = E.Settings(model="sd15-inpainting-fp16", steps=2, init="prefill", roi=[40, 30, 100, 110], roi_pad=0.3, roi_only=True,
                    seam_refine=False)
    pre = np.array((77, 120, 33))
    model = np.array(StubEngine.colour)
    row = 85
    # a hole that crosses the ROI's right edge (x = 140), so the edge lies inside the mask
    mask2 = mask.copy()
    mask2[80:90, 100:200] = True
    render2 = render.copy(); render2[mask2] = 0
    prefill2 = render2.copy(); prefill2[mask2] = pre
    f2 = StubEngine().inpaint(render2, mask2, st, prefill=prefill2)["candidates"][0]["final"].astype(int)
    edge = f2[row, 139]                                         # last ROI column: weight ~0 -> prefill
    deep = f2[row, 110]                                         # 30 px inside: weight 1 -> model colour
    mid = f2[row, 139 - 3]
    assert np.abs(edge - pre).max() <= 10 and np.abs(deep - model).max() <= 1
    assert np.abs(mid - pre).max() > 0 and np.abs(mid - model).max() > 0   # a blend, not a step
    assert np.array_equal(f2[row, 141:200], np.tile(pre, (59, 1)))          # outside the ROI: the prefill, untouched
    assert np.array_equal(f2[~mask2], render2[~mask2])


def test_roi_feather_also_fades_the_seam_correction():
    """With seam refinement on, the colour correction must fade in with the ROI weight too; otherwise the
    ROI's edge pixels (weight ~0, i.e. the prefill) get the full correction and a step reappears."""
    render, mask, prefill = _prefilled()
    mask2 = mask.copy()
    mask2[80:90, 100:200] = True
    render2 = render.copy(); render2[mask2] = 0
    pre = np.array((77, 120, 33))
    prefill2 = render2.copy(); prefill2[mask2] = pre
    out = {}
    for sr in (False, True):
        st = E.Settings(model="sd15-inpainting-fp16", steps=2, init="prefill", roi=[40, 30, 100, 110], roi_pad=0.3, roi_only=True,
                        seam_refine=sr)
        out[sr] = StubEngine().inpaint(render2, mask2, st, prefill=prefill2)["candidates"][0]["final"].astype(int)
    f2 = out[True]
    # the stub drifts by +3 outside its mask, so the correction is ~3 levels deep inside; at the ROI's edge column
    # (feather weight 0.5/7 here) it must be ~0, i.e. the edge stays where the feather alone puts it
    assert np.abs(out[True][85, 139] - out[False][85, 139]).max() <= 1
    assert np.abs(out[True][85, 125] - out[False][85, 125]).max() >= 2     # deep inside the correction is applied
    assert np.array_equal(f2[85, 140:200], np.tile(pre, (60, 1)))
    assert np.array_equal(f2[~mask2], render2[~mask2])
