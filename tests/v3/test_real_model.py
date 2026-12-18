"""REAL-MODEL smoke tests (mandatory, no mocks). They start the real V3 worker process,
which loads the real downloaded weights on MPS and runs real denoising steps on a real photo render.

    .venv-v3/bin/python -I -m pytest tests/v3/test_real_model.py -q -s

Skipped (not passed) when the weights are not installed. Each test uses few steps to stay short;
they prove integration (load, mask, generate, composite, preserve, cancel), not quality.
Results are appended to artifacts/test_runs/v3_real_model.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "v3"
CASE = ROOT / "tests" / "fixtures" / "v3_case_street_alley"  # V2 render of gallery photo street_alley.jpg (CC0)
LOG = ROOT / "artifacts" / "test_runs" / "v3_real_model.json"
ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.75", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.6"}


def need(model_dir: str):
    if not (MODELS / model_dir / "model_index.json").exists():
        pytest.skip(f"{model_dir} not installed (scripts/download_v3_models.py)")


def inputs(tmp: Path, size: int) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    render = Image.open(CASE / "render.png").convert("RGB")
    mask = Image.open(CASE / "mask_strict.png").convert("L")
    s = size / max(render.size)
    wh = (round(render.width * s), round(render.height * s))
    render, mask = render.resize(wh, Image.LANCZOS), mask.resize(wh, Image.NEAREST)
    rp, mp = tmp / "render.png", tmp / "mask.png"
    render.save(rp)
    mask.save(mp)
    return rp, mp, np.asarray(render), np.asarray(mask) > 127


def run_worker(cmds: list[dict], timeout: float, cancel_after_step: int | None = None) -> list[dict]:
    p = subprocess.Popen([sys.executable, "-I", str(ROOT / "backend" / "v3" / "worker.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=ENV, cwd=ROOT)
    for c in cmds:
        p.stdin.write(json.dumps(c) + "\n")
    p.stdin.flush()
    events, t0 = [], time.time()
    for line in p.stdout:
        e = json.loads(line)
        events.append(e)
        if cancel_after_step is not None and e["event"] == "progress" and e.get("step", 0) >= cancel_after_step:
            p.stdin.write(json.dumps({"cmd": "cancel", "job_id": e["job_id"]}) + "\n")
            p.stdin.flush()
            cancel_after_step = None
        if e["event"] in ("done", "error", "cancelled"):
            p.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            p.stdin.flush()
        if e["event"] == "bye" or time.time() - t0 > timeout:
            break
    p.stdin.close()
    p.wait(timeout=60)
    return events


def record(name: str, data: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(LOG.read_text()) if LOG.exists() else []
    log.append({"test": name, "when": time.strftime("%Y-%m-%d %H:%M:%S"), **data})
    LOG.write_text(json.dumps(log, indent=1, default=str))


@pytest.mark.parametrize("model_dir,model,size,steps", [
    ("sd15-inpainting-fp16", "sd15-inpainting-fp16", 640, 10),
    ("sdxl-inpainting-0.1-fp16", "sdxl-inpainting-0.1-fp16", 768, 8),
])
def test_real_inference_preserves_unmasked_pixels(tmp_path, model_dir, model, size, steps):
    need(model_dir)
    rp, mp, render, mask = inputs(tmp_path, size)
    settings = {"model": model, "steps": steps, "crop": "regional", "seed": 7, "candidates": 1,
                "attention_slicing": model.startswith("sdxl"), "vae_tiling": model.startswith("sdxl")}
    ev = run_worker([{"cmd": "run", "job_id": "smoke", "render": str(rp), "mask": str(mp), "out_dir": str(tmp_path / "out"),
                      "settings": settings}], timeout=900)
    done = [e for e in ev if e["event"] == "done"]
    assert done, [e for e in ev if e["event"] == "error"]
    r = done[0]["result"]
    assert r["device"] == "mps"
    final = np.asarray(Image.open(r["candidates"][0]["path"]).convert("RGB"))
    assert final.shape == render.shape
    assert np.array_equal(final[~mask], render[~mask]), "pixels outside the mask changed"
    changed = float(np.any(final[mask] != render[mask], axis=-1).mean())
    assert changed > 0.5, f"the model barely changed the masked pixels ({changed:.2%})"
    progress = [e for e in ev if e["event"] == "progress"]
    assert progress and progress[-1]["step"] >= 1
    record(f"real_inference[{model}]", {"size": list(final.shape[1::-1]), "steps": steps, "mask_fraction": float(mask.mean()),
                                        "changed_inside_mask": changed, "load_ms": r["load_ms"], "total_ms": r["total_ms"],
                                        "elapsed_s": r["elapsed_s"], "crops": len(r["crops"]),
                                        "peak_footprint_gb": round(r["memory"]["lifetime_max_phys_footprint"] / 2 ** 30, 2),
                                        "max_pressure_level": r["max_pressure_level"], "seed": r["candidates"][0]["seed"]})


def test_real_inference_cancels_mid_run(tmp_path):
    need("sd15-inpainting-fp16")
    rp, mp, _, _ = inputs(tmp_path, 640)
    t = time.time()
    ev = run_worker([{"cmd": "run", "job_id": "c1", "render": str(rp), "mask": str(mp), "out_dir": str(tmp_path / "out"),
                      "settings": {"model": "sd15-inpainting-fp16", "steps": 40, "crop": "regional"}}], timeout=600, cancel_after_step=2)
    kinds = [e["event"] for e in ev]
    assert "cancelled" in kinds and "done" not in kinds, kinds
    assert not list((tmp_path / "out").glob("candidate_*.png")), "a cancelled job left a result behind"
    last_step = max(e.get("step", 0) for e in ev if e["event"] == "progress")
    record("cancel_mid_run", {"steps_requested": 40, "last_step_before_cancel": last_step, "wall_s": round(time.time() - t, 1)})
