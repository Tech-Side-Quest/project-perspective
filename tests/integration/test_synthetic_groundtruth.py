"""True novel-view protocol on synthetic scenes with exact ground truth.

The pipeline receives the TRUE inverse depth (so this isolates geometry, rendering and masking
from depth-model error) and renders each moved viewpoint. We compare against the ray-traced
target image and its exact visibility:
  * colour PSNR / SSIM on pixels both we and the truth consider visible from the source;
  * mask recall: share of truly-unseen pixels we flag as missing (claiming a pixel is valid
    when the source never saw it would be dishonest — this must be high);
  * mask IoU between our missing set and the truly-unseen set.
Results: artifacts/test_runs/synthetic_groundtruth.json
"""
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from backend.geometry import masks
from backend.geometry.camera import CameraState, Intrinsics
from backend.geometry.depth_conversion import DepthMapping, scene_depth
from backend.geometry.reconstruction import build_mesh
from backend.geometry.visibility import render
from backend.processing.metrics import compare
from tests.conftest import ROOT

SYN = ROOT / "tests" / "fixtures" / "synthetic"
OUT = ROOT / "artifacts" / "test_runs"
RESULTS: dict = {}


def scenes():
    return sorted(p.name for p in SYN.iterdir() if (p / "meta.json").exists()) if SYN.exists() else []


@pytest.mark.parametrize("scene", scenes())
def test_scene(scene):
    d = SYN / scene
    meta = json.loads((d / "meta.json").read_text())
    src = np.asarray(Image.open(d / "source.png").convert("RGB"))
    z_true = np.load(d / "z.npy")
    zmin, zmax = float(z_true.min()), float(z_true.max())
    z = scene_depth(1.0 / z_true, DepthMapping(depth_range=zmax / zmin, lo_percentile=0, hi_percentile=100, edge_snap=False))
    assert np.allclose(z * zmin, z_true, rtol=1e-4)   # exact recovery of geometry up to scale
    h, w = z.shape
    k = Intrinsics.from_diagonal_fov(w, h, meta["diagonal_fov_deg"])
    mesh = build_mesh(z, k, long_side=w, edge_threshold=0.08)
    out = {}
    for mv, info in meta["moves"].items():
        st = CameraState(**info["camera"])
        st = replace(st, tx=st.tx / zmin, ty=st.ty / zmin, tz=st.tz / zmin, pivot_z=st.pivot_z / zmin)
        r = render(mesh, src, k, st, w, h)
        gt = np.asarray(Image.open(d / f"target_{mv}.png").convert("RGB"))
        seen = np.asarray(Image.open(d / f"target_{mv}_seen.png")) > 127
        m = masks.build(r.valid, r.disoccluded, expand_px=0)
        both = r.valid & seen
        unseen = ~seen
        recall = float((m.mask & unseen).sum() / max(unseen.sum(), 1))
        iou = float((m.mask & unseen).sum() / max((m.mask | unseen).sum(), 1))
        false_valid = float((r.valid & unseen).sum() / (w * h))
        c = compare(r.rgb, gt, both)
        out[mv] = {"psnr_db_common_valid": c["psnr_db"], "ssim_common_valid": c["ssim"], "mae_common_valid": c["mae"],
                   "true_unseen_fraction": round(float(unseen.mean()), 5), "our_missing_fraction": round(float(m.mask.mean()), 5),
                   "mask_recall_of_unseen": round(recall, 4), "mask_iou": round(iou, 4), "false_valid_fraction": round(false_valid, 5)}
        run = OUT / "synthetic" / f"{scene}__{mv}"
        run.mkdir(parents=True, exist_ok=True)
        Image.fromarray(r.rgb).save(run / "raw_view.png")
        Image.fromarray(gt).save(run / "ground_truth_view.png")
        Image.fromarray((m.mask * 255).astype(np.uint8)).save(run / "mask.png")
        Image.fromarray((unseen * 255).astype(np.uint8)).save(run / "true_unseen.png")
        assert c["psnr_db"] is None or c["psnr_db"] > 24, (mv, out[mv])
        if unseen.mean() > 0.002:
            assert recall > 0.85, (mv, out[mv])
        assert false_valid < 0.01, (mv, out[mv])
    RESULTS[scene] = out
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "synthetic_groundtruth.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(RESULTS)
    p.write_text(json.dumps(prev, indent=1))
