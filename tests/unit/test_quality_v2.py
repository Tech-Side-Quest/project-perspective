"""EP.004 quality correction: depth upsampling, stretch, masks, LaMa context, crop chaining, parallax."""
from dataclasses import asdict
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.geometry import depth_refine, masks, parallax
from backend.geometry.camera import CameraState, Intrinsics
from backend.geometry.reconstruction import build_mesh
from backend.geometry.visibility import render
from backend.services import pipeline as P


def step_scene(h0=60, w0=80, k=3):
    """Native-resolution 'network output' with a hard step (near square on far plane) and a photo
    k times larger whose colour edge sits exactly on the same boundary."""
    native = np.full((h0, w0), 1.0, np.float32)
    native[15:45, 20:50] = 5.0
    rgb = np.full((h0 * k, w0 * k, 3), 200, np.uint8)
    rgb[15 * k:45 * k, 20 * k:50 * k] = (40, 90, 160)
    return native, rgb


def between(up, lo=1.0, hi=5.0, tol=0.1):
    return ((up > lo + tol * (hi - lo)) & (up < hi - tol * (hi - lo))).sum()


def test_bicubic_rings_and_ramps_step_does_not():
    native, rgb = step_scene()
    bic = depth_refine.upsample(native, rgb, "bicubic")
    step = depth_refine.upsample(native, rgb, "step")
    assert bic.max() > 5.05 or bic.min() < 0.95          # v1: overshoot (flying pixels beyond both surfaces)
    assert between(bic) > 100                             # v1: a ramp of in-between depths
    assert between(step) == 0                             # v2: a clean two-level step
    assert step.max() <= 5.0 + 1e-4 and step.min() >= 1.0 - 1e-4


def test_step_boundary_follows_the_photo_edge():
    native, rgb = step_scene()
    step = depth_refine.upsample(native, rgb, "step")
    near = step > 3
    true = np.zeros_like(near); true[45:135, 60:150] = True
    assert (near != true).mean() < 0.002


def test_step_leaves_smooth_surfaces_alone():
    native = np.tile(np.linspace(1, 3, 80, dtype=np.float32), (60, 1))   # a smooth slope, no discontinuity
    rgb = np.full((180, 240, 3), 128, np.uint8)
    assert np.allclose(depth_refine.upsample(native, rgb, "step"), depth_refine.upsample(native, rgb, "bilinear"), atol=1e-5)


def test_step_keeps_thin_structures_at_their_depth():
    native = np.full((60, 80), 1.0, np.float32)
    native[:, 40] = 5.0                       # a one-pixel-wide pole in the network output
    rgb = np.full((180, 240, 3), 200, np.uint8)
    rgb[:, 120:123] = 30
    up = depth_refine.upsample(native, rgb, "step")
    assert up[:, 118:125].max(1).min() > 4.5  # still at the pole's depth, not averaged into the background


def test_masks_v2_options():
    h, w = 60, 80
    valid = np.ones((h, w), bool); valid[20:40, 30:40] = False          # a hole
    depth = np.full((h, w), 4.0, np.float32); depth[:, :30] = 1.0       # foreground left of the hole
    depth[~valid] = np.inf
    stretch = np.ones((h, w), np.float32); stretch[5:8, 60:70] = 3.0     # a distorted strip
    v1 = masks.build(valid, ~valid, 2)
    v2 = masks.build(valid, ~valid, 2, depth=depth, stretch=stretch, artifact_stretch=2.0, bg_only=True, context_px=6)
    assert (v1.categories[:, :30] == masks.SEAM).any()                  # v1 eats the foreground edge
    assert not (v2.categories[:, :30] == masks.SEAM).any()              # v2 grows into background only
    assert (v2.categories[20:40, 40:42] == masks.SEAM).all()
    assert (v2.categories[5:8, 60:70] == masks.BOUNDARY).all() and v2.mask[5:8, 60:70].all()
    assert v2.stats["boundary_fraction"] > 0
    ctx = v2.context_exclude
    assert ctx[:, :30].any() and not ctx[:, 30:].any()                  # only nearby foreground is hidden
    assert not (ctx & v2.mask).any()                                    # and it is never part of the write mask


class FakeLama:
    fixed, size = False, (512, 512)

    def __init__(self):
        self.calls = []

    def inpaint(self, rgb, mask):
        self.calls.append(mask.copy())
        out = rgb.copy()
        out[mask] = (255, 0, 255)
        return SimpleNamespace(rgb=out, inference_ms=1.0, model_input=rgb.shape[1::-1])


def test_run_crops_hides_context_and_never_writes_it(monkeypatch):
    rgb = np.full((100, 100, 3), 50, np.uint8)
    mask = np.zeros((100, 100), bool); mask[40:60, 40:60] = True
    hide = np.zeros_like(mask); hide[40:60, 30:40] = True
    m = FakeLama()
    out, _, _ = P.run_crops(m, rgb, mask, hide)
    assert m.calls[0][40:60, 30:40].all()                               # the model did not see the foreground
    assert (out[hide] == 50).all() and (out[mask] == (255, 0, 255)).all()


def test_run_crops_chaining(monkeypatch):
    from backend.processing import compositing
    rgb = np.full((100, 100, 3), 50, np.uint8)
    mask = np.zeros((100, 100), bool); mask[10:90, 45:55] = True
    crops = [compositing.Crop(0, 0, 100, 60), compositing.Crop(0, 40, 100, 100)]
    monkeypatch.setattr(compositing, "plan_crops", lambda *a, **k: crops)
    m = FakeLama()
    P.run_crops(m, rgb, mask, None, chain_crops=True)
    assert not m.calls[1][0:20].any()                                   # rows 40-59 were filled by crop 1: context now
    m2 = FakeLama()
    P.run_crops(m2, rgb, mask, None, chain_crops=False)
    assert m2.calls[1][0:20].any()                                      # v1 regenerated them (seams)


def test_parallax_rotation_is_zero_translation_is_not():
    k = Intrinsics.from_diagonal_fov(400, 300, 60)
    rng = np.random.default_rng(1)
    z = 1 + 3 * rng.uniform(size=500)
    u, v = rng.uniform(0, 400, 500), rng.uniform(0, 300, 500)
    pts = np.stack([(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z], 1)
    assert parallax.measure_points(pts, k, CameraState(yaw=10, pitch=-5, roll=3, zoom=1.3), 400, 300)["fraction"] < 1e-9
    assert parallax.measure_points(pts, k, CameraState(tx=0.05), 400, 300)["fraction"] > 0.01
    for name, (d, t) in parallax.PRESET_SPECS.items():
        if t > 0:
            st = parallax.scale_to(d, t, pts, k, 400, 300, 2.0)
            assert abs(parallax.measure_points(pts, k, st, 400, 300)["fraction"] - t) < 2e-4, name


def test_relative_stretch_is_one_for_undistorted_surfaces():
    z = np.full((60, 80), 2.0, np.float32)
    k = Intrinsics.from_diagonal_fov(80, 60, 60)
    mesh = build_mesh(z, k, 80)
    tex = np.zeros((60, 80, 3), np.uint8)
    for cam in (CameraState(), CameraState(tz=0.3), CameraState(tx=0.1)):
        r = render(mesh, tex, k, cam, 80, 60)
        assert np.allclose(r.stretch[r.valid], 1.0, atol=0.03)


def test_v1_profile_reproduces_the_original_settings():
    p = P.SceneParams.profile("v1")
    assert (p.depth_upsampling, p.stretch_metric, p.stretch_max, p.artifact_stretch, p.bg_only_seam, p.context_px, p.chain_crops, p.edge_snap) == \
        ("bicubic", "raw", 1.6, None, False, 0, False, True)
    with pytest.raises(P.PipelineError):
        P.SceneParams(depth_upsampling="nope").validate()
    assert asdict(P.SceneParams.profile("v2")) == asdict(P.SceneParams())


def test_v2_defaults_are_the_measured_choice():
    """Pinned to the ablation decision (docs/ARCHITECTURE.md): step depth, relative stretch 1.6,
    boundary mask at 3x, background-only seam, crop chaining; edge snapping and context exclusion OFF."""
    p = P.SceneParams.profile("v2")
    assert (p.depth_upsampling, p.stretch_metric, p.stretch_max) == ("step", "relative", 1.6)
    assert (p.artifact_stretch, p.bg_only_seam, p.chain_crops) == (3.0, True, True)
    assert (p.edge_snap, p.context_px, p.supersample) == (False, 0, 1)
    assert P.SceneParams.profile("v2", context_px=12).validate().context_px == 12
