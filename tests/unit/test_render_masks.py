import numpy as np

from backend.geometry import masks
from backend.geometry.camera import CameraState, Intrinsics
from backend.geometry.reconstruction import build_mesh
from backend.geometry.visibility import rasterize, render, stretch_ratio
from backend.geometry.camera import pose, project, world_to_camera
from backend.processing.metrics import compare


def textured(h=120, w=160, seed=1):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    import cv2
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def test_identity_reproduces_the_photo():
    h, w = 120, 160
    tex = textured(h, w)
    z = np.full((h, w), 2.0, np.float32); z[30:90, 40:100] = 1.0   # box in front of a wall
    k = Intrinsics.from_diagonal_fov(w, h, 60)
    mesh = build_mesh(z, k, long_side=160)
    r = render(mesh, tex, k, CameraState(), w, h)
    assert r.valid.all() and not r.disoccluded.any()
    m = compare(r.rgb, tex)
    assert m["psnr_db"] is None or m["psnr_db"] > 40


def test_zbuffer_nearest_wins():
    x = np.array([0, 10, 0, 0, 10, 0], float); y = np.array([0, 0, 10, 0, 0, 10], float)
    z = np.array([2, 2, 2, 1, 1, 1], float)
    tris = np.array([[0, 1, 2], [3, 4, 5]])
    ras = rasterize(x, y, z, tris, 10, 10)
    assert (ras.tri[ras.tri >= 0] == 1).all()
    assert np.allclose(ras.depth[ras.tri >= 0], 1.0)


def test_moving_reveals_disocclusion_behind_foreground():
    h, w = 120, 160
    tex = textured(h, w)
    z = np.full((h, w), 3.0, np.float32); z[30:90, 60:100] = 1.0
    k = Intrinsics.from_diagonal_fov(w, h, 60)
    mesh = build_mesh(z, k, long_side=160)
    r = render(mesh, tex, k, CameraState(tx=0.1), w, h)
    assert r.disoccluded.sum() > 50
    res = masks.build(r.valid, r.disoccluded, expand_px=1)
    assert res.stats["disoccluded_fraction"] > 0 and res.stats["out_of_frame_fraction"] > 0
    assert res.mask[~r.valid].all()                     # every invalid pixel is masked
    assert (res.categories[res.mask & r.valid] == masks.SEAM).all()


def test_stretch_ratio_is_one_at_identity():
    h, w = 60, 80
    z = np.full((h, w), 3.0, np.float32); z[:, 40:] = 1.0
    k = Intrinsics.from_diagonal_fov(w, h, 60)
    mesh = build_mesh(z, k, long_side=80)
    r, c = pose(CameraState())
    x, y, _ = project(world_to_camera(mesh.vertices.astype(float), r, c), k)
    assert np.allclose(stretch_ratio(x, y, mesh, mesh.rejected, k, k), 1.0, atol=1e-4)


def test_mask_levels_and_small_gaps():
    valid = np.ones((100, 100), bool)
    valid[50, 50] = False                       # a crack: small gap
    res = masks.build(valid, np.zeros_like(valid), expand_px=0)
    assert res.categories[50, 50] == masks.SMALL_GAP and res.stats["synthesis_level"] == "LOW"
    valid[:, :10] = False
    res = masks.build(valid, np.zeros_like(valid), expand_px=0)
    assert res.stats["synthesis_level"] == "MODERATE" and res.categories[5, 0] == masks.OUT_OF_FRAME
    valid[:, :20] = False
    assert masks.build(valid, np.zeros_like(valid), 0).stats["synthesis_level"] == "HIGH"
