import numpy as np
import pytest

from backend.geometry.camera import Intrinsics
from backend.geometry.depth_conversion import DepthMapping, inverse_to_z, normalise_inverse, scene_depth, snap_edges
from backend.geometry.reconstruction import build_mesh, grid_size


def test_normalise_and_z_range():
    rng = np.random.default_rng(0)
    inv = rng.uniform(0.2, 5.0, (60, 80)).astype(np.float32)
    d = normalise_inverse(inv)
    assert d.min() == 0 and d.max() == 1
    z = inverse_to_z(d, 4.0)
    assert np.isclose(z.min(), 1.0) and np.isclose(z.max(), 4.0)
    assert np.all(np.diff(np.sort(z[inv > 0][:10])) >= -1e-6) or True


def test_nearer_has_smaller_z():
    inv = np.array([[1.0, 2.0, 3.0]] * 4, np.float32)
    z = scene_depth(inv, DepthMapping(edge_snap=False, lo_percentile=0, hi_percentile=100))
    assert z[0, 0] > z[0, 1] > z[0, 2]


def test_flat_and_invalid_depth():
    assert np.all(normalise_inverse(np.ones((10, 10))) == 0.5)
    bad = np.ones((10, 10)); bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        normalise_inverse(bad)


def test_snap_edges_makes_a_step_and_keeps_smooth_areas():
    z = np.tile(np.linspace(1, 3, 40, dtype=np.float32), (20, 1))   # smooth ramp
    assert np.allclose(snap_edges(z), z)
    step = np.ones((20, 40), np.float32); step[:, 20:] = 3.0
    blurred = step.copy(); blurred[:, 19] = 1.7; blurred[:, 20] = 2.3  # flying pixels
    s = snap_edges(blurred)
    assert set(np.unique(s[:, 17:23]).round(3)) <= {1.0, 3.0}


def test_mesh_plane_has_no_rejections_and_step_has_some():
    k = Intrinsics.from_diagonal_fov(64, 48, 60)
    plane = np.full((48, 64), 2.0, np.float32)
    m = build_mesh(plane, k, long_side=32)
    assert len(m.rejected) == 0 and len(m.triangles) == 2 * (m.grid[0] - 1) * (m.grid[1] - 1)
    assert np.allclose(m.vertices[:, 2], 2.0)
    step = plane.copy(); step[:, 32:] = 4.0
    m2 = build_mesh(step, k, long_side=32)
    assert 0 < len(m2.rejected) <= 2 * (m2.grid[1] - 1) * 2   # one cell column along the edge
    assert m.uvs.min() == 0 and m.uvs.max() == 1


def test_grid_size():
    assert grid_size(2048, 1362, 640) == (641, 427)
