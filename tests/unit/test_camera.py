import json

import numpy as np
import pytest

from backend.geometry.camera import CameraState, Intrinsics, backproject, pose, project, world_to_camera
from tests.conftest import ROOT


def test_identity_pose():
    r, c = pose(CameraState())
    assert np.allclose(r, np.eye(3)) and np.allclose(c, 0)


def test_projection_roundtrip():
    k = Intrinsics.from_diagonal_fov(1200, 800, 60)
    x, y = np.array([0.5, 600.0, 1199.5]), np.array([0.5, 400.0, 799.5])
    z = np.array([1.0, 2.5, 4.0])
    px, py, pz = project(backproject(x, y, z, k), k)
    assert np.allclose(px, x) and np.allclose(py, y) and np.allclose(pz, z)


def test_principal_point_is_image_centre():
    k = Intrinsics.from_diagonal_fov(1000, 600, 70)
    assert (k.cx, k.cy) == (500, 300)
    assert k.scaled(500, 300).cx == 250


@pytest.mark.parametrize("state,axis,sign", [
    (CameraState(tx=0.1), 0, -1),   # camera right -> points move left
    (CameraState(ty=0.1), 1, +1),   # camera up -> points move down the image
])
def test_translation_signs(state, axis, sign):
    k = Intrinsics.from_diagonal_fov(1000, 1000, 60)
    p = np.array([[0.0, 0.0, 2.0]])
    r, c = pose(state)
    out = project(world_to_camera(p, r, c), k)
    assert np.sign(out[axis][0] - 500) == sign


def test_rotation_signs():
    k = Intrinsics.from_diagonal_fov(1000, 1000, 60)
    p = np.array([[0.0, 0.0, 2.0]])
    for st, axis, sign in [(CameraState(yaw=5), 0, -1), (CameraState(pitch=5), 1, +1)]:
        r, c = pose(st)  # turning right / up makes a straight-ahead point move left / down
        assert np.sign(project(world_to_camera(p, r, c), k)[axis][0] - 500) == sign


def test_orbit_keeps_pivot_centred():
    k = Intrinsics.from_diagonal_fov(1000, 1000, 60)
    st = CameraState(orbit_az=12, orbit_el=-6, pivot_z=3.0)
    r, c = pose(st)
    x, y, _ = project(world_to_camera(np.array([[0, 0, 3.0]]), r, c), k)
    assert abs(x[0] - 500) < 1e-9 and abs(y[0] - 500) < 1e-9
    assert np.isclose(np.linalg.norm(c - [0, 0, 3.0]), 3.0)


def test_fixture_matches_reference():
    """The TS camera is tested against this fixture; make sure it is current."""
    fx = json.loads((ROOT / "tests" / "fixtures" / "camera_cases.json").read_text())
    pts = np.array(fx["points"])
    for case in fx["cases"]:
        st = CameraState(**case["state"])
        r, c = pose(st)
        assert np.allclose(r, case["R"]) and np.allclose(c, case["C"])
        k = Intrinsics(**fx["intrinsics"]).scaled(800, 533, st.zoom)
        out = np.stack(project(world_to_camera(pts, r, c), k), 1)
        assert np.allclose(out, case["projected"])


def test_state_key_changes_with_state():
    assert CameraState().key() != CameraState(tx=1e-4).key()
    assert CameraState().is_identity() and not CameraState(zoom=1.1).is_identity()
