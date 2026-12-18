"""Pinhole cameras and the virtual-camera pose.

CONVENTIONS (identical in frontend/src/renderer/camera.ts; tested against a shared fixture)
  * World space = the SOURCE camera's frame, OpenCV style: +x right, +y DOWN, +z forward.
    The source camera sits at the origin with identity rotation.
  * Continuous image coordinates: pixel (i, j) covers [i, i+1] x [j, j+1]; its centre
    is (i + 0.5, j + 0.5). The principal point defaults to (w/2, h/2).
  * Scene units are arbitrary: the nearest estimated surface is at Z = 1. Nothing is metric.
  * A pose is (R, C): R maps camera axes to world axes (columns = camera x/y/z in world),
    C is the camera centre in world. world -> camera: Xc = R^T (Xw - C).

USER-FACING CAMERA STATE (all optional, zero = source viewpoint)
  tx, ty, tz   translation in the camera's own frame, in scene units.
               tx > 0 moves RIGHT, ty > 0 moves UP, tz > 0 moves FORWARD (push in).
  yaw, pitch, roll (degrees) rotate the camera in place.
               yaw > 0 turns RIGHT, pitch > 0 tilts UP, roll > 0 rolls clockwise (as seen by the viewer).
  orbit_az, orbit_el (degrees) swing the camera around the pivot P = (0, 0, pivot_z)
               on the source optical axis, keeping P centred. az > 0 swings RIGHT, el > 0 swings UP.
  zoom         focal-length multiplier of the TARGET camera (optics only; the camera does not move).
Order: orbit, then translate in the orbited frame, then rotate in place.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @staticmethod
    def from_diagonal_fov(width: int, height: int, diag_fov_deg: float) -> "Intrinsics":
        f = (math.hypot(width, height) / 2) / math.tan(math.radians(diag_fov_deg) / 2)
        return Intrinsics(f, f, width / 2, height / 2, width, height)

    def scaled(self, width: int, height: int, zoom: float = 1.0) -> "Intrinsics":
        """Same field of view at another output size; zoom multiplies the focal length."""
        sx, sy = width / self.width, height / self.height
        return Intrinsics(self.fx * sx * zoom, self.fy * sy * zoom, self.cx * sx, self.cy * sy, width, height)

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    def horizontal_fov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / (2 * self.fx)))


@dataclass
class CameraState:
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    orbit_az: float = 0.0
    orbit_el: float = 0.0
    pivot_z: float = 2.0
    zoom: float = 1.0

    def key(self) -> str:
        """Canonical string identifying this state (used to tie results to a viewpoint)."""
        return ",".join(f"{k}={v:.5f}" for k, v in sorted(asdict(self).items()))

    def is_identity(self, eps: float = 1e-9) -> bool:
        d = asdict(self)
        return all(abs(d[k]) < eps for k in ("tx", "ty", "tz", "yaw", "pitch", "roll", "orbit_az", "orbit_el")) and abs(self.zoom - 1) < eps


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def pose(state: CameraState) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, C) for the target camera. See the module docstring for conventions.

    In this y-down frame rot_y(+a) turns the forward axis toward +x (right) and
    rot_x(+a) turns it toward -y (up). Orbiting moves the camera the opposite way to
    where it then looks, hence the negative signs inside r_orbit.
    """
    pivot = np.array([0.0, 0.0, state.pivot_z])
    r_orbit = rot_y(-state.orbit_az) @ rot_x(-state.orbit_el)
    c0 = pivot + r_orbit @ (-pivot)          # swing the rig around the pivot
    local_t = np.array([state.tx, -state.ty, state.tz])
    c = c0 + r_orbit @ local_t
    r = r_orbit @ rot_y(state.yaw) @ rot_x(state.pitch) @ rot_z(state.roll)
    return r, c


def world_to_camera(points: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (points - c) @ r  # == (R^T (X - C))^T for row vectors


def project(points_cam: np.ndarray, intr: Intrinsics) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera-space points -> continuous pixel coordinates (x, y) and depth z."""
    z = points_cam[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    x = intr.fx * points_cam[:, 0] / safe + intr.cx
    y = intr.fy * points_cam[:, 1] / safe + intr.cy
    return x, y, z


def backproject(x: np.ndarray, y: np.ndarray, z: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Continuous pixel coordinates + positive depth -> source-camera (= world) points."""
    return np.stack([(x - intr.cx) * z / intr.fx, (y - intr.cy) * z / intr.fy, z], axis=-1)
