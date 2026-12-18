"""How much a camera move actually separates near from far: the quantity that opens holes.

A pure rotation (yaw / pitch / roll, zoom) moves every point on a viewing ray together - it can
reveal nothing behind an object. Only camera TRANSLATION (tx / ty / tz, and orbiting, which
translates the camera around the pivot) separates surfaces at different depths. We measure it
directly: for sampled scene points, the image displacement relative to where the same viewing
ray would land if it were infinitely far away (a rotation-only reference). The spread of that
displacement over the scene (P1..P99 per axis), as a fraction of the output width, is the
'parallax' of the move. Disocclusion width at a depth edge is bounded by it.

Same computation in frontend/src/camera.ts (parallaxOf), tested against a shared fixture.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .camera import CameraState, Intrinsics, pose

SAMPLES = 4096
# Thresholds (fraction of frame width) chosen from the visual sweep (scripts/parallax_sweep.py):
# mug clean to ~3 %, portrait to ~4.5 %, visible defects on both from 6 %. docs/ARCHITECTURE.md
CONSERVATIVE_MAX = 0.03   # up to here: conservative, small disocclusions
EXPERIMENTAL_MIN = 0.06   # beyond here: the UI labels the move EXPERIMENTAL


def sample_points(vertices: np.ndarray, n: int = SAMPLES) -> np.ndarray:
    step = max(1, len(vertices) // n)
    return vertices[::step].astype(np.float64)


def measure_points(pts: np.ndarray, intr: Intrinsics, cam: CameraState, width: int, height: int) -> dict:
    tgt = intr.scaled(width, height, cam.zoom)
    r, c = pose(cam)
    pc = (pts - c) @ r            # camera coordinates of the real points
    dc = pts @ r                  # same rays, infinitely far: rotation only
    ok = (pc[:, 2] > 1e-3) & (dc[:, 2] > 1e-6)
    behind = bool(ok.mean() < 0.9)  # the camera has moved into / past the scene
    if ok.sum() < 8:
        return {"fraction": 0.0, "px": 0.0, "translation": bool(np.linalg.norm(c) > 1e-9), "behind": True}
    px = tgt.fx * pc[ok, 0] / pc[ok, 2] - tgt.fx * dc[ok, 0] / dc[ok, 2]
    py = tgt.fy * pc[ok, 1] / pc[ok, 2] - tgt.fy * dc[ok, 1] / dc[ok, 2]
    sx = float(np.percentile(px, 99) - np.percentile(px, 1))
    sy = float(np.percentile(py, 99) - np.percentile(py, 1))
    spread = float(np.hypot(sx, sy))
    return {"fraction": round(spread / width, 5), "px": round(spread, 2), "translation": bool(np.linalg.norm(c) > 1e-9),
            "behind": behind}


def measure(mesh, intr: Intrinsics, cam: CameraState, width: int, height: int) -> dict:
    res = measure_points(sample_points(mesh.vertices), intr, cam, width, height)
    res["level"] = level(res["fraction"])
    return res


def level(fraction: float) -> str:
    if fraction <= 1e-4:
        return "NONE"
    if fraction <= CONSERVATIVE_MAX:
        return "CONSERVATIVE"
    if fraction < EXPERIMENTAL_MIN:
        return "MODERATE"
    return "EXPERIMENTAL"


def scale_to(direction: dict, target: float, pts: np.ndarray, intr: Intrinsics, width: int, height: int,
             pivot_z: float = 2.0, hi: float = 64.0) -> CameraState:
    """Scale a preset direction (e.g. {'tx': 1}) so the move's parallax equals `target`."""
    def state(k: float) -> CameraState:
        return replace(CameraState(pivot_z=pivot_z), **{key: val * k for key, val in direction.items()})

    def above(k: float) -> bool:
        m = measure_points(pts, intr, state(k), width, height)
        return m["behind"] or m["fraction"] >= target

    hi_k = 1.0 / 1024
    while not above(hi_k) and hi_k < hi:   # grow the bracket from a tiny move
        hi_k *= 2
    lo_k = hi_k / 2 if hi_k > 1.0 / 1024 else 0.0
    for _ in range(40):
        mid = 0.5 * (lo_k + hi_k)
        if above(mid):
            hi_k = mid
        else:
            lo_k = mid
    return state(0.5 * (lo_k + hi_k))


# Calibrated presets: a direction + a target parallax (fraction of frame width). Mirrored in
# frontend/src/camera.ts (PRESET_SPECS). v1 used fixed values (camera.ts PRESETS_V1), which on the
# a mug test photo meant 'Subtle orbit' = 13.8 % parallax.
PRESET_SPECS: dict[str, tuple[dict, float]] = {
    "Original": ({}, 0.0),
    "Move left": ({"tx": -1.0}, 0.02),
    "Move right": ({"tx": 1.0}, 0.02),
    # v1 'Higher' raised the camera AND tilted it up - both shift the scene the same way, so the frame
    # edge opened needlessly. v2: swing up around the subject, which stays centred.
    "Higher": ({"orbit_el": 1.0}, 0.02),
    "Lower": ({"orbit_el": -1.0}, 0.02),
    "Push in": ({"tz": 1.0}, 0.03),
    "Pull back": ({"tz": -1.0}, 0.03),
    "Subtle orbit": ({"orbit_az": 1.0, "orbit_el": 0.375}, 0.025),
    "Stress · experimental": ({"orbit_az": 1.0, "orbit_el": 0.3}, 0.09),
}


def calibrated_presets(mesh, intr: Intrinsics, pivot_z: float, specs: dict | None = None) -> dict[str, CameraState]:
    pts = sample_points(mesh.vertices)
    out = {}
    for name, (direction, target) in (specs or PRESET_SPECS).items():
        out[name] = CameraState(pivot_z=pivot_z) if target <= 0 else scale_to(direction, target, pts, intr, intr.width, intr.height, pivot_z)
    return out
