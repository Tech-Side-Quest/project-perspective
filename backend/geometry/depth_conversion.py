"""Relative inverse depth -> positive scene-space Z.

Depth Anything V2 predicts affine-invariant INVERSE depth D (larger = nearer) with an
unknown scale and shift. We normalise D robustly between two percentiles,

    d = clip((D - P_lo) / (P_hi - P_lo), 0, 1)        (1 = nearest, 0 = farthest)

and map it to depth with a bounded near/far ratio r = Z_far / Z_near ("depth range"):

    1/Z = 1/r + d * (1 - 1/r)   =>   Z = 1 / (a*d + b),  a = 1 - 1/r,  b = 1/r

so Z is always in [1, r]: no division by zero, no negative depth and no runaway far
plane (sky and the farthest 2 % share Z = r). Units are arbitrary: Z = 1 is the
nearest surface, nothing here is metres. See docs/ARCHITECTURE.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DepthMapping:
    depth_range: float = 4.0      # Z_far / Z_near, the "depth strength" control
    lo_percentile: float = 2.0
    hi_percentile: float = 98.0
    edge_snap: bool = True        # sharpen blurred depth discontinuities (see snap_edges)


def normalise_inverse(inv: np.ndarray, lo_p: float = 2.0, hi_p: float = 98.0) -> np.ndarray:
    inv = inv.astype(np.float32)
    if not np.isfinite(inv).all():
        raise ValueError("depth contains non-finite values")
    lo, hi = np.percentile(inv, [lo_p, hi_p])
    if hi - lo < 1e-8:  # flat prediction: treat as a single plane
        return np.full_like(inv, 0.5)
    return np.clip((inv - lo) / (hi - lo), 0.0, 1.0)


def inverse_to_z(d: np.ndarray, depth_range: float) -> np.ndarray:
    r = float(max(depth_range, 1.0001))
    a, b = 1.0 - 1.0 / r, 1.0 / r
    return (1.0 / (a * d + b)).astype(np.float32)


def snap_edges(z: np.ndarray, radius: int = 2, rel_jump: float = 0.12) -> np.ndarray:
    """Remove 'flying pixels' that interpolation leaves across depth discontinuities.

    A discontinuity is where depth jumps by more than `rel_jump` (relative) between
    neighbouring pixels (3x3). Only within `radius` of such a jump does each pixel snap to
    the nearer of its local (2*radius+1)^2 min / max, so a blurred foreground/background
    ramp becomes a clean step the mesh builder can cut. Smooth slopes, even steep ones,
    are left unchanged.
    """
    k3 = np.ones((3, 3), np.uint8)
    jump = (cv2.dilate(z, k3) / np.maximum(cv2.erode(z, k3), 1e-6)) > (1 + rel_jump)
    if not jump.any():
        return z.astype(np.float32)
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    near_edge = cv2.dilate(jump.astype(np.uint8), k).astype(bool)
    zmin = cv2.erode(z, k)
    zmax = cv2.dilate(z, k)
    snapped = np.where(np.abs(z - zmin) <= np.abs(zmax - z), zmin, zmax)
    return np.where(near_edge, snapped, z).astype(np.float32)


def scene_depth(inv: np.ndarray, m: DepthMapping) -> np.ndarray:
    z = inverse_to_z(normalise_inverse(inv, m.lo_percentile, m.hi_percentile), m.depth_range)
    return snap_edges(z) if m.edge_snap else z
