"""Geometric reliability of a rendered view: which VALID pixels should not be trusted.

"Valid" (a rendered pixel exists) is not the same as "reliable" (the pixel shows the right surface).
These layers are diagnostics; only `tear_leak` has been tested against held-out ground truth
(scripts/v31_leak_heldout.py), and only it may be offered as an automatic repair suggestion.

tear_leak        A far surface seen THROUGH a tear in the mesh. Rejected (discontinuity) triangles are
                 not drawn; when two NEAR surfaces that were adjacent in the photo separate, the gap
                 between them should be unknown, but if a farther surface happens to lie behind the gap,
                 the z-buffer shows it as valid. Test: a rejected triangle covers the pixel AND even the
                 farthest of its three vertices is nearer than the visible surface by `margin`.
                 A silhouette skin (near edge -> wall) has its far vertex AT the wall, so it is not flagged.
stretched        Valid pixels drawn from triangles stretched beyond `stretch_warn` (relative area).
edge_source      Valid pixels whose source location lies within `edge_px` of a depth discontinuity in the
                 photo: the depth model blends layers there (bleeding), so these pixels may travel with
                 the wrong layer.
fragment         Small connected pieces of valid surface, separated from everything else by depth jumps or
                 holes in the target view (floating fragments).
grazing          Surfaces seen at a grazing angle in the target (|cos| < `grazing_cos` between the surface
                 normal and the viewing ray): orientation is poorly constrained there.
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import CameraState, Intrinsics, pose, project, world_to_camera
from .reconstruction import Mesh
from .visibility import rasterize

LAYERS = ("tear_leak", "stretched", "edge_source", "fragment", "grazing")


def _target_projection(mesh: Mesh, src: Intrinsics, cam: CameraState, width: int, height: int,
                       render_intr: Intrinsics | None = None):
    tgt = (render_intr or src).scaled(width, height, cam.zoom)
    r, c = pose(cam)
    pc = world_to_camera(mesh.vertices.astype(np.float64), r, c)
    x, y, z = project(pc, tgt)
    return x, y, z, pc


def tear_leak(mesh: Mesh, src: Intrinsics, cam: CameraState, width: int, height: int, valid: np.ndarray,
              depth: np.ndarray, margin: float = 0.25, render_intr: Intrinsics | None = None) -> np.ndarray:
    """Boolean H x W: valid pixels that show a far surface through a tear between near surfaces."""
    if len(mesh.rejected) == 0:
        return np.zeros_like(valid)
    x, y, z, _ = _target_projection(mesh, src, cam, width, height, render_intr)
    ras = rasterize(x, y, z, mesh.rejected, width, height)
    cov = ras.tri >= 0
    zfar = z[mesh.rejected].max(axis=1)
    far = np.where(cov, zfar[np.where(cov, ras.tri, 0)], np.inf)
    return valid & cov & np.isfinite(depth) & (depth > far * (1.0 + margin))


def maps(mesh: Mesh, src: Intrinsics, cam: CameraState, width: int, height: int, valid: np.ndarray,
         depth: np.ndarray, stretch: np.ndarray | None, source_z: np.ndarray, edge_threshold: float,
         render_intr: Intrinsics | None = None, *, margin: float = 0.25, stretch_warn: float = 2.0,
         edge_px: float = 2.0, fragment_frac: float = 0.002, grazing_cos: float = 0.2) -> dict[str, np.ndarray]:
    """All reliability layers for one view (boolean H x W each, subsets of `valid`)."""
    out: dict[str, np.ndarray] = {}
    out["tear_leak"] = tear_leak(mesh, src, cam, width, height, valid, depth, margin, render_intr)
    out["stretched"] = valid & (stretch > stretch_warn) if stretch is not None else np.zeros_like(valid)

    # where each target pixel came from in the photo (barycentric texture coordinates of the winner)
    x, y, z, pc = _target_projection(mesh, src, cam, width, height, render_intr)
    ras = rasterize(x, y, z, mesh.triangles, width, height)
    hit = ras.tri >= 0
    tri = mesh.triangles[np.where(hit, ras.tri, 0)]
    l0, l1 = ras.l0[..., None], ras.l1[..., None]
    uv = mesh.uvs[tri[..., 0]] * l0 + mesh.uvs[tri[..., 1]] * l1 + mesh.uvs[tri[..., 2]] * (1 - l0 - l1)
    sh, sw = source_z.shape
    iu = np.clip(np.round(uv[..., 0] * (sw - 1)).astype(int), 0, sw - 1)
    iv = np.clip(np.round(uv[..., 1] * (sh - 1)).astype(int), 0, sh - 1)
    zz = source_z
    jump = np.zeros(zz.shape, bool)
    rel = lambda a, b: np.abs(a - b) / np.maximum(np.minimum(a, b), 1e-6)  # noqa: E731
    jump[:, 1:] |= rel(zz[:, 1:], zz[:, :-1]) > edge_threshold
    jump[1:, :] |= rel(zz[1:, :], zz[:-1, :]) > edge_threshold
    dist = cv2.distanceTransform((~jump).astype(np.uint8), cv2.DIST_L2, 3)
    scale = width / sw  # source px -> target px
    out["edge_source"] = valid & hit & (dist[iv, iu] * scale <= edge_px)

    # floating fragments: split valid pixels at target depth jumps, keep small components
    d = np.where(valid, depth, np.inf).astype(np.float32)
    cut = np.zeros_like(valid)
    with np.errstate(invalid="ignore"):
        cut[:, 1:] |= rel(d[:, 1:], d[:, :-1]) > edge_threshold
        cut[1:, :] |= rel(d[1:, :], d[:-1, :]) > edge_threshold
    body = (valid & ~cut).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(body, connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < fragment_frac * width * height
    out["fragment"] = valid & small[lab]

    # grazing surfaces: normal of the winning triangle vs the viewing ray, in target camera space
    a, b, c = pc[tri[..., 0]], pc[tri[..., 1]], pc[tri[..., 2]]
    nrm = np.cross(b - a, c - a)
    ray = (a + b + c) / 3.0
    cosang = np.abs((nrm * ray).sum(-1)) / (np.linalg.norm(nrm, axis=-1) * np.linalg.norm(ray, axis=-1) + 1e-12)
    out["grazing"] = valid & hit & (cosang < grazing_cos)
    return out


COLOURS = {  # interface colours (TSQ palette), not confidence
    "tear_leak": (119, 27, 53),      # oxblood
    "stretched": (255, 184, 46),     # mustard
    "edge_source": (220, 200, 224),  # lilac
    "fragment": (161, 172, 89),      # olive
    "grazing": (23, 23, 23),         # ink
}


def visualize(rgb: np.ndarray, layers: dict[str, np.ndarray], alpha: float = 0.65) -> np.ndarray:
    """Photo dimmed to grey, each layer painted in its colour (later layers win: tear_leak last)."""
    g = rgb.mean(-1, keepdims=True).astype(np.float32)
    out = (0.35 * g + 0.65 * 235).repeat(3, -1)
    for name in ("grazing", "edge_source", "stretched", "fragment", "tear_leak"):
        m = layers.get(name)
        if m is not None and m.any():
            out[m] = (1 - alpha) * rgb[m] + alpha * np.array(COLOURS[name], np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
