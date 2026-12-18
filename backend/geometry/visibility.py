"""Reference novel-view renderer: triangle rasterisation with a z-buffer (NumPy).

This is the renderer used for final renders, exports, AI-repair inputs and tests.
The browser preview (frontend/src/renderer) draws the SAME mesh with the SAME camera
maths in WebGL; tests/e2e compares the two.

Per output pixel (centre at (i + 0.5, j + 0.5)) we find the nearest covering triangle
(z-buffer: smallest camera-space depth wins, never an average), interpolate its texture
coordinates perspective-correctly and sample the source photo bilinearly.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraState, Intrinsics, pose, project, world_to_camera
from .reconstruction import Mesh

NEAR = 1e-3
STRETCH_MAX = 1.6  # v1: a discontinuity triangle stays textured while its RELATIVE area <= this (see relative_stretch)
CHUNK = 6_000_000  # candidate pixels processed per batch (bounds peak memory)


@dataclass
class Raster:
    tri: np.ndarray     # H x W int32, winning triangle index or -1
    l0: np.ndarray      # H x W float32 perspective-correct barycentrics of the winner
    l1: np.ndarray
    depth: np.ndarray   # H x W float32 camera-space z of the winner (inf where empty)


def rasterize(x: np.ndarray, y: np.ndarray, z: np.ndarray, tris: np.ndarray, width: int, height: int) -> Raster:
    tri_out = np.full(width * height, -1, np.int32)
    l0_out = np.zeros(width * height, np.float32)
    l1_out = np.zeros(width * height, np.float32)
    zbuf = np.full(width * height, np.inf, np.float32)
    if len(tris) == 0:
        return Raster(tri_out.reshape(height, width), l0_out.reshape(height, width), l1_out.reshape(height, width), zbuf.reshape(height, width))
    tid_all = np.arange(len(tris), dtype=np.int64)
    zt = z[tris]
    ok = (zt > NEAR).all(1)  # triangles crossing behind the camera are dropped, not clipped
    tris, tid_all = tris[ok], tid_all[ok]
    xs, ys, zs = x[tris].astype(np.float64), y[tris].astype(np.float64), z[tris].astype(np.float64)
    ix0 = np.maximum(np.ceil(xs.min(1) - 0.5), 0).astype(np.int64)
    ix1 = np.minimum(np.floor(xs.max(1) - 0.5), width - 1).astype(np.int64)
    iy0 = np.maximum(np.ceil(ys.min(1) - 0.5), 0).astype(np.int64)
    iy1 = np.minimum(np.floor(ys.max(1) - 0.5), height - 1).astype(np.int64)
    bw, bh = ix1 - ix0 + 1, iy1 - iy0 + 1
    area = (xs[:, 1] - xs[:, 0]) * (ys[:, 2] - ys[:, 0]) - (xs[:, 2] - xs[:, 0]) * (ys[:, 1] - ys[:, 0])
    live = (bw > 0) & (bh > 0) & (np.abs(area) > 1e-12)
    sel = np.nonzero(live)[0]
    counts = (bw * bh)[sel]
    start = 0
    while start < len(sel):
        # take as many triangles as fit in one chunk of candidate pixels
        csum = np.cumsum(counts[start:])
        end = start + max(1, int(np.searchsorted(csum, CHUNK, side="right")))
        idx = sel[start:end]
        cnt = counts[start:end]
        rep = np.repeat(np.arange(len(idx)), cnt)
        local = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        t = idx[rep]
        px = ix0[t] + local % bw[t]
        py = iy0[t] + local // bw[t]
        cx, cy = px + 0.5, py + 0.5
        X, Y, A = xs[t], ys[t], area[t]
        w0 = ((X[:, 1] - cx) * (Y[:, 2] - cy) - (X[:, 2] - cx) * (Y[:, 1] - cy)) / A
        w1 = ((X[:, 2] - cx) * (Y[:, 0] - cy) - (X[:, 0] - cx) * (Y[:, 2] - cy)) / A
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
        if inside.any():
            t, px, py, w0, w1, w2 = t[inside], px[inside], py[inside], w0[inside], w1[inside], w2[inside]
            Z = zs[t]
            q0, q1, q2 = w0 / Z[:, 0], w1 / Z[:, 1], w2 / Z[:, 2]
            iz = q0 + q1 + q2
            depth = 1.0 / iz
            pix = py * width + px
            order = np.lexsort((depth, pix))
            pix_o = pix[order]
            first = np.ones(len(order), bool)
            first[1:] = pix_o[1:] != pix_o[:-1]
            win = order[first]
            p = pix[win]
            closer = depth[win] < zbuf[p]
            win, p = win[closer], p[closer]
            zbuf[p] = depth[win]
            tri_out[p] = tid_all[t[win]]
            l0_out[p] = (q0[win] / iz[win]).astype(np.float32)
            l1_out[p] = (q1[win] / iz[win]).astype(np.float32)
        start = end
    return Raster(tri_out.reshape(height, width), l0_out.reshape(height, width), l1_out.reshape(height, width), zbuf.reshape(height, width))


@dataclass
class RenderResult:
    rgb: np.ndarray          # H x W x 3 uint8 (black where invalid)
    valid: np.ndarray        # H x W bool, covered by kept geometry
    disoccluded: np.ndarray  # H x W bool, NOT valid but covered by a rejected discontinuity triangle
    depth: np.ndarray        # H x W float32 z-buffer (inf where empty)
    intrinsics: Intrinsics
    stretch: np.ndarray | None = None  # H x W float32 RELATIVE stretch of the winning triangle (1 = undistorted)


def stretch_ratio(x: np.ndarray, y: np.ndarray, mesh: Mesh, tris: np.ndarray, src: Intrinsics, tgt: Intrinsics) -> np.ndarray:
    """Projected area of each triangle / its area in the source photo (scaled to target pixels).

    1.0 at the identity view. A discontinuity triangle whose ratio grows is being stretched
    over space the source camera never observed."""
    def area(px, py):
        return 0.5 * np.abs((px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (px[:, 2] - px[:, 0]) * (py[:, 1] - py[:, 0]))
    uv = mesh.uvs[tris].astype(np.float64)
    a_src = area(uv[..., 0] * src.width, uv[..., 1] * src.height) * (tgt.fx / src.fx) ** 2
    return area(x[tris], y[tris]) / np.maximum(a_src, 1e-12)


def relative_stretch(x, y, z, mesh: Mesh, tris: np.ndarray, src: Intrinsics, tgt: Intrinsics) -> np.ndarray:
    """stretch_ratio divided by the magnification a surface at that depth legitimately gets,
    (Z_source / Z_target)^2: a push-in that enlarges near objects is not distortion, a triangle
    pulled across a depth discontinuity is."""
    zs = mesh.vertices[tris, 2].astype(np.float64).mean(1)
    zt = np.maximum(z[tris].mean(1), 1e-6)
    return stretch_ratio(x, y, mesh, tris, src, tgt) / (zs / zt) ** 2


def render(mesh: Mesh, texture: np.ndarray, src: Intrinsics, state: CameraState, width: int, height: int,
           stretch_max: float = STRETCH_MAX, supersample: int = 1, stretch_metric: str = "relative") -> RenderResult:
    """stretch_metric 'raw' reproduces v1 exactly (area ratio without the depth-magnification correction)."""
    if supersample > 1:
        return _render_ss(mesh, texture, src, state, width, height, stretch_max, supersample, stretch_metric)
    tgt = src.scaled(width, height, state.zoom)
    r, c = pose(state)
    cam = world_to_camera(mesh.vertices.astype(np.float64), r, c)
    x, y, z = project(cam, tgt)
    if len(mesh.rejected):
        fn = relative_stretch if stretch_metric == "relative" else (lambda x, y, z, m, t, s_, g: stretch_ratio(x, y, m, t, s_, g))
        ok = fn(x, y, z, mesh, mesh.rejected, src, tgt) <= stretch_max
        drawn, gaps = np.concatenate([mesh.triangles, mesh.rejected[ok]]), mesh.rejected[~ok]
    else:
        drawn, gaps = mesh.triangles, mesh.rejected
    ras = rasterize(x, y, z, drawn, width, height)
    valid = ras.tri >= 0
    rgb = np.zeros((height, width, 3), np.uint8)
    if valid.any():
        # prefilter the texture when the output samples it much more coarsely (avoids aliasing)
        k = min(1.0, tgt.fx / src.fx)
        if k < 0.9:
            texture = cv2.resize(texture, (max(1, round(texture.shape[1] * k)), max(1, round(texture.shape[0] * k))), interpolation=cv2.INTER_AREA)
        tri = drawn[ras.tri[valid]]
        l0, l1 = ras.l0[valid], ras.l1[valid]
        l2 = 1.0 - l0 - l1
        uv = mesh.uvs[tri[:, 0]] * l0[:, None] + mesh.uvs[tri[:, 1]] * l1[:, None] + mesh.uvs[tri[:, 2]] * l2[:, None]
        th, tw = texture.shape[:2]
        mapx = np.zeros((height, width), np.float32)
        mapy = np.zeros((height, width), np.float32)
        mapx[valid] = uv[:, 0] * tw - 0.5
        mapy[valid] = uv[:, 1] * th - 0.5
        sampled = cv2.remap(texture, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rgb[valid] = sampled[valid]
    rej = rasterize(x, y, z, gaps, width, height).tri >= 0 if len(gaps) else np.zeros_like(valid)
    stretch = np.ones((height, width), np.float32)
    if valid.any():
        rel = relative_stretch(x, y, z, mesh, drawn, src, tgt).astype(np.float32)
        stretch[valid] = rel[ras.tri[valid]]
    return RenderResult(rgb, valid, rej & ~valid, ras.depth, tgt, stretch)


def _render_ss(mesh, texture, src, state, width, height, stretch_max, k, stretch_metric) -> RenderResult:
    """Supersampled render: k x k samples per pixel, colour averaged over the VALID samples only
    (so silhouettes against holes are not darkened); a pixel is valid when at least half its
    samples are. Anti-aliases occlusion edges at k^2 the rasterisation cost."""
    hi = render(mesh, texture, src, state, width * k, height * k, stretch_max, 1, stretch_metric)
    tgt = src.scaled(width, height, state.zoom)
    v = hi.valid.reshape(height, k, width, k).astype(np.float32)
    cnt = v.sum((1, 3))
    rgb = (hi.rgb.reshape(height, k, width, k, 3).astype(np.float32) * v[..., None]).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
    valid = cnt >= (k * k) / 2
    rgb = np.where(valid[..., None], rgb + 0.5, 0).astype(np.uint8)
    dis = hi.disoccluded.reshape(height, k, width, k).mean((1, 3)) > 0.25
    depth = np.where(hi.valid, hi.depth, np.inf).reshape(height, k, width, k).min((1, 3))
    stretch = hi.stretch.reshape(height, k, width, k).max((1, 3))
    return RenderResult(rgb, valid, dis & ~valid, depth.astype(np.float32), tgt, stretch.astype(np.float32))
