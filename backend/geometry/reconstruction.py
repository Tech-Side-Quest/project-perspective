"""Textured depth mesh with discontinuity-aware triangle rejection.

The mesh is a regular grid over the WHOLE image (vertices on pixel boundaries from
x = 0 to x = w), so the identity view covers every source pixel. Each grid cell gives
two triangles. A triangle whose vertices' depths differ by more than `edge_threshold`
(max Z / min Z - 1) spans a depth discontinuity: rendering it would stretch a
'rubber sheet' from the foreground over space the photo never saw. Those triangles are
REJECTED from the colour mesh and kept separately so the renderer can label the area
they would have covered as disoccluded (see masks.py).

Same algorithm in frontend/src/renderer/mesh.ts.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Intrinsics, backproject


@dataclass
class Mesh:
    vertices: np.ndarray      # V x 3 float32, world (= source camera) coordinates
    uvs: np.ndarray           # V x 2 float32, texture coords in [0, 1], v down
    triangles: np.ndarray     # T x 3 int32, kept (rendered with colour)
    rejected: np.ndarray      # R x 3 int32, discontinuity triangles (coverage only)
    grid: tuple[int, int]     # (gw, gh) vertices per row / column

    @property
    def stats(self) -> dict:
        return {"vertices": int(len(self.vertices)), "triangles": int(len(self.triangles)),
                "rejected_triangles": int(len(self.rejected)), "grid": list(self.grid)}


def grid_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(width, height)
    return max(2, round(width * s) + 1), max(2, round(height * s) + 1)


def build_mesh(z: np.ndarray, intr: Intrinsics, long_side: int = 640, edge_threshold: float = 0.08,
               edge_metric: str = "ratio") -> Mesh:
    """edge_metric 'ratio': reject when max Z / min Z - 1 > edge_threshold (v1).
    'inverse': reject when max(1/Z) - min(1/Z) > edge_threshold * (1/Z_near) - i.e. by the PARALLAX the
    step would open (disocclusion width = f * baseline * delta(1/Z)); Z_near = 1 here."""
    h, w = z.shape
    if (w, h) != (intr.width, intr.height):
        raise ValueError("depth map and intrinsics disagree on size")
    gw, gh = grid_size(w, h, long_side)
    xs = np.linspace(0, w, gw, dtype=np.float32)
    ys = np.linspace(0, h, gh, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    # Sample depth at the vertex positions (pixel-centre convention: subtract 0.5).
    # Nearest sampling keeps discontinuities sharp; interpolation would invent mid depths.
    zs = cv2.remap(z, np.clip(gx - 0.5, 0, w - 1), np.clip(gy - 0.5, 0, h - 1), cv2.INTER_NEAREST)
    verts = backproject(gx.ravel(), gy.ravel(), zs.ravel(), intr).astype(np.float32)
    uvs = np.stack([gx.ravel() / w, gy.ravel() / h], 1).astype(np.float32)

    idx = np.arange(gw * gh, dtype=np.int32).reshape(gh, gw)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    tz = zs.ravel()[tris]
    if edge_metric == "inverse":
        iz = 1.0 / np.maximum(tz, 1e-6)
        bad = (iz.max(1) - iz.min(1)) > edge_threshold
    elif edge_metric == "ratio":
        bad = tz.max(1) / np.maximum(tz.min(1), 1e-6) > (1.0 + edge_threshold)
    else:
        raise ValueError(f"unknown edge metric {edge_metric!r}")
    return Mesh(verts, uvs, tris[~bad], tris[bad], (gw, gh))
