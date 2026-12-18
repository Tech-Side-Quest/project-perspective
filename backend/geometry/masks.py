"""Missing-region masks derived from renderer validity (never drawn by hand).

Categories (uint8 codes, also used by the frontend overlay):
  0 VALID         reprojected source pixels
  1 DISOCCLUDED   newly exposed: behind a depth discontinuity, never seen by the source camera
  2 OUT_OF_FRAME  outside the source photo's field of view
  3 SMALL_GAP     tiny enclosed holes (rasterisation cracks), not real disocclusions
  4 SEAM          valid pixels added by the mask expansion (unreliable boundary band)
  5 BOUNDARY      valid pixels drawn by a triangle the move stretched far beyond its source footprint
                  (relative stretch > artifact_stretch): reprojected, but visibly distorted -
                  typically a residual depth ramp at an object boundary
The inpainting mask = categories 1-5. Coverage is a fraction of the image, NOT a confidence.

v2 options (all off = v1 behaviour):
  artifact_stretch  enables category 5
  bg_only           the seam band grows only into pixels at BACKGROUND depth next to a hole, never
                    across a foreground silhouette (v1 dilated in every direction and so ate the
                    edge of the nearer object, which the repair then replaced with background)
  context_px        also returns `context_exclude`: foreground pixels within this distance of a
                    hole. The repair hides them from LaMa (so it continues the BACKGROUND into the
                    hole instead of smearing the foreground) but never writes them.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

VALID, DISOCCLUDED, OUT_OF_FRAME, SMALL_GAP, SEAM, BOUNDARY = 0, 1, 2, 3, 4, 5
FG_RATIO = 1.08  # a pixel is 'foreground' to a hole when its depth is < local background depth / FG_RATIO
LOW, MODERATE = 0.03, 0.12  # synthesis-level thresholds on mask coverage


@dataclass
class MaskResult:
    mask: np.ndarray        # H x W bool, True = to be synthesised
    categories: np.ndarray  # H x W uint8 (codes above)
    stats: dict
    context_exclude: np.ndarray | None = None  # H x W bool, hidden from the inpainting model, never written


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _hole_background(holes: np.ndarray, valid: np.ndarray, depth: np.ndarray, ring_px: int = 4):
    """For every pixel: distance to the nearest hole and that HOLE's background depth.

    A hole's background depth is the 90th percentile of the valid depths in a thin ring around
    the WHOLE hole (a disocclusion is bounded by a near object on one side and the farther
    surface it exposes on the other; the farther one is what continues into the hole).
    Measured per hole, not per pixel window: beside the middle of a wide hole a small window
    would only see the foreground and mistake it for background."""
    dist, lab = cv2.distanceTransformWithLabels((~holes).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    ring = valid & ~holes & (dist <= ring_px) & np.isfinite(depth)
    bg = np.zeros(int(lab.max()) + 1, np.float32)
    if ring.any():
        l, d = lab[ring], depth[ring]
        order = np.lexsort((d, l))
        l, d = l[order], d[order]
        starts = np.r_[0, np.nonzero(np.diff(l))[0] + 1]
        ends = np.r_[starts[1:], len(l)]
        for a, b in zip(starts, ends):
            bg[l[a]] = d[a + int(0.9 * (b - a - 1))]
    return dist, bg[lab]


def build(valid: np.ndarray, disoccluded: np.ndarray, expand_px: int = 2, small_gap_area: int | None = None, *,
          depth: np.ndarray | None = None, stretch: np.ndarray | None = None, artifact_stretch: float | None = None,
          bg_only: bool = False, context_px: int = 0) -> MaskResult:
    h, w = valid.shape
    invalid = ~valid
    if small_gap_area is None:
        small_gap_area = max(4, int(round(12 * (h * w) / 1e6)))
    cats = np.zeros((h, w), np.uint8)
    small = np.zeros_like(invalid)
    if invalid.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(invalid.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            touches = x == 0 or y == 0 or x + bw == w or y + bh == h
            if area <= small_gap_area and not touches:
                small[lab == i] = True
    cats[invalid & disoccluded & ~small] = DISOCCLUDED
    cats[invalid & ~disoccluded & ~small] = OUT_OF_FRAME
    cats[small] = SMALL_GAP
    artifact = np.zeros_like(invalid)
    if artifact_stretch is not None and stretch is not None:
        artifact = valid & (stretch > artifact_stretch)
        if artifact.any():  # close 1-px gaps inside distorted strips
            artifact = cv2.morphologyEx(artifact.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & valid
    holes = invalid | artifact
    mask = holes.copy()
    dist = bgd = None
    if depth is not None and holes.any() and (bg_only or context_px > 0):
        dist, bgd = _hole_background(holes, valid & ~artifact, depth)
    if expand_px > 0 and holes.any():
        grown = cv2.dilate(holes.astype(np.uint8), _disk(expand_px)).astype(bool) & ~holes
        if bg_only and bgd is not None:
            grown &= depth >= bgd / FG_RATIO   # background-depth pixels only
        mask = holes | grown
        cats[grown] = SEAM
    cats[artifact] = BOUNDARY
    ctx = None
    if context_px > 0 and bgd is not None:
        ctx = valid & ~mask & (dist <= context_px) & (depth < bgd / FG_RATIO)
    total = h * w
    cov = float(mask.mean())
    stats = {
        "coverage": cov,
        "invalid_fraction": float(invalid.mean()),
        "disoccluded_fraction": float((cats == DISOCCLUDED).sum() / total),
        "out_of_frame_fraction": float((cats == OUT_OF_FRAME).sum() / total),
        "small_gap_fraction": float((cats == SMALL_GAP).sum() / total),
        "seam_fraction": float((cats == SEAM).sum() / total),
        "boundary_fraction": float((cats == BOUNDARY).sum() / total),
        "context_excluded_fraction": float(ctx.sum() / total) if ctx is not None else 0.0,
        "valid_pixels": int(valid.sum()),
        "missing_pixels": int(mask.sum()),
        "synthesis_level": "LOW" if cov < LOW else ("MODERATE" if cov < MODERATE else "HIGH"),
    }
    return MaskResult(mask, cats, stats, ctx)
