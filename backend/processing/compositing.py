"""Compositing and the non-AI 'QUICK REPAIR' baseline.

Rule used everywhere: only masked pixels may change.
    result = render * (1 - mask) + filled * mask
Valid reprojected pixels are copied bit-for-bit from the geometric render.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


def composite(render: np.ndarray, filled: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if render.shape != filled.shape or mask.shape != render.shape[:2]:
        raise ValueError("render, fill and mask must share one size")
    out = render.copy()
    out[mask] = filled[mask]
    return out


@dataclass
class QuickRepair:
    rgb: np.ndarray
    ms: float
    work_size: tuple[int, int]
    method: str = "OpenCV Telea inpainting (classical, not AI)"


def quick_repair(render: np.ndarray, mask: np.ndarray, max_side: int = 1024, radius: int = 5) -> QuickRepair:
    """Classical diffusion-style fill (cv2.INPAINT_TELEA). Runs at <= max_side for speed;
    the fill is upsampled and composited only into masked pixels."""
    t = time.perf_counter()
    h, w = mask.shape
    if not mask.any():
        return QuickRepair(render.copy(), 0.0, (w, h))
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        small = cv2.resize(render, (sw, sh), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        fill = cv2.resize(cv2.inpaint(small, m * 255, radius, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        sw, sh = w, h
        fill = cv2.inpaint(render, mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    return QuickRepair(composite(render, fill, mask), (time.perf_counter() - t) * 1000, (sw, sh))


# ----------------------------------------------------------------------------- crop planning for LaMa
@dataclass
class Crop:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def size(self) -> int:
        return self.x1 - self.x0


def plan_crops(mask: np.ndarray, model_size: int = 512, context: float = 0.35, max_side: int | None = None, max_crops: int = 10) -> list[Crop]:
    """Square crops around the missing pixels, each with surrounding context.

    LaMa sees each crop resized to model_size, so a crop's side sets its effective
    resolution (model_size / side). Strategy:
      * each connected missing region gets a square of side >= model_size (native detail)
        that includes `context` of its size on every side;
      * long thin regions (e.g. an out-of-frame strip along one edge) are tiled along their
        length instead of being covered by one huge, heavily downscaled square;
      * crops whose union still fits in max_side (default 1.5 x model_size) are merged;
      * crops are processed in order and each sees the previous fills.
    Falls back to one whole-image crop if more than max_crops would be needed."""
    h, w = mask.shape
    if not mask.any():
        return []
    max_side = max_side or int(model_size * 1.5)
    long_img = max(w, h)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)

    def square(cx, cy, side):
        side = int(min(long_img, max(side, min(model_size, long_img))))
        sx = int(round(min(max(cx - side / 2, 0), max(w - side, 0))))
        sy = int(round(min(max(cy - side / 2, 0), max(h - side, 0))))
        return [sx, sy, min(w, sx + side), min(h, sy + side)]

    sq = []
    for x, y, bw, bh, _ in st[1:n]:
        short, long_ = min(bw, bh), max(bw, bh)
        side = max(model_size, short * (1 + 2 * context))
        if long_ * (1 + 2 * context) <= max(side, max_side):
            sq.append(square(x + bw / 2, y + bh / 2, max(side, long_ * (1 + 2 * context))))
            continue
        step = side * 0.75  # tiles along the long axis, overlapping by a quarter
        k = int(np.ceil(long_ / step))
        for i in range(k):
            c = (i + 0.5) * long_ / k
            sq.append(square(x + c, y + bh / 2, side) if bw >= bh else square(x + bw / 2, y + c, side))

    sq.sort(key=lambda b: -(b[2] - b[0]))
    merged: list[list[int]] = []
    for b in sq:
        for i, m in enumerate(merged):
            ux0, uy0, ux1, uy1 = min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])
            if max(ux1 - ux0, uy1 - uy0) <= max_side:
                merged[i] = square((ux0 + ux1) / 2, (uy0 + uy1) / 2, max(ux1 - ux0, uy1 - uy0))
                break
        else:
            merged.append(b)
    # drop crops fully inside another
    merged = [b for i, b in enumerate(merged) if not any(j != i and o[0] <= b[0] and o[1] <= b[1] and o[2] >= b[2] and o[3] >= b[3] and (o != b or j < i) for j, o in enumerate(merged))]
    if len(merged) > max_crops:
        return [Crop(0, 0, w, h)]
    return [Crop(*c) for c in merged]
