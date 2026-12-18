"""Upsampling the network's depth to the working resolution without inventing geometry.

Depth Anything V2 runs at ~518 px on the short side; the photo is worked on at up to 2048 px.
How the low-resolution prediction is enlarged decides what the mesh sees at object boundaries:

  bicubic   (v1 default) rings across a discontinuity: it overshoots NEARER than the foreground
            and FARTHER than the background and leaves a 3-6 px ramp of in-between depths.
            Every one of those values becomes a sliver of 'rubber' geometry that the mesh keeps
            (each cell's step is below the rejection threshold) and that tears into streaks when
            the camera moves. Measured on a mug test photo: native step 0.87 -> 4.58 became
            0.52 / 1.52 / 3.09 / 5.03 across 4 px. See docs/ARCHITECTURE.md.
  bilinear  no overshoot, but the same ramp.
  jbu       joint bilateral upsampling (Kopf et al. 2007): low-res samples weighted by distance
            and by colour similarity in the full-resolution photo.
  guided    guided filter (He et al. 2010) applied to the bilinear upsample, photo as guide.
  step      (v2 default) edge-aware two-sided upsampling, below.

'step': discontinuities are found where the NETWORK's own output jumps (native resolution,
3x3 window, > `jump` of the robust depth range). Only inside that band, each pixel is assigned
to the near or the far side - by depth (above / below the local mid-level) and, where the two
sides differ in colour, by which side's colour it matches - and takes the depth EXTRAPOLATED
from confident pixels of that side (normalised convolution). The result is a clean one-pixel
step that follows the photo's edge where the photo shows one; away from discontinuities the
bilinear upsample is left untouched, so smooth surfaces are never filtered.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

METHODS = ("bicubic", "bilinear", "jbu", "guided", "step")


def _resize(a: np.ndarray, w: int, h: int, interp: int) -> np.ndarray:
    return cv2.resize(a.astype(np.float32), (w, h), interpolation=interp)


def _nconv(values: np.ndarray, weight: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised convolution: Gaussian average of `values` over pixels where weight = 1."""
    k = int(2 * math.ceil(2.5 * sigma) + 1)
    wsum = cv2.GaussianBlur(weight.astype(np.float32), (k, k), sigma)
    if values.ndim == 3:
        num = cv2.GaussianBlur(values * weight[..., None].astype(np.float32), (k, k), sigma)
        return num / np.maximum(wsum, 1e-6)[..., None], wsum
    num = cv2.GaussianBlur(values * weight.astype(np.float32), (k, k), sigma)
    return num / np.maximum(wsum, 1e-6), wsum


def step_upsample(native: np.ndarray, rgb: np.ndarray, jump: float = 0.05, color_weight: float = 0.6,
                  return_debug: bool = False):
    h, w = rgb.shape[:2]
    h0, w0 = native.shape
    s = max(w / w0, h / h0)
    lo, hi = np.percentile(native, [2, 98])
    rng = float(max(hi - lo, 1e-6))
    n = ((native - lo) / rng).astype(np.float32)
    up = _resize(n, w, h, cv2.INTER_LINEAR)
    k3 = np.ones((3, 3), np.uint8)
    band0 = (cv2.dilate(n, k3) - cv2.erode(n, k3)) > jump
    if not band0.any():
        out = up * rng + lo
        return (out, {"band": np.zeros((h, w), bool)}) if return_debug else out
    rb = max(1, math.ceil(1.5 * s))
    band = cv2.dilate(_resize(band0.astype(np.uint8), w, h, cv2.INTER_NEAREST).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rb + 1, 2 * rb + 1))).astype(bool)
    # local near / far levels from the network output (7x7 native window spans the whole ramp)
    k7 = np.ones((7, 7), np.uint8)
    hi_n, lo_n = cv2.dilate(n, k7), cv2.erode(n, k7)
    hi_up = _resize(hi_n, w, h, cv2.INTER_LINEAR)
    lo_up = _resize(lo_n, w, h, cv2.INTER_LINEAR)
    hi_nn = _resize(hi_n, w, h, cv2.INTER_NEAREST)   # piecewise-constant fallbacks: never an in-between value
    lo_nn = _resize(lo_n, w, h, cv2.INTER_NEAREST)
    mid = 0.5 * (hi_up + lo_up)
    span = np.maximum(hi_up - lo_up, 1e-6)
    near_side = up >= mid
    conf = ~band
    sigma = max(1.5, 1.5 * s)
    # confident = outside the band AND on its side's plateau (ramp remnants at corners are not trusted)
    # (side membership is only meaningful where a jump is nearby: flat regions have hi == lo)
    edge_near = span > jump
    fg_conf = conf & edge_near & near_side & (up >= hi_up - 0.25 * span)
    bg_conf = conf & edge_near & ~near_side & (up <= lo_up + 0.25 * span)
    fg_val, fg_w = _nconv(up, fg_conf, sigma)
    bg_val, bg_w = _nconv(up, bg_conf, sigma)
    # thin structures have no confident near-side pixels nearby: keep their peak instead of averaging
    fg_val = np.where(fg_w > 0.02, fg_val, hi_nn)
    bg_val = np.where(bg_w > 0.02, bg_val, lo_nn)

    # side assignment inside the band: depth evidence, refined by colour where the sides differ
    img = rgb.astype(np.float32) / 255.0
    c_fg, _ = _nconv(img, fg_conf, sigma * 1.5)
    c_bg, _ = _nconv(img, bg_conf, sigma * 1.5)
    sep = np.linalg.norm(c_fg - c_bg, axis=2)
    d_fg = np.linalg.norm(img - c_fg, axis=2)
    d_bg = np.linalg.norm(img - c_bg, axis=2)
    colour_score = (d_bg - d_fg) / np.maximum(sep, 1e-3)          # > 0: looks like the near side
    depth_score = 2.0 * (up - mid) / span                          # > 0: network says near side
    wc = np.clip((sep - 0.04) / 0.12, 0, 1) * color_weight         # trust colour only when sides differ
    label = (wc * np.clip(colour_score, -1, 1) + (1 - wc) * depth_score) > 0
    label = cv2.medianBlur(label.astype(np.uint8) * 255, 5) > 127   # removes salt noise -> smoother silhouettes
    out = np.where(band, np.where(label, fg_val, bg_val), up)
    out = out * rng + lo
    if return_debug:
        return out.astype(np.float32), {"band": band, "label": label & band, "colour_weight": wc, "fg_val": fg_val, "fg_w": fg_w, "fg_conf": fg_conf, "up": up}
    return out.astype(np.float32)


def jbu(native: np.ndarray, rgb: np.ndarray, sigma_s: float = 1.0, sigma_r: float = 0.08, radius: int = 2) -> np.ndarray:
    """Joint bilateral upsampling: for each output pixel, low-res neighbours weighted by spatial
    distance (in low-res pixels) and by colour difference between the output pixel and the
    photo colour at the neighbour's position."""
    h, w = rgb.shape[:2]
    h0, w0 = native.shape
    img = rgb.astype(np.float32) / 255.0
    img_lo = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_AREA)
    ys = (np.arange(h) + 0.5) * h0 / h - 0.5
    xs = (np.arange(w) + 0.5) * w0 / w - 0.5
    gx, gy = np.meshgrid(xs, ys)
    bx, by = np.floor(gx).astype(np.int32), np.floor(gy).astype(np.int32)
    num = np.zeros((h, w), np.float32)
    den = np.zeros((h, w), np.float32)
    for dy in range(-radius + 1, radius + 1):
        for dx in range(-radius + 1, radius + 1):
            qx = np.clip(bx + dx, 0, w0 - 1)
            qy = np.clip(by + dy, 0, h0 - 1)
            ds2 = (gx - qx) ** 2 + (gy - qy) ** 2
            dc2 = ((img - img_lo[qy, qx]) ** 2).sum(2)
            wt = np.exp(-ds2 / (2 * sigma_s ** 2) - dc2 / (2 * sigma_r ** 2)).astype(np.float32)
            num += wt * native[qy, qx]
            den += wt
    return num / np.maximum(den, 1e-12)


def guided_filter(native: np.ndarray, rgb: np.ndarray, radius: int | None = None, eps: float = 1e-3) -> np.ndarray:
    """He et al. guided filter (grey guide) on the bilinear upsample."""
    h, w = rgb.shape[:2]
    s = max(w / native.shape[1], h / native.shape[0])
    r = radius or max(2, round(2 * s))
    p = _resize(native, w, h, cv2.INTER_LINEAR)
    lo, hi = np.percentile(p, [2, 98])
    rng = float(max(hi - lo, 1e-6))
    p = (p - lo) / rng
    I = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    box = lambda a: cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    mi, mp = box(I), box(p)
    cov = box(I * p) - mi * mp
    var = box(I * I) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return ((box(a) * I + box(b)) * rng + lo).astype(np.float32)


def upsample(native: np.ndarray, rgb: np.ndarray, method: str = "step") -> np.ndarray:
    h, w = rgb.shape[:2]
    native = native.astype(np.float32)
    if native.shape == (h, w):
        return native
    if method == "bicubic":  # v1 behaviour (backend/models/depth/onnx.py)
        return _resize(native, w, h, cv2.INTER_CUBIC)
    if method == "bilinear":
        return _resize(native, w, h, cv2.INTER_LINEAR)
    if method == "jbu":
        return jbu(native, rgb)
    if method == "guided":
        return guided_filter(native, rgb)
    if method == "step":
        return step_upsample(native, rgb)
    raise ValueError(f"unknown depth upsampling method {method!r}")
