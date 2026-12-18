"""Image comparison metrics (MAE, PSNR, SSIM) on uint8 RGB, optional mask of pixels to score."""
from __future__ import annotations

import cv2
import numpy as np


def mae(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(d[mask].mean() if mask is not None else d.mean())


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    m = float(d[mask].mean() if mask is not None else d.mean())
    return float("inf") if m == 0 else float(10 * np.log10(255.0 ** 2 / m))


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Gaussian-window SSIM (Wang et al. 2004) on luma, averaged over `mask` if given."""
    def luma(x):
        x = x.astype(np.float64)
        return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114 if x.ndim == 3 else x
    x, y = luma(a), luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s[mask].mean() if mask is not None else s.mean())


def compare(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> dict:
    p = psnr(a, b, mask)
    return {"mae": round(mae(a, b, mask), 4), "psnr_db": None if p == float("inf") else round(p, 2), "ssim": round(ssim(a, b, mask), 5)}
