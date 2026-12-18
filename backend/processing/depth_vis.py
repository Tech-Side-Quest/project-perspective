"""Depth visualisations. Inputs are RELATIVE depth: legends say NEAR / FAR, never metres."""
from __future__ import annotations

import numpy as np

# Depth colour scale: 'inferno' (perceptually uniform, monotonic lightness, colour-blind safe),
# far = dark, near = bright. A scientific scale on purpose: brand colours are never used to encode data.
STOPS = [(0.0, (0x00, 0x00, 0x04)), (0.13, (0x1B, 0x0C, 0x41)), (0.25, (0x4A, 0x0C, 0x6B)), (0.38, (0x78, 0x1C, 0x6D)),
         (0.5, (0xA5, 0x2C, 0x60)), (0.63, (0xCF, 0x44, 0x46)), (0.75, (0xED, 0x69, 0x25)), (0.88, (0xFB, 0x9B, 0x06)),
         (1.0, (0xFC, 0xFF, 0xA4))]


def ramp_lut() -> np.ndarray:
    xs = np.linspace(0, 1, 256)
    pos = np.array([p for p, _ in STOPS])
    cols = np.array([c for _, c in STOPS], np.float64)
    return np.stack([np.interp(xs, pos, cols[:, k]) for k in range(3)], 1).round().astype(np.uint8)


LUT = ramp_lut()


def nearness(inv_norm: np.ndarray) -> np.ndarray:
    """inv_norm: normalised inverse depth in [0, 1], 1 = nearest. Returns uint8 (255 = near)."""
    return (np.clip(inv_norm, 0, 1) * 255).round().astype(np.uint8)


def gray(inv_norm: np.ndarray) -> np.ndarray:
    g = nearness(inv_norm)
    return np.repeat(g[..., None], 3, 2)


def colour(inv_norm: np.ndarray) -> np.ndarray:
    return LUT[nearness(inv_norm)]


def histogram(inv_norm: np.ndarray, bins: int = 64) -> list[int]:
    h, _ = np.histogram(np.clip(inv_norm, 0, 1), bins=bins, range=(0, 1))
    return h.astype(int).tolist()


CATEGORY_COLOURS = {  # mask overlay colours (TSQ palette), shared with the frontend legend
    0: (0, 0, 0),             # valid (not drawn)
    1: (0xFF, 0xB8, 0x2E),    # disoccluded           Signal Mustard
    2: (0x77, 0x1B, 0x35),    # out of frame          Oxblood
    3: (0x17, 0x17, 0x17),    # small gap             Black Ink
    4: (0xDC, 0xC8, 0xE0),    # seam band             Dusty Lilac
    5: (0xA1, 0xAC, 0x59),    # distorted boundary    Lab Olive
}


def mask_overlay(render: np.ndarray, categories: np.ndarray) -> np.ndarray:
    out = (render.astype(np.float32) * 0.45).astype(np.uint8)
    for code, col in CATEGORY_COLOURS.items():
        if code:
            out[categories == code] = col
    return out


def geometry_shading(depth: np.ndarray, valid: np.ndarray, disoccluded: np.ndarray, fx: float) -> np.ndarray:
    """Lambert-shaded surface from the reference renderer's z-buffer (normals from depth
    gradients): olive surface, mustard where a discontinuity was opened, oxblood outside the source view."""
    import cv2

    z = np.where(valid, depth, 0).astype(np.float32)
    zf = np.where(valid, z, cv2.dilate(z, np.ones((3, 3), np.uint8)))
    gx = cv2.Sobel(zf, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(zf, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    zz = np.maximum(zf, 1e-3)
    n = np.dstack([-gx * fx / zz, -gy * fx / zz, np.ones_like(zz)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([-0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    lam = 0.35 + 0.65 * np.abs(n @ light)
    base = np.array([0xA1, 0xAC, 0x59], np.float32)
    film = np.array([0xFF, 0xF8, 0xEE], np.float32)
    near = np.clip(1 - (zz - 1) / 3, 0, 1)[..., None] * 0.55
    col = (base * (1 - near) + film * near) * lam[..., None]
    out = np.clip(col, 0, 255).astype(np.uint8)
    out[~valid] = (0x77, 0x1B, 0x35)
    out[disoccluded & ~valid] = (0xFF, 0xB8, 0x2E)
    return out
