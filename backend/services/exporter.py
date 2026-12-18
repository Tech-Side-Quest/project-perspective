"""ImageExporter: PNG / JPEG export of any pipeline image, metadata-free, plus labelled comparison sheets."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import config
from ..processing.image_io import encode
from . import pipeline as P

FONTS = config.ROOT / "assets" / "fonts"
KINDS = ("raw", "quick", "ai", "mask", "categories", "geometry", "depth_gray", "depth_colour", "original", "comparison")
LABELS = {"original": "ORIGINAL PHOTO", "raw": "RAW GEOMETRY", "quick": "QUICK REPAIR · OpenCV (not AI)",
          "ai": "AI RECONSTRUCTION · LaMa", "mask": "MISSING-REGION MASK", "categories": "MASK CATEGORIES", "geometry": "RECONSTRUCTED GEOMETRY",
          "depth_gray": "RELATIVE DEPTH", "depth_colour": "RELATIVE DEPTH"}
CREAM, INK, OXBLOOD = (0xF4, 0xDB, 0xC1), (0x17, 0x17, 0x17), (0x77, 0x1B, 0x35)  # TSQ standalone palette


def _font(name: str, size: int):
    p = FONTS / name
    try:
        return ImageFont.truetype(str(p), size)
    except OSError:
        return ImageFont.load_default()


def image_for(s: P.Session, v: P.View | None, kind: str) -> np.ndarray:
    if kind == "original":
        return s.rgb
    if kind in ("depth_gray", "depth_colour"):
        return P.depth_image(s, "gray" if kind == "depth_gray" else "colour")
    if v is None:
        raise P.PipelineError("render a view first")
    return P.view_image(v, kind)


def comparison(s: P.Session, v: P.View) -> np.ndarray:
    """ORIGINAL | RAW GEOMETRY | QUICK REPAIR | AI RECONSTRUCTION (if run), labelled, with a footer."""
    import cv2

    kinds = ["original", "raw", "quick"] + (["ai"] if v.ai is not None else [])
    w, h = v.size
    tiles = []
    for k in kinds:
        im = image_for(s, v, f"{k}_outline" if k in ("quick", "ai") else k)
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        tiles.append(im)
    gap, bar, foot = max(4, w // 160), max(34, h // 16), max(28, h // 22)
    W = len(tiles) * w + (len(tiles) + 1) * gap
    H = bar + h + foot + 2 * gap
    sheet = Image.new("RGB", (W, H), CREAM)
    d = ImageDraw.Draw(sheet)
    title = _font("Poppins-ExtraBold.ttf", int(bar * 0.42))
    mono = _font("IBMPlexMono-Regular.ttf", int(foot * 0.45))
    for i, (k, t) in enumerate(zip(kinds, tiles)):
        x = gap + i * (w + gap)
        sheet.paste(Image.fromarray(t), (x, bar + gap))
        d.text((x, bar * 0.25), LABELS[k], font=title, fill=OXBLOOD if k == "ai" else INK)
    st = v.stats
    level = "NO SYNTHESIS REQUIRED" if st["coverage"] == 0 else f"{st['synthesis_level']} SYNTHESIS REQUIRED"
    line = (f"PERSPECTIVE · EP.004 · missing {st['coverage'] * 100:.1f}% → {level} · "
            "relative depth, no metric scale · mustard outline = synthesised area (an estimate, not recovered detail)")
    d.text((gap, bar + gap + h + foot * 0.25), line, font=mono, fill=INK)
    return np.asarray(sheet)


def export(s: P.Session, v: P.View | None, kind: str, fmt: str = "png", quality: int = 92) -> tuple[bytes, str, str]:
    if kind not in KINDS:
        raise P.PipelineError(f"unknown export kind {kind}")
    fmt = fmt.lower()
    if fmt not in ("png", "jpeg", "jpg"):
        raise P.PipelineError("format must be png or jpeg")
    img = comparison(s, v) if kind == "comparison" else image_for(s, v, kind)
    data = encode(img, "PNG" if fmt == "png" else "JPEG", quality)  # re-encoded: no EXIF/GPS/ICC copied
    stem = re.sub(r"[^a-z0-9_-]+", "-", Path(s.source_name).stem.lower()).strip("-")[:40] or "photo"
    ext = "png" if fmt == "png" else "jpg"
    return data, f"perspective_{stem}_{kind}.{ext}", "image/png" if ext == "png" else "image/jpeg"
