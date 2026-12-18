"""Decode uploads safely: EXIF orientation, colour profile to sRGB, bounded size.

The original bytes are stored untouched by the caller. Everything here produces a
separate working copy (RGB uint8, sRGB) that the pipeline uses.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageCms, ImageOps

from backend import config

try:  # HEIC/HEIF via libheif (bundled in the pillow-heif wheel)
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except Exception:  # pragma: no cover - optional
    HEIC_SUPPORTED = False

Image.MAX_IMAGE_PIXELS = config.MAX_SOURCE_PIXELS
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"} | ({"HEIF", "HEIC"} if HEIC_SUPPORTED else set())
_SRGB = ImageCms.createProfile("sRGB")


class ImageError(ValueError):
    """User-facing decode/validation problem (message is safe to show)."""


@dataclass
class DecodedImage:
    rgb: np.ndarray                  # H x W x 3 uint8, sRGB, orientation applied
    format: str
    original_size: tuple[int, int]   # (w, h) after EXIF orientation
    exif_orientation: int
    had_icc_profile: bool
    converted_to_srgb: bool
    focal_35mm: float | None         # EXIF FocalLengthIn35mmFilm, if present
    focal_mm: float | None
    camera: str | None
    notes: list[str] = field(default_factory=list)


def decode(data: bytes) -> DecodedImage:
    if not data:
        raise ImageError("The file is empty.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise ImageError(f"The file is larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        im = Image.open(io.BytesIO(data))
        fmt = (im.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise ImageError(f"Unsupported image format ({fmt or 'unknown'}). Use JPEG, PNG, WebP" + (" or HEIC." if HEIC_SUPPORTED else "."))
        w, h = im.size
        if w * h > config.MAX_SOURCE_PIXELS:
            raise ImageError("The image has too many pixels.")
        if min(w, h) < 64:
            raise ImageError("The image is too small (minimum 64 px on each side).")
        exif = im.getexif()
        orientation = int(exif.get(0x0112, 1) or 1)
        icc = im.info.get("icc_profile")
        im.load()
    except ImageError:
        raise
    except Image.DecompressionBombError:
        raise ImageError("The image has too many pixels.")
    except Exception:
        raise ImageError("The file could not be decoded as an image.")

    notes: list[str] = []
    im = ImageOps.exif_transpose(im)  # applies and strips the Orientation tag
    converted = False
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
        notes.append("transparency composited on white")
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im.convert("RGB"), src, _SRGB, outputMode="RGB")
            converted = True
        except Exception:
            notes.append("embedded colour profile could not be applied; treated as sRGB")
    im = im.convert("RGB")
    exif_ifd = exif.get_ifd(0x8769) if exif else {}
    f35 = exif_ifd.get(0xA405)
    fmm = exif_ifd.get(0x920A)
    model = exif.get(0x0110)
    return DecodedImage(
        rgb=np.asarray(im, dtype=np.uint8).copy(),
        format=fmt,
        original_size=im.size,
        exif_orientation=orientation,
        had_icc_profile=bool(icc),
        converted_to_srgb=converted,
        focal_35mm=float(f35) if f35 else None,
        focal_mm=float(fmm) if fmm else None,
        camera=str(model).strip() if model else None,
        notes=notes,
    )


def fit_long_side(rgb: np.ndarray, long_side: int) -> np.ndarray:
    """Downscale (never upscale) preserving aspect ratio."""
    import cv2

    h, w = rgb.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return rgb
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def diagonal_fov_from_35mm(f35: float) -> float:
    """Diagonal field of view (degrees) for a 35 mm-equivalent focal length (36x24 mm frame)."""
    return math.degrees(2 * math.atan(math.hypot(36, 24) / (2 * f35)))


def encode(rgb: np.ndarray, fmt: str = "PNG", quality: int = 92) -> bytes:
    """Encode without EXIF/ICC metadata (generated images carry no camera metadata)."""
    buf = io.BytesIO()
    im = Image.fromarray(rgb)
    if fmt.upper() in ("JPG", "JPEG"):
        im.save(buf, "JPEG", quality=int(quality), optimize=True)
    else:
        im.save(buf, "PNG", optimize=False, compress_level=6)
    return buf.getvalue()
