"""Single-photo suitability check for V4 (numpy + PIL, OpenCV when present). Runs in the app environment.

Heuristic indicators shown in the studio's PHOTO CHECK panel; none of these numbers is a calibrated probability:
format, size, EXIF focal length (SHARP uses it for the camera's field of view), sharpness (variance of the
Laplacian on a 1024 px grey copy) and exposure (median luminance and clipped fractions).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

BLUR_WARN = 60.0          # Laplacian variance on the 1024 px grey copy; below = likely blurred (heuristic)
MIN_SIDE = 480
MAX_PIXELS = 50_000_000
FORMATS = {"JPEG", "PNG", "WEBP", "HEIF", "HEIC", "MPO", "TIFF"}


def _exif(im: Image.Image) -> dict:
    try:
        ex = im.getexif()
        d = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
        d.update({ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()})
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for k in ("FocalLength", "FocalLengthIn35mmFilm"):
        if k in d:
            v = d[k]
            out[k] = float(v) if isinstance(v, (int, float)) or hasattr(v, "numerator") else str(v)
    return out


def sharpness(gray: np.ndarray) -> float:
    try:
        import cv2
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except ImportError:
        g = gray.astype(np.float64)
        lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        return float(lap.var())


def photo_report(path: Path) -> dict:
    p = Path(path)
    rec = {"name": p.name, "ok": True, "issues": []}
    warnings = []
    try:
        im = Image.open(p)
        fmt = im.format
        rec["format"] = fmt
        rec["exif"] = _exif(im)
        im = ImageOps.exif_transpose(im)
        w, h = im.size
        rec["size"] = [w, h]
        if fmt not in FORMATS:
            rec["issues"].append(f"unsupported format {fmt}")
        if min(w, h) < MIN_SIDE:
            rec["issues"].append(f"too small ({w}x{h}); at least {MIN_SIDE} px on the short side")
        if w * h > MAX_PIXELS:
            rec["issues"].append(f"too large ({w * h / 1e6:.0f} MP)")
        s = 1024 / max(w, h)
        g = np.asarray(im.convert("L").resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS))
        rec["sharpness"] = round(sharpness(g), 1)
        rec["blur_warning"] = rec["sharpness"] < BLUR_WARN
        lum = g.astype(np.float32) / 255
        rec["median_luminance"] = round(float(np.median(lum)), 3)
        rec["clipped_dark"] = round(float((lum < 0.02).mean()), 3)
        rec["clipped_bright"] = round(float((lum > 0.98).mean()), 3)
        if rec["blur_warning"]:
            rec["issues"].append("possibly blurred (low Laplacian variance)")
        if rec["clipped_bright"] > 0.15 or rec["clipped_dark"] > 0.25:
            rec["issues"].append("large clipped area (exposure)")
    except Exception as e:  # noqa: BLE001
        rec.update({"ok": False, "issues": [f"unreadable: {type(e).__name__}"]})
    rec["ok"] = rec["ok"] and not any(i.startswith(("unsupported", "too small", "too large", "unreadable")) for i in rec["issues"])
    if rec["ok"] and not rec.get("exif", {}).get("FocalLength"):
        warnings.append("no EXIF focal length: SHARP assumes a 30 mm-equivalent lens, so the field of view may be off")
    return {"photos": [rec], "pairs": [], "warnings": warnings, "usable": int(rec["ok"]),
            "note": "heuristic indicators, not calibrated probabilities"}
