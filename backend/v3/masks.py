"""V3 mask modes. All masks are derived from the V2 renderer's own validity/stretch/depth - never drawn.

Mode        what may be generated
STRICT      exactly the V2 mask (categories 1-5: disoccluded, out-of-frame, small gap, seam, boundary)
ADAPTIVE    STRICT + a conservative, separately reported 'additional authorized' set (category 6):
              * valid pixels whose texture was stretched > ADAPTIVE_STRETCH by the move (2.0; the V2
                BOUNDARY category starts at 3.0) - visibly smeared reprojections;
              * a thin band on the BACKGROUND side of every hole (band_px at 1024 px), where depth
                bleeding at silhouettes leaves foreground-coloured fringes on the background.
            It never grows into the near side of a silhouette: those pixels are PROTECTED (category 7,
            display only, never generated) - the subject's edge, face, hair and hands stay reprojected.
MAXIMUM     the ADAPTIVE mask; the extra compute (resolution, context, candidates, seam refinement)
            is in the engine settings, not in a bigger mask.

Outpainting policy for out-of-frame pixels (category 2):
  preserve   keep the full frame; the borders are generated and labelled as synthesized
  crop       crop the output to the largest rectangle without out-of-frame pixels; only interior
             holes are generated; the crop box is reported (category 8 marks what was cut).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import masks as base

ADAPTIVE_ADDED, PROTECTED, CROPPED = 6, 7, 8
MANUAL_REPAIR, MANUAL_PROTECT = 9, 10    # V3.1 mask editor (see apply_edits)
EDIT_NONE, EDIT_REPAIR, EDIT_PROTECT = 0, 1, 2
ADAPTIVE_STRETCH = 2.0
BAND_PX_AT_1024 = 4
PROTECT_PX_AT_1024 = 6
MODES = ("strict", "adaptive", "maximum")
OUTPAINT = ("preserve", "crop")


@dataclass
class V3Mask:
    mode: str
    outpaint: str
    mask: np.ndarray          # H x W bool: pixels the generator may write (inside the crop box if cropping)
    categories: np.ndarray    # H x W uint8: 0-5 from V2, 6 added, 7 protected, 8 cropped away
    crop: tuple[int, int, int, int] | None  # x, y, w, h of the output frame, None = full frame
    stats: dict


def adaptive_extra(valid: np.ndarray, strict: np.ndarray, depth: np.ndarray, stretch: np.ndarray | None,
                   band_px: int, protect_px: int) -> tuple[np.ndarray, np.ndarray]:
    """(added, protected) boolean maps. `added` never overlaps `strict` or `protected`."""
    holes = strict  # everything V2 already authorises
    if not holes.any():
        z = np.zeros_like(valid)
        return z, z.copy()
    dist, bgd = base._hole_background(holes, valid & ~strict, depth)
    finite = np.isfinite(depth)
    near_side = valid & ~strict & finite & (dist <= protect_px) & (depth < bgd / base.FG_RATIO)
    band = valid & ~strict & finite & (dist <= band_px) & (depth >= bgd / base.FG_RATIO)
    smeared = np.zeros_like(valid)
    if stretch is not None:
        smeared = valid & ~strict & (stretch > ADAPTIVE_STRETCH)
        if smeared.any():
            smeared = cv2.morphologyEx(smeared.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & valid & ~strict
    added = (band | smeared) & ~near_side
    return added, near_side


HIDE_PX_AT_1024 = 16


def hide_map(valid: np.ndarray, categories: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Near-side (foreground) pixels within HIDE_PX of a hole: hidden from the generator's view
    (hide_context) so it continues the background instead of copying the occluder. Never written."""
    strict = categories > 0
    if not strict.any():
        return np.zeros_like(strict)
    r = max(1, round(HIDE_PX_AT_1024 * max(valid.shape) / 1024))
    dist, bgd = base._hole_background(strict, valid & ~strict, depth)
    return valid & ~strict & np.isfinite(depth) & (dist <= r) & (depth < bgd / base.FG_RATIO)


def unsupported_border_crop(oof: np.ndarray, max_iter: int = 4000) -> tuple[int, int, int, int]:
    """Largest-ish rectangle free of out-of-frame pixels by greedy edge peeling: repeatedly drop the
    outer row/column with the highest out-of-frame fraction (relative to its length). Deterministic."""
    h, w = oof.shape
    x0, y0, x1, y1 = 0, 0, w, h
    for _ in range(max_iter):
        sub = oof[y0:y1, x0:x1]
        if not sub.any() or x1 - x0 < 16 or y1 - y0 < 16:
            break
        sides = {"top": sub[0].mean(), "bottom": sub[-1].mean(), "left": sub[:, 0].mean(), "right": sub[:, -1].mean()}
        side = max(sides, key=sides.get)
        if side == "top":
            y0 += 1
        elif side == "bottom":
            y1 -= 1
        elif side == "left":
            x0 += 1
        else:
            x1 -= 1
    return x0, y0, x1 - x0, y1 - y0


def build(valid: np.ndarray, categories: np.ndarray, depth: np.ndarray, stretch: np.ndarray | None,
          mode: str = "strict", outpaint: str = "preserve") -> V3Mask:
    if mode not in MODES:
        raise ValueError(f"mask mode must be one of {MODES}")
    if outpaint not in OUTPAINT:
        raise ValueError(f"outpaint must be one of {OUTPAINT}")
    h, w = valid.shape
    scale = max(h, w) / 1024
    strict = categories > 0
    cats = categories.copy()
    added = np.zeros_like(strict)
    protected = np.zeros_like(strict)
    if mode in ("adaptive", "maximum"):
        added, protected = adaptive_extra(valid, strict, depth, stretch,
                                          max(1, round(BAND_PX_AT_1024 * scale)), max(1, round(PROTECT_PX_AT_1024 * scale)))
    mask = strict | added
    cats[added] = ADAPTIVE_ADDED
    cats[protected] = PROTECTED
    crop = None
    if outpaint == "crop":
        x, y, cw, ch = unsupported_border_crop(categories == base.OUT_OF_FRAME)
        crop = (x, y, cw, ch)
        inside = np.zeros_like(mask)
        inside[y:y + ch, x:x + cw] = True
        cats[~inside] = CROPPED
        mask = mask & inside
    total = h * w
    frame = crop[2] * crop[3] if crop else total
    stats = {
        "mode": mode, "outpaint": outpaint,
        "strict_fraction": float((strict & mask).sum() / frame),
        "added_fraction": float((added & mask).sum() / frame),
        "eligible_fraction": float(mask.sum() / frame),
        "protected_fraction": float(protected.sum() / total),
        "out_of_frame_fraction": float((mask & (categories == base.OUT_OF_FRAME)).sum() / frame),
        "crop": list(crop) if crop else None,
        "cropped_away_fraction": float(1 - frame / total) if crop else 0.0,
        "frame_size": [crop[2], crop[3]] if crop else [w, h],
        "eligible_pixels": int(mask.sum()),
    }
    return V3Mask(mode, outpaint, mask, cats, crop, stats)


def apply_edits(m: V3Mask, edits: np.ndarray, valid: np.ndarray, edit_id: str | None = None) -> V3Mask:
    """The user's mask edits on top of an automatic mask. `edits` is H x W uint8 in FULL target-image
    coordinates (the same pixels as the render, also when the output is cropped):
      1 repair   authorize these pixels (added only where the automatic mask did not already include them)
      2 protect  remove VALID pixels from the mask. Unsupported pixels (no source data) cannot be protected:
                 there is nothing to keep, the render is black there. They stay authorized and are counted.
    The final mask is (automatic | repair) & ~protect; categories 9 / 10 keep the edits distinguishable
    from genuinely unsupported pixels (1-5) and from the ADAPTIVE band (6)."""
    if edits.shape != m.mask.shape:
        raise ValueError(f"edit map is {edits.shape[1]}x{edits.shape[0]}, the view is {m.mask.shape[1]}x{m.mask.shape[0]}")
    if edits.max(initial=0) > EDIT_PROTECT:
        raise ValueError("edit map values must be 0 (none), 1 (repair) or 2 (protect)")
    inside = np.ones_like(m.mask)
    if m.crop:
        x, y, cw, ch = m.crop
        inside[:] = False
        inside[y:y + ch, x:x + cw] = True
    repair = (edits == EDIT_REPAIR) & ~m.mask & inside
    want_protect = (edits == EDIT_PROTECT) & m.mask
    protect = want_protect & valid
    mask = (m.mask | repair) & ~protect
    cats = m.categories.copy()
    cats[repair] = MANUAL_REPAIR
    cats[protect] = MANUAL_PROTECT
    total = mask.size
    frame = m.crop[2] * m.crop[3] if m.crop else total
    stats = {**m.stats,
             "eligible_fraction": float(mask.sum() / frame), "eligible_pixels": int(mask.sum()),
             "strict_fraction": float((mask & (m.categories >= 1) & (m.categories <= 5)).sum() / frame),
             "added_fraction": float((mask & (m.categories == ADAPTIVE_ADDED)).sum() / frame),
             "manual_repair_fraction": float(repair.sum() / frame), "manual_repair_pixels": int(repair.sum()),
             "manual_protect_fraction": float(protect.sum() / frame), "manual_protect_pixels": int(protect.sum()),
             "protect_ignored_pixels": int((want_protect & ~valid).sum()),
             "edit": edit_id}
    return V3Mask(m.mode, m.outpaint, mask, cats, m.crop, stats)


# display palette for the synthesized-region view (frontend mirrors these): mustard = generated by
# the V2 rule, lilac = additional authorized (ADAPTIVE), olive = preserved original, grey = cropped
REGION_COLOURS = {"strict": (0xFF, 0xB8, 0x2E), "added": (0xDC, 0xC8, 0xE0), "kept": (0xA1, 0xAC, 0x59),
                  "protected": (0x17, 0x17, 0x17), "cropped": (0x77, 0x1B, 0x35),
                  "manual_repair": (0xFF, 0xB8, 0x2E), "manual_protect": (0xA1, 0xAC, 0x59)}
HATCH_INK = (0x17, 0x17, 0x17)   # manual edits are HATCHED (colour / ink stripes): solid = automatic, hatched = painted


def region_view(rgb: np.ndarray, cats: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    layers = [((cats >= 1) & (cats <= 5), "strict"), (cats == ADAPTIVE_ADDED, "added"), (cats == 0, "kept"),
              (cats == PROTECTED, "protected"), (cats == CROPPED, "cropped"),
              (cats == MANUAL_REPAIR, "manual_repair"), (cats == MANUAL_PROTECT, "manual_protect")]
    h, w = cats.shape
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = ((xx + yy) // 5) % 2 == 0
    for m, key in layers:
        a = 0.25 if key == "kept" else alpha
        if key.startswith("manual_"):
            col = np.where(stripe[..., None], np.array(REGION_COLOURS[key], np.float32), np.array(HATCH_INK, np.float32))
            out[m] = out[m] * (1 - 0.75) + col[m] * 0.75
        else:
            out[m] = out[m] * (1 - a) + np.array(REGION_COLOURS[key], np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
