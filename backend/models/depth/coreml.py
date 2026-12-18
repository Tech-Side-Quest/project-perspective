"""Apple Core ML conversion of Depth Anything V2 Small.

Inspected interface (DepthAnythingV2Small*.mlpackage, revision cfef6f6):
  input  "image": Core ML image, RGB, fixed 518 x 392 (w x h). Normalisation is
                  done inside the model (image input type), so we pass 0-255 RGB.
  output "depth": GRAYSCALE_FLOAT16 image, 518 x 392, relative inverse depth.
The input size is fixed, so the photo is LETTERBOXED (aspect ratio preserved,
edge-replicated padding) and the output is cropped back to the content box and
resized to the photo's size. Portrait photos therefore use only part of the
518 x 392 input; see docs/BENCHMARKS.md.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from backend import config

from . import DepthResult, now_ms

COMPUTE_UNITS = {"ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE"}


class CoreMLDepth:
    runtime = "Core ML"

    def __init__(self, entry: dict, compute_units: str = "ALL"):
        import coremltools as ct

        if compute_units not in COMPUTE_UNITS:
            raise ValueError(compute_units)
        self.id = entry["id"]
        self.entry = entry
        self.compute_units = compute_units
        self.model = ct.models.MLModel(str(config.model_path(entry)), compute_units=getattr(ct.ComputeUnit, compute_units))
        spec = self.model.get_spec()
        it = spec.description.input[0].type.imageType
        self.in_w, self.in_h = int(it.width), int(it.height)
        self.in_name = spec.description.input[0].name
        self.out_name = spec.description.output[0].name

    def letterbox(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        s = min(self.in_w / w, self.in_h / h)
        cw, ch = max(1, round(w * s)), max(1, round(h * s))
        x0, y0 = (self.in_w - cw) // 2, (self.in_h - ch) // 2
        resized = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        canvas = cv2.copyMakeBorder(resized, y0, self.in_h - ch - y0, x0, self.in_w - cw - x0, cv2.BORDER_REPLICATE)
        return canvas, (x0, y0, cw, ch)

    def estimate(self, rgb: np.ndarray) -> DepthResult:
        t0 = now_ms()
        canvas, box = self.letterbox(rgb)
        t1 = now_ms()
        out = self.model.predict({self.in_name: Image.fromarray(canvas)})  # synchronous
        t2 = now_ms()
        d = out[self.out_name]
        d = np.asarray(d, dtype=np.float32) if not isinstance(d, np.ndarray) else d.astype(np.float32)
        d = np.squeeze(d)
        x, y, cw, ch = box
        crop = d[y:y + ch, x:x + cw]
        h, w = rgb.shape[:2]
        full = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC if (w > cw) else cv2.INTER_AREA)
        return DepthResult(full.astype(np.float32), (self.in_w, self.in_h), box, t2 - t1, now_ms() - t0, crop.astype(np.float32))
