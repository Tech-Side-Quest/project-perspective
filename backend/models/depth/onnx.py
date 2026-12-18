"""ONNX export of Depth Anything V2 Small (onnx-community/depth-anything-v2-small).

Interface (from preprocessor_config.json and the graph):
  input  "pixel_values": float [1, 3, H, W], RGB, rescaled to 0-1 then normalised
         with ImageNet mean (0.485, 0.456, 0.406) / std (0.229, 0.224, 0.225).
         H and W are dynamic and must be multiples of 14; the reference processor
         keeps the aspect ratio with the SHORTER side >= 518 (bicubic).
  output "predicted_depth": [1, H, W], relative inverse depth.
Because the input is dynamic, portrait and landscape photos keep their aspect
ratio without padding.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from backend import config

from . import DepthResult, now_ms

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_size_for(w: int, h: int, short: int = 518, multiple: int = 14) -> tuple[int, int]:
    """Aspect-preserving size with the shorter side ~= `short`, both sides multiples of 14."""
    s = short / min(w, h)
    tw = max(multiple, int(math.ceil(w * s / multiple) * multiple))
    th = max(multiple, int(math.ceil(h * s / multiple) * multiple))
    return tw, th


class OnnxDepth:
    runtime = "ONNX Runtime"

    def __init__(self, entry: dict, providers: list[str] | None = None, short_side: int = 518):
        import onnxruntime as ort

        self.id = entry["id"]
        self.entry = entry
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.providers = providers or ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(config.model_path(entry)), opts, providers=self.providers)
        self.inp = self.sess.get_inputs()[0]
        self.dtype = np.float16 if "float16" in self.inp.type else np.float32
        self.out_name = self.sess.get_outputs()[0].name
        self.short_side = short_side

    def estimate(self, rgb: np.ndarray) -> DepthResult:
        t0 = now_ms()
        h, w = rgb.shape[:2]
        tw, th = model_size_for(w, h, self.short_side)
        x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(self.dtype)
        t1 = now_ms()
        d = self.sess.run([self.out_name], {self.inp.name: x})[0]  # synchronous
        t2 = now_ms()
        d = np.squeeze(d).astype(np.float32)
        full = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC if w > tw else cv2.INTER_AREA)
        return DepthResult(full, (tw, th), (0, 0, tw, th), t2 - t1, now_ms() - t0, d)
