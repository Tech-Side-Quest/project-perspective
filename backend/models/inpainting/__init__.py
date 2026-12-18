"""LaMa inpainting through ONNX Runtime.

Two export conventions are supported (inspected from the graphs and model cards):
  * Carve/LaMa-ONNX lama_fp32.onnx: inputs "image" [B,3,512,512] RGB 0-1 and
    "mask" [B,1,512,512] (1 = hole); output "output" [B,3,512,512].
  * g-ronimo/lama: single input "input" [1,4,H,W] = RGB 0-1 with the hole zeroed,
    plus the binary mask (1 = hole) as channel 3; output [1,3,H,W] RGB 0-1.
The output range is detected per model at load time by a calibration run
(some exports return 0-255), so colours are never silently scaled wrong.
Mask polarity (1 = region to synthesise) is verified by tests/integration.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from backend import config


@dataclass
class InpaintResult:
    rgb: np.ndarray        # same size as the input, uint8
    inference_ms: float    # network call only (synchronous)
    model_input: tuple[int, int]


class LamaOnnx:
    runtime = "ONNX Runtime"

    def __init__(self, entry: dict, providers: list[str] | None = None, threads: int = 0):
        import onnxruntime as ort

        self.id = entry["id"]
        self.entry = entry
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if threads:
            opts.intra_op_num_threads = threads
        self.providers = providers or ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(config.model_path(entry)), opts, providers=self.providers)
        ins = self.sess.get_inputs()
        self.two_inputs = len(ins) == 2
        self.names = [i.name for i in ins]
        shape = ins[0].shape
        self.fixed = isinstance(shape[2], int) and isinstance(shape[3], int)
        self.size = (int(shape[3]), int(shape[2])) if self.fixed else None  # (w, h)
        self.out_name = self.sess.get_outputs()[0].name
        self.out_scale = self._calibrate()

    def _run(self, img01: np.ndarray, mask01: np.ndarray) -> np.ndarray:
        x = img01.transpose(2, 0, 1)[None].astype(np.float32)
        m = mask01[None, None].astype(np.float32)
        if self.two_inputs:
            feeds = {self.names[0]: x, self.names[1]: m}
        else:
            feeds = {self.names[0]: np.concatenate([x * (1 - m), m], axis=1)}
        return self.sess.run([self.out_name], feeds)[0][0].transpose(1, 2, 0)

    def _calibrate(self) -> float:
        """Detect whether the export returns 0-1 or 0-255 using a mid-grey test image."""
        w, h = self.size or (256, 256)
        img = np.full((h, w, 3), 0.5, np.float32)
        mask = np.zeros((h, w), np.float32)
        mask[h // 4:h // 2, w // 4:w // 2] = 1
        out = self._run(img, mask)
        return 255.0 if float(np.median(out)) > 2.0 else 1.0

    def inpaint(self, rgb: np.ndarray, mask: np.ndarray) -> InpaintResult:
        """rgb: HxWx3 uint8; mask: HxW bool (True = synthesise). For fixed-size models
        the caller must pass exactly the model size (see services.inpainting_service)."""
        h, w = rgb.shape[:2]
        img = rgb.astype(np.float32) / 255.0
        m = (mask > 0).astype(np.float32)
        if self.fixed:
            if (w, h) != self.size:
                raise ValueError(f"model expects {self.size}, got {(w, h)}")
            ph, pw = h, w
        else:  # pad to a multiple of 32 with reflection; crop the output back
            ph, pw = -(-h // 32) * 32, -(-w // 32) * 32
            img = cv2.copyMakeBorder(img, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
            m = cv2.copyMakeBorder(m, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
        t0 = time.perf_counter()
        out = self._run(img, m)
        ms = (time.perf_counter() - t0) * 1000
        out = out[:h, :w] / self.out_scale
        return InpaintResult(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), ms, (pw, ph))


def create(entry: dict, **kw) -> LamaOnnx:
    return LamaOnnx(entry, **kw)
