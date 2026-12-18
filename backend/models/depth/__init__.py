"""Monocular depth estimators.

Every estimator returns RELATIVE INVERSE DEPTH (disparity-like: larger = nearer),
float32, at the resolution of the image it was given. It is affine-invariant:
unknown scale and shift, no metric units. See docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class DepthResult:
    inverse_depth: np.ndarray   # H x W float32, same size as the input image
    model_input: tuple[int, int]  # (w, h) actually fed to the network
    content_box: tuple[int, int, int, int]  # (x, y, w, h) of the image inside the model input
    inference_ms: float         # network call only, synchronous
    total_ms: float             # preprocessing + inference + postprocessing
    native: np.ndarray | None = None  # the network's own output (model resolution, content box only)


class DepthEstimator(Protocol):
    id: str
    runtime: str

    def estimate(self, rgb: np.ndarray) -> DepthResult: ...


def create(entry: dict, **kw) -> DepthEstimator:
    if entry["runtime"].startswith("Core ML"):
        from .coreml import CoreMLDepth

        return CoreMLDepth(entry, **kw)
    if entry["runtime"].startswith("ONNX"):
        from .onnx import OnnxDepth

        return OnnxDepth(entry, **kw)
    raise ValueError(f"unknown depth runtime {entry['runtime']}")


def now_ms() -> float:
    return time.perf_counter() * 1000.0
