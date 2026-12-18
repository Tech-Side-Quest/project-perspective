"""V4 geometry engine: Apple SHARP (single image -> metric 3D Gaussians). Runs ONLY in .venv-v4.

Uses SHARP's own predictor and post-processing unchanged (third_party/ml-sharp @ aed6527, checkpoint
sharp_2572gikvuh.pt, SHA-256 94211a75...f073d, Apple ML Research Model License: research use only).
What this module adds: explicit focal length (so V4 uses the SAME intrinsics as V1/V2/V3), timings with
device synchronisation, and memory measurements (peak physical footprint, pressure, swap).

Output convention (SHARP): OpenCV camera (x right, y down, z forward), metric units, the input camera at the
origin looking down +z. Colours are linear RGB internally; the PLY stores sRGB SH-DC like SHARP's exporter.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "v4" / "sharp" / "sharp_2572gikvuh.pt"
CHECKPOINT_SHA256 = "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d"
INTERNAL = 1536   # SHARP's fixed network resolution


def _sysmem():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.v3 import sysmem  # stdlib-only module, usable from any environment
    return sysmem


@dataclass
class MemWatch:
    """Samples memory pressure every 0.25 s while a stage runs (read-only)."""
    max_pressure: int = 0
    _stop: threading.Event = field(default_factory=threading.Event)
    _t: threading.Thread | None = None

    def __enter__(self):
        sm = _sysmem()

        def run():
            while not self._stop.is_set():
                self.max_pressure = max(self.max_pressure, sm.pressure_level())
                self._stop.wait(0.25)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


PRECISIONS = ("fp32", "fp16-autocast", "bf16-autocast")


@torch.no_grad()
def predict_image(predictor, image: np.ndarray, f_px: float, device: torch.device, precision: str = "fp32"):
    """Adapted from Apple ml-sharp, sharp/cli/predict.py (predict_image) at commit aed6527, Copyright (C) 2025
    Apple Inc., used and modified under the Apple sample-code licence reproduced in THIRD_PARTY_NOTICES.md.
    Line-for-line SHARP sharp.cli.predict.predict_image, with one addition: the NETWORK call may run under
    autocast (activations in fp16/bf16, weights stay fp32). Pre-processing and the metric unprojection
    (which uses an SVD) always run in fp32, exactly as in SHARP. Imported from here rather than from
    sharp.cli.predict because that module imports gsplat's CUDA renderer at import time."""
    import torch.nn.functional as F
    from sharp.utils.gaussians import Gaussians3D, unproject_gaussians
    internal_shape = (INTERNAL, INTERNAL)
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width]).float().to(device)
    image_resized_pt = F.interpolate(image_pt[None], size=(internal_shape[1], internal_shape[0]), mode="bilinear", align_corners=True)
    if precision == "fp32":
        gaussians_ndc = predictor(image_resized_pt, disparity_factor)
    else:
        dt = torch.float16 if precision.startswith("fp16") else torch.bfloat16
        with torch.autocast(device_type=device.type, dtype=dt):
            gaussians_ndc = predictor(image_resized_pt, disparity_factor)
        gaussians_ndc = Gaussians3D(*[t.float() for t in gaussians_ndc])
    intrinsics = torch.tensor([[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]]).float().to(device)
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height
    return unproject_gaussians(gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, internal_shape)


class SharpEngine:
    def __init__(self, device: str | None = None, precision: str = "fp32"):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.precision = precision
        self.model = None
        self.load_s = None

    def _sync(self):
        if self.device == "mps":
            torch.mps.synchronize()

    def load(self, checkpoint: Path = CHECKPOINT) -> float:
        from sharp.models import PredictorParams, create_predictor
        t = time.perf_counter()
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")   # tensors only, no pickled code
        model = create_predictor(PredictorParams())
        model.load_state_dict(state)
        del state
        model.eval().to(self.device)
        self._sync()
        self.model = model
        self.load_s = time.perf_counter() - t
        self.params = sum(p.numel() for p in model.parameters())
        return self.load_s

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, f_px: float):
        """rgb: H x W x 3 uint8 (sRGB). Returns (gaussians, stats)."""
        sm = _sysmem()
        sm.reset_interval_peak()
        swap0 = sm.swap_used()
        with MemWatch() as mw:
            t = time.perf_counter()
            g = predict_image(self.model, rgb, float(f_px), torch.device(self.device), self.precision)
            self._sync()
            dt = time.perf_counter() - t
        fp = sm.footprint()
        n = int(g.mean_vectors.flatten(0, 1).shape[0])
        stats = {"predict_s": round(dt, 2), "gaussians": n, "device": self.device, "precision": self.precision, "internal_res": INTERNAL,
                 "input_size": [int(rgb.shape[1]), int(rgb.shape[0])], "f_px": float(f_px),
                 "peak_footprint_gb": round((fp.get("interval_max_phys_footprint") or 0) / 2 ** 30, 2),
                 "lifetime_peak_footprint_gb": round((fp.get("lifetime_max_phys_footprint") or 0) / 2 ** 30, 2),
                 "max_pressure": mw.max_pressure, "swap_before_gb": round((swap0 or 0) / 2 ** 30, 2),
                 "swap_after_gb": round((sm.swap_used() or 0) / 2 ** 30, 2)}
        if self.device == "mps":
            stats["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 2 ** 30, 2)
        return g, stats

    def unload(self):
        self.model = None
        if self.device == "mps":
            torch.mps.empty_cache()


def save(g, f_px: float, size_wh: tuple[int, int], path: Path):
    """SHARP's own PLY writer (x,y,z, f_dc_0..2 [sRGB SH-DC], opacity logit, log scales, wxyz quaternion)."""
    from sharp.utils.gaussians import save_ply
    path.parent.mkdir(parents=True, exist_ok=True)
    save_ply(g, f_px, (size_wh[1], size_wh[0]), path)


def to_arrays(g) -> dict[str, np.ndarray]:
    """Gaussian parameters as float32 numpy (means, linear-RGB colours, opacities, scales, wxyz quaternions)."""
    f = lambda t: t.flatten(0, 1).detach().float().cpu().numpy()  # noqa: E731
    return {"means": f(g.mean_vectors), "colors_linear": f(g.colors), "opacities": f(g.opacities).reshape(-1),
            "scales": f(g.singular_values), "quats": f(g.quaternions)}
