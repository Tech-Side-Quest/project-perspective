"""V3 presets. Values are chosen from measurements in docs/BENCHMARKS.md (see the
'Preset selection' section there); the measured cost of each on this machine is shown in the UI.
Pure data: importable from both environments."""
from __future__ import annotations

from copy import deepcopy

DEFAULT_PROMPT = ("Seamlessly continue the surrounding photographic scene inside the masked regions, maintaining "
                  "consistent lighting, textures, perspective and object boundaries.")
DEFAULT_NEGATIVE = "text, watermark, logo, frame, border, people, person, face, blurry, cartoon, painting, distorted"

# Chosen from docs/BENCHMARKS.md ("Preset selection"). All three start from the V2 LaMa fill
# ("prefill") and regenerate it at strength 0.6: on real held-out views this scored best of every generative
# configuration (from-scratch SDXL was 3.5 dB worse and invented objects). The UI says so. SDXL also needs its
# MODEL mask dilated by 8 px: thin mask strokes otherwise vanish from the 8x-coarser latent mask and come out grey.
# Every preset defaults to the STRICT mask: in the ablation (docs/BENCHMARKS.md) regenerating the ADAPTIVE
# band moved those pixels FURTHER from the real held-out view (18.4 dB vs 20.8 dB for V2's own pixels) and, on a
# portrait, touched hair beside the eye. ADAPTIVE / MAXIMUM regions stay selectable in the UI.
PRESETS: dict[str, dict] = {
    "quick": {
        "label": "QUICK GENERATIVE",
        "mask_mode": "strict",
        "settings": {"model": "sd15-inpainting-fp16", "steps": 30, "crop": "regional", "candidates": 1, "init": "prefill",
                     "strength": 0.6, "seam_refine": True, "attention_slicing": False, "vae_tiling": False},
    },
    "high": {
        "label": "HIGH QUALITY",
        "mask_mode": "strict",
        "settings": {"model": "sdxl-inpainting-0.1-fp16", "steps": 25, "crop": "regional", "candidates": 1, "init": "prefill",
                     "strength": 0.6, "mask_dilate": 8, "seam_refine": True, "attention_slicing": True, "vae_tiling": True},
    },
    "maximum": {
        "label": "MAXIMUM QUALITY",
        "mask_mode": "strict",
        "settings": {"model": "sdxl-inpainting-0.1-fp16", "steps": 30, "crop": "regional", "candidates": 3, "init": "prefill",
                     "strength": 0.6, "mask_dilate": 8, "seam_refine": True, "attention_slicing": True, "vae_tiling": True},
    },
}
# measured on this Mac (M4, 16 GB): docs/BENCHMARKS.md.
# held-out = mean fill PSNR on 3 real Middlebury views (LaMa: 16.17 dB on the same pixels).
MEASURED: dict[str, dict] = {
    # peak_gb = GiB of V3 worker physical footprint (phys_footprint), the largest seen in the named run
    "quick": {"typical_s": 45, "peak_gb": 8.63, "heldout_db": 15.66, "note": "SD 1.5 prefill; feasibility run sd15_512_prefill, 8 cases"},
    "high": {"typical_s": 150, "peak_gb": 10.98, "heldout_db": 15.80,
             "note": "SDXL prefill + dilate8, strict mask; feasibility run sdxl_1024_prefill_dilate8 (one worker, 8 cases); ablation C per-job max 9.63"},
    "maximum": {"typical_s": 550, "peak_gb": 9.45, "heldout_db": 15.89, "note": "3 candidates x 30 steps, strict mask; ablation E_strict, 3 held-out cases"},
}

# what a user may override from the Generative Lab (anything else is refused)
def _roi(v) -> list[int]:
    v = [int(round(float(x))) for x in v]
    if len(v) != 4 or v[2] < 16 or v[3] < 16 or v[0] < 0 or v[1] < 0:
        raise ValueError("roi must be [x, y, w, h] in target-image pixels, at least 16 x 16")
    return v


# steps is the CONFIGURED schedule length; with strength s the model runs int(steps * s) of them
# ("effective steps"), which is what the progress bar and the result card report.
OVERRIDABLE = {"prompt": str, "negative_prompt": str, "seed": int, "candidates": int, "steps": int,
               "strength": float, "guidance": float, "roi": _roi, "roi_pad": float, "roi_only": bool}
LIMITS = {"candidates": (1, 4), "steps": (8, 50), "seed": (0, 2 ** 31 - 1), "strength": (0.2, 1.0),
          "guidance": (1.0, 15.0), "roi_pad": (0.0, 1.0)}


def settings_for(preset: str, overrides: dict | None = None) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    s = deepcopy(PRESETS[preset]["settings"])
    s.setdefault("prompt", DEFAULT_PROMPT)
    s.setdefault("negative_prompt", DEFAULT_NEGATIVE)
    s.setdefault("seed", 1234)
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        if k not in OVERRIDABLE:
            raise ValueError(f"setting {k!r} cannot be overridden")
        v = OVERRIDABLE[k](v)
        if k in LIMITS:
            lo, hi = LIMITS[k]
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be in [{lo}, {hi}]")
        if k in ("prompt", "negative_prompt"):
            v = v.strip()[:400]
            if k == "prompt" and not v:
                v = DEFAULT_PROMPT
        s[k] = v
    return s


MODEL_DEFAULTS = {"sdxl-inpainting-0.1-fp16": {"steps": 30, "strength": 0.99, "guidance": 8.0},
                  "sd15-inpainting-fp16": {"steps": 30, "strength": 1.0, "guidance": 7.5}}   # mirrors engine.MODELS


def effective_steps(settings: dict) -> int:
    """Denoising steps the model actually runs per crop and candidate (diffusers: int(steps * strength))."""
    d = MODEL_DEFAULTS.get(settings.get("model"), {"steps": 30, "strength": 1.0})
    steps = settings.get("steps") or d["steps"]
    strength = settings.get("strength") if settings.get("strength") is not None else d["strength"]
    return max(1, int(steps * strength))


def public() -> dict:
    return {k: {"label": v["label"], "mask_mode": v["mask_mode"], **{kk: v["settings"].get(kk) for kk in ("model", "steps", "candidates", "crop", "init", "strength", "guidance")},
                "measured": MEASURED.get(k)} for k, v in PRESETS.items()} | {"_default_prompt": DEFAULT_PROMPT, "_default_negative": DEFAULT_NEGATIVE}
