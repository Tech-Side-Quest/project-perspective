"""V3 generative engine. Runs ONLY inside .venv-v3 (torch + diffusers); imports nothing from the app.

Input: an RGB render (H x W x 3 uint8) and a boolean mask of pixels the generator may write.
Output: final = render * (1 - mask) + generated * mask, byte-identical outside the mask (asserted).

Crop strategies
  full       the whole frame, resized so its long side = work_res
  expanded   one crop: the mask's bounding box + `context` of its size on each side
  regional   one crop per group of nearby mask components (each >= work_res where the frame allows,
             so small holes get the model's full resolution); processed in sequence, each crop
             sees the fills of the previous ones (no double-generation seams)
Seam refinement (optional, inside the mask only): the colour difference between the decoded model
output and the true render in a thin ring OUTSIDE the mask is diffused into the mask with a
normalised Gaussian, fading with distance (a low-frequency colour match, no pixel outside changes).
"""
from __future__ import annotations

import gc
import hashlib
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models" / "v3"
from .presets import DEFAULT_NEGATIVE, DEFAULT_PROMPT  # noqa: E402  (pure data module)

MODELS = {
    "sdxl-inpainting-0.1-fp16": {"kind": "sdxl", "native": 1024, "steps": 30, "guidance": 8.0, "strength": 0.99,
                                 "label": "SDXL Inpainting 0.1 (fp16)"},
    "sd15-inpainting-fp16": {"kind": "sd15", "native": 512, "steps": 30, "guidance": 7.5, "strength": 1.0,
                             "label": "Stable Diffusion 1.5 Inpainting (fp16)"},
}


class Cancelled(RuntimeError):
    pass


class MemoryPressure(RuntimeError):
    pass


@dataclass
class Settings:
    model: str = "sdxl-inpainting-0.1-fp16"
    steps: int | None = None
    guidance: float | None = None
    strength: float | None = None
    seed: int = 1234
    candidates: int = 1
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str | None = DEFAULT_NEGATIVE
    crop: str = "regional"          # full | expanded | regional
    work_res: int | None = None     # long side given to the model; None = the model's native size
    context: float = 0.5            # crop margin as a fraction of the region size
    init: str = "render"            # render (holes black, model card default) | prefill (caller supplies a fill)
    seam_refine: bool = True
    mask_dilate: int = 0            # px dilation of the MODEL's mask (writes still use the exact mask)
    hide_context: bool = False      # also mask the caller's `hide` pixels (near foreground) for the MODEL only:
                                    # it cannot copy the occluder into the hole; hidden pixels are never written
    attention_slicing: bool = False
    vae_tiling: bool = False
    unload_text_encoders: bool = True
    max_crops: int = 6
    # localized reconstruction (V3.1): a user-selected region [x, y, w, h] in target-image pixels is
    # processed LAST in its own crop (padded by roi_pad x its size on each side, aspect kept, ~work_res^2
    # model pixels); only mask pixels inside the ROI are written by that pass, feathered in over ~1/64 of
    # the long side at the ROI edge so it meets the surrounding fill without a straight seam.
    roi: list | None = None
    roi_pad: float = 0.25
    roi_only: bool = False          # True: the model writes ONLY inside the ROI; the rest of the mask keeps
                                    # the prefill (LaMa) - the hybrid LaMa + local SDXL workflow

    def resolved(self) -> "Settings":
        m = MODELS[self.model]
        return Settings(**{**asdict(self), "steps": self.steps or m["steps"],
                           "guidance": self.guidance if self.guidance is not None else m["guidance"],
                           "strength": self.strength if self.strength is not None else m["strength"],
                           "work_res": self.work_res or m["native"]})


@dataclass
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0


# ----------------------------------------------------------------------------- small image ops (torch, CPU)
def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0 or not mask.any():
        return mask.copy()
    t = _t(mask)[None, None]
    return (F.max_pool2d(t, 2 * r + 1, 1, r)[0, 0] > 0.5).numpy()


def gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of H x W x C (or H x W) float32, replicate padding."""
    r = max(1, int(3 * sigma))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    t = _t(img)
    t = t[..., None] if t.ndim == 2 else t
    t = t.permute(2, 0, 1)[:, None]  # C,1,H,W
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    out = t[:, 0].permute(1, 2, 0).numpy()
    return out[..., 0] if img.ndim == 2 else out


def components(mask: np.ndarray) -> list[Box]:
    """Bounding boxes of 8-connected components (union-find on a coarse 8 px grid is enough for
    crop planning; exact pixels never matter here)."""
    h, w = mask.shape
    g = 8
    gh, gw = math.ceil(h / g), math.ceil(w / g)
    pad = np.zeros((gh * g, gw * g), bool)
    pad[:h, :w] = mask
    cells = pad.reshape(gh, g, gw, g).any(axis=(1, 3))
    lab = np.zeros(cells.shape, np.int32)
    boxes, n = [], 0
    for y, x in zip(*np.nonzero(cells)):
        if lab[y, x]:
            continue
        n += 1
        stack = [(y, x)]
        lab[y, x] = n
        y0, y1, x0, x1 = y, y, x, x
        while stack:
            cy, cx = stack.pop()
            y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < gh and 0 <= nx < gw and cells[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = n
                        stack.append((ny, nx))
        boxes.append(Box(x0 * g, y0 * g, min(w, (x1 + 1) * g), min(h, (y1 + 1) * g)))
    return boxes


def _split_long(comps: list[Box], mask: np.ndarray, work_res: int) -> list[Box]:
    """A component much longer than work_res (an out-of-frame strip, a long silhouette tear) is cut
    into tiles of ~work_res along its long axis, each shrunk to the mask pixels it contains."""
    out = []
    for b in comps:
        n = max(1, math.ceil(max(b.w, b.h) / work_res))
        if n == 1:
            out.append(b)
            continue
        for k in range(n):
            if b.w >= b.h:
                t = Box(b.x0 + b.w * k // n, b.y0, b.x0 + b.w * (k + 1) // n, b.y1)
            else:
                t = Box(b.x0, b.y0 + b.h * k // n, b.x1, b.y0 + b.h * (k + 1) // n)
            ys, xs = np.nonzero(mask[t.y0:t.y1, t.x0:t.x1])
            if len(ys):
                out.append(Box(t.x0 + int(xs.min()), t.y0 + int(ys.min()), t.x0 + int(xs.max()) + 1, t.y0 + int(ys.max()) + 1))
    return out


def _grow(b: Box, margin_x: int, margin_y: int, min_side: int, w: int, h: int) -> Box:
    cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    bw = max(b.w + 2 * margin_x, min(min_side, w))
    bh = max(b.h + 2 * margin_y, min(min_side, h))
    x0 = int(round(min(max(cx - bw / 2, 0), max(w - bw, 0))))
    y0 = int(round(min(max(cy - bh / 2, 0), max(h - bh, 0))))
    return Box(x0, y0, min(w, x0 + int(bw)), min(h, y0 + int(bh)))


def plan(mask: np.ndarray, strategy: str, work_res: int, context: float, max_crops: int) -> list[Box]:
    h, w = mask.shape
    if not mask.any():
        return []
    if strategy == "full":
        return [Box(0, 0, w, h)]
    comps = components(mask)
    if strategy == "expanded":
        comps = [Box(min(b.x0 for b in comps), min(b.y0 for b in comps), max(b.x1 for b in comps), max(b.y1 for b in comps))]
    if strategy == "regional":
        comps = _split_long(comps, mask, work_res)
    # margin from the component's SHORT side: a thin border strip still gets a square of context,
    # not a margin proportional to its length (min_side = work_res guarantees native resolution)
    boxes = [_grow(b, int(min(b.w, b.h) * context) + 16, int(min(b.w, b.h) * context) + 16, work_res, w, h) for b in comps]
    # merge overlapping crops while the union stays <= 1.5 x work_res on its long side (one model
    # call at near-native scale); larger unions stay separate - overlap is fine, crops are chained
    cap = int(1.5 * work_res) if strategy == "regional" else 10 ** 9
    merged = True
    while merged and len(boxes) > 1:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                u = Box(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))
                if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1 and max(u.w, u.h) <= cap:
                    boxes[i] = u
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    if len(boxes) > max_crops:
        return plan(mask, "expanded", work_res, context, max_crops)
    return sorted(boxes, key=lambda b: (b.y0, b.x0))


def roi_box(roi: list, pad: float, w: int, h: int) -> tuple[Box, Box]:
    """(inner ROI clipped to the frame, padded context crop). Padding is a fraction of the ROI's own size,
    so the crop keeps the ROI's aspect ratio except where the frame edge clips it."""
    x, y, bw, bh = (int(v) for v in roi)
    inner = Box(max(0, x), max(0, y), min(w, x + bw), min(h, y + bh))
    if inner.w < 8 or inner.h < 8:
        raise ValueError("roi lies outside the image or is smaller than 8 x 8 after clipping")
    px, py = int(round(inner.w * pad)), int(round(inner.h * pad))
    return inner, Box(max(0, inner.x0 - px), max(0, inner.y0 - py), min(w, inner.x1 + px), min(h, inner.y1 + py))


def model_dims(bw: int, bh: int, work_res: int, kind: str) -> tuple[int, int]:
    """Model input size: long side = work_res, multiples of 64. SDXL keeps ~work_res^2 pixels
    (its training buckets), so a wide crop is not starved; SD1.5 caps the long side."""
    if kind == "sdxl":
        s = math.sqrt(work_res * work_res / (bw * bh))
        s = min(s, 1536 / max(bw, bh))
    else:
        s = work_res / max(bw, bh)
    return max(64, int(round(bw * s / 64)) * 64), max(64, int(round(bh * s / 64)) * 64)


def seam_refine(render: np.ndarray, gen: np.ndarray, decoded: np.ndarray, decoded_ok: np.ndarray, mask: np.ndarray,
                ring_px: int, sigma: float) -> tuple[np.ndarray, float]:
    """Diffuse the colour drift of the model (render - decoded model output, measured in a thin ring
    just OUTSIDE the mask, where both are known) into the mask, fading with distance.
    gen: the generated image (only mask pixels are used); decoded: the model's full decoded output
    resampled to frame size, valid where decoded_ok. Returns (refined gen, mean ring drift 0-255)."""
    # skip the first `gap` px beside the mask: resampling to/from the model size bleeds the hole's
    # content into them (measured: drift read 6.8 instead of the true 3.0 without the gap)
    gap = 2
    ring = dilate(mask, ring_px + gap) & ~dilate(mask, gap) & decoded_ok
    if not ring.any() or not mask.any():
        return gen, 0.0
    g = gen.astype(np.float32)
    delta = (render.astype(np.float32) - decoded.astype(np.float32)) * ring[..., None]
    num = gaussian(delta, sigma)
    den = gaussian(ring.astype(np.float32), sigma)
    corr = num / np.maximum(den, 1e-4)[..., None] * np.clip(den / 0.05, 0, 1)[..., None]
    out = g.copy()
    out[mask] = g[mask] + corr[mask]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), float(np.abs(delta[ring]).mean())


def seam_error(final: np.ndarray, mask: np.ndarray, px: int = 3) -> float:
    """Mean colour step across the mask boundary: |mean(inside band) - mean(outside band)| over local
    windows, 0-255. Lower = less visible seam. Content-agnostic; NOT a realism score."""
    inner = dilate(~mask, px) & mask
    outer = dilate(mask, px) & ~mask
    if not inner.any() or not outer.any():
        return 0.0
    f = final.astype(np.float32)
    mi = gaussian(f * inner[..., None], 6) / np.maximum(gaussian(inner.astype(np.float32), 6), 1e-4)[..., None]
    mo = gaussian(f * outer[..., None], 6) / np.maximum(gaussian(outer.astype(np.float32), 6), 1e-4)[..., None]
    band = inner | outer
    return float(np.abs(mi - mo)[band].mean())


# ----------------------------------------------------------------------------- the engine
class Engine:
    def __init__(self, device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.model_id: str | None = None
        self.pipe = None
        self.embed_cache: dict[str, dict] = {}
        self.text_encoders_loaded = False
        self.load_ms = 0.0
        self.flags: dict = {}
        self.guard = None  # optional callable run every step; raises MemoryPressure to abort

    # -- loading
    def load(self, model_id: str, attention_slicing: bool = False, vae_tiling: bool = False) -> float:
        if self.model_id == model_id and self.pipe is not None:
            self._apply_flags(attention_slicing, vae_tiling)
            return 0.0
        self.unload()
        from diffusers import StableDiffusionInpaintPipeline, StableDiffusionXLInpaintPipeline
        path = MODELS_DIR / model_id
        if not (path / "model_index.json").exists():
            raise FileNotFoundError(f"model {model_id} is not installed (run scripts/download_v3_models.py)")
        t = time.perf_counter()
        kind = MODELS[model_id]["kind"]
        common = dict(dtype=self.dtype, variant="fp16", use_safetensors=True, local_files_only=True)
        if kind == "sdxl":
            pipe = StableDiffusionXLInpaintPipeline.from_pretrained(path, **common)
        else:
            pipe = StableDiffusionInpaintPipeline.from_pretrained(path, safety_checker=None, requires_safety_checker=False, **common)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(self.device)
        self.model_id = model_id
        self.text_encoders_loaded = True
        self.embed_cache = {}
        self.flags = {}
        self._apply_flags(attention_slicing, vae_tiling)
        self._sync()
        self.load_ms = (time.perf_counter() - t) * 1000
        return self.load_ms

    def _apply_flags(self, attention_slicing: bool, vae_tiling: bool) -> None:
        if self.flags.get("slicing") != attention_slicing:
            (self.pipe.enable_attention_slicing if attention_slicing else self.pipe.disable_attention_slicing)()
            self.flags["slicing"] = attention_slicing
        if self.flags.get("tiling") != vae_tiling:
            (self.pipe.vae.enable_tiling if vae_tiling else self.pipe.vae.disable_tiling)()
            self.flags["tiling"] = vae_tiling

    def unload(self) -> None:
        self.pipe = None
        self.model_id = None
        self.embed_cache = {}
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()

    def _sync(self) -> None:
        if self.device == "mps":
            torch.mps.synchronize()

    def mps_memory(self) -> dict:
        if self.device != "mps":
            return {}
        return {"mps_allocated": int(torch.mps.current_allocated_memory()), "mps_driver": int(torch.mps.driver_allocated_memory())}

    # -- prompts (embeddings cached; text encoders can then be dropped from memory)
    def _reload_text_encoders(self) -> None:
        from transformers import CLIPTextModel, CLIPTextModelWithProjection
        path = MODELS_DIR / self.model_id
        kw = dict(dtype=self.dtype, variant="fp16", use_safetensors=True, local_files_only=True)
        self.pipe.text_encoder = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", **kw).to(self.device)
        if MODELS[self.model_id]["kind"] == "sdxl":
            self.pipe.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(path, subfolder="text_encoder_2", **kw).to(self.device)
        self.text_encoders_loaded = True

    def embeddings(self, prompt: str, negative: str | None, unload_after: bool) -> dict:
        key = hashlib.sha1(f"{self.model_id}|{prompt}|{negative}".encode()).hexdigest()
        if key in self.embed_cache:
            return self.embed_cache[key]
        if not self.text_encoders_loaded:
            self._reload_text_encoders()
        with torch.no_grad():
            if MODELS[self.model_id]["kind"] == "sdxl":
                pe, npe, ppe, nppe = self.pipe.encode_prompt(prompt=prompt, device=self.device, num_images_per_prompt=1,
                                                             do_classifier_free_guidance=True, negative_prompt=negative or None)
                emb = {"prompt_embeds": pe, "negative_prompt_embeds": npe, "pooled_prompt_embeds": ppe,
                       "negative_pooled_prompt_embeds": nppe}
            else:
                pe, npe = self.pipe.encode_prompt(prompt, self.device, 1, True, negative or None)
                emb = {"prompt_embeds": pe, "negative_prompt_embeds": npe}
        self.embed_cache[key] = emb
        if unload_after:
            self.pipe.text_encoder = None
            if hasattr(self.pipe, "text_encoder_2"):
                self.pipe.text_encoder_2 = None
            self.text_encoders_loaded = False
            gc.collect()
            if self.device == "mps":
                torch.mps.empty_cache()
        return emb

    # -- one diffusion call
    def _diffuse(self, image: np.ndarray, mask: np.ndarray, size: tuple[int, int], st: Settings, emb: dict, seed: int,
                 on_step, cancel) -> np.ndarray:
        W, H = size
        img = Image.fromarray(image).resize((W, H), Image.LANCZOS)
        m = Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)
        gen = torch.Generator("cpu").manual_seed(seed)

        def cb(pipe, i, t, kw):
            if cancel and cancel():
                raise Cancelled("cancelled by user")
            if self.guard:
                self.guard()  # may raise MemoryPressure
            if on_step:
                on_step(i + 1)
            return kw

        kw = dict(image=img, mask_image=m, height=H, width=W, num_inference_steps=st.steps, guidance_scale=st.guidance,
                  strength=st.strength, generator=gen, callback_on_step_end=cb, output_type="np", **emb)
        with torch.no_grad():
            out = self.pipe(**kw).images[0]
        self._sync()
        if self.device == "mps":
            torch.mps.empty_cache()
        return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)

    def steps_per_candidate(self, st: Settings) -> int:
        st = st.resolved()
        return max(1, int(st.steps * st.strength))

    def inpaint(self, render: np.ndarray, mask: np.ndarray, st: Settings, prefill: np.ndarray | None = None,
                on_progress=None, cancel=None, hide: np.ndarray | None = None) -> dict:
        """Returns {'candidates': [{'seed', 'final', 'generated', 'seam_error', ...}], 'crops': [...], timings}."""
        st = st.resolved()
        if render.shape[:2] != mask.shape or render.dtype != np.uint8 or render.ndim != 3:
            raise ValueError("render must be H x W x 3 uint8 and mask H x W")
        mask = mask.astype(bool)
        t_all = time.perf_counter()
        load_ms = self.load(st.model, st.attention_slicing, st.vae_tiling)
        t = time.perf_counter()
        emb = self.embeddings(st.prompt, st.negative_prompt, st.unload_text_encoders)
        self._sync()
        prompt_ms = (time.perf_counter() - t) * 1000
        kind = MODELS[st.model]["kind"]
        h, w = mask.shape
        inside_roi = core = roi_w = None
        roi_idx = -1
        if st.roi:
            if st.roi_only and st.init != "prefill":
                raise ValueError("roi_only needs init='prefill': the rest of the mask keeps the prefill fill")
            inner, ctx = roi_box(st.roi, st.roi_pad, w, h)
            inside_roi = np.zeros_like(mask)
            inside_roi[inner.y0:inner.y1, inner.x0:inner.x1] = True
            if not (mask & inside_roi).any():
                raise ValueError("the selected region contains no authorized pixels")
            # The ROI pass runs LAST and is feathered in: its weight rises from 0 at the ROI edge to 1 at `feather`
            # px inside, so the region blends into what surrounds it (the rest of the generation, or the LaMa
            # prefill with roi_only) instead of meeting it at a straight seam. Frame edges need no feather.
            feather = max(4, round(max(h, w) / 64))
            yy, xx = np.mgrid[0:h, 0:w]
            big = np.float32(1e9)
            d = np.minimum.reduce([np.where(inner.x0 > 0, xx - inner.x0, big), np.where(inner.x1 < w, inner.x1 - 1 - xx, big),
                                   np.where(inner.y0 > 0, yy - inner.y0, big), np.where(inner.y1 < h, inner.y1 - 1 - yy, big)])
            roi_w = np.clip((d + 0.5) / feather, 0.0, 1.0).astype(np.float32) * inside_roi
            core = inside_roi & (roi_w >= 1.0)
            rest = mask & ~core        # the rest passes also cover the feather band, so both sides of the blend exist
            boxes = ([] if st.roi_only else plan(rest, st.crop, st.work_res, st.context, st.max_crops)) + [ctx]
            roi_idx = len(boxes) - 1
        else:
            boxes = plan(mask, st.crop, st.work_res, st.context, st.max_crops)
        steps_each = self.steps_per_candidate(st)
        total_steps = steps_each * len(boxes) * st.candidates
        done_steps = [0]
        results = []
        crops_info = []
        for ci in range(st.candidates):
            seed = st.seed + ci
            if st.init == "prefill" and (prefill is None or prefill.shape != render.shape):
                raise ValueError("init='prefill' needs a prefill image of the render's size")  # never silently run another config
            if st.init == "prefill" and not np.array_equal(prefill[~mask], render[~mask]):
                raise ValueError("the prefill differs from the render outside the mask: it must be filled for THIS mask")
            base = (prefill if st.init == "prefill" else render).copy()
            work = base.copy()
            decoded = render.copy()           # the model's own decoded output (all pixels of each crop)
            decoded_ok = np.zeros_like(mask)
            filled = np.zeros_like(mask)
            t_c = time.perf_counter()
            for bi, b in enumerate(boxes):
                sl = (slice(b.y0, b.y1), slice(b.x0, b.x1))
                is_roi = bi == roi_idx
                if is_roi:
                    write = mask[sl] & inside_roi[sl]   # the ROI pass writes only inside the ROI itself (feathered)
                elif inside_roi is not None:
                    write = mask[sl] & ~core[sl] & ~filled[sl]
                else:
                    write = mask[sl] & ~filled[sl]
                if not write.any():
                    continue
                model_mask = dilate(write, st.mask_dilate) if st.mask_dilate else write
                if st.hide_context and hide is not None:
                    model_mask = model_mask | (hide[sl] & ~filled[sl])
                size = model_dims(b.w, b.h, st.work_res, kind)
                t_b = time.perf_counter()

                def step(i, _bi=bi):
                    done_steps[0] += 1
                    if on_progress:
                        on_progress({"candidate": ci + 1, "crop": _bi + 1, "crops": len(boxes), "step": done_steps[0],
                                     "total_steps": total_steps})

                out = self._diffuse(work[sl], model_mask, size, st, emb, seed + 1000 * bi, step, cancel)
                back = np.asarray(Image.fromarray(out).resize((b.w, b.h), Image.LANCZOS))
                region = work[sl]
                if is_roi:
                    wgt = roi_w[sl][write][:, None]
                    region[write] = np.clip(np.rint(wgt * back[write] + (1 - wgt) * region[write]), 0, 255).astype(np.uint8)
                else:
                    region[write] = back[write]
                dec = decoded[sl]
                fresh = ~decoded_ok[sl]
                dec[fresh] = back[fresh]
                decoded_ok[sl] = True
                filled[sl] |= write
                if ci == 0:
                    crops_info.append({"box": [b.x0, b.y0, b.w, b.h], "model_input": list(size),
                                       "role": "roi" if is_roi else "mask",
                                       "written_px": int(write.sum()),
                                       "scale": round(size[0] / b.w, 3), "ms": round((time.perf_counter() - t_b) * 1000, 1)})
            gen_ms = (time.perf_counter() - t_c) * 1000
            generated = work
            drift = None
            seam_raw = None
            if st.seam_refine:
                seam_raw = seam_error(np.where(mask[..., None], work, render), mask)
                # correct only what the model wrote (with roi_only the LaMa pixels are left as LaMa made them);
                # the drift reference is what actually surrounds the written pixels: `work` outside them is the
                # render outside the mask (identical by construction) and the prefill inside the rest of the mask
                generated, drift = seam_refine(work, work, decoded, decoded_ok, mask & filled, max(2, round(max(mask.shape) / 256)),
                                               max(4.0, max(mask.shape) / 64))
                if roi_w is not None and st.roi_only:
                    # roi_only: outside the ROI is the (uncorrected) LaMa prefill, so the colour correction fades in
                    # with the ROI's feather weight. Without roi_only both sides of the band are model output and both
                    # get the full correction (measured: scaling it there re-created a step, 2.77 -> 4.85)
                    wfull = np.where(inside_roi, roi_w, 1.0).astype(np.float32)[..., None]
                    generated = np.clip(np.rint(work + wfull * (generated.astype(np.float32) - work)), 0, 255).astype(np.uint8)
            final = render.copy()
            final[mask] = generated[mask]
            if not np.array_equal(final[~mask], render[~mask]):  # the contract, checked every time
                raise AssertionError("pixel-preservation contract violated")
            results.append({"seed": seed, "final": final, "generated": generated, "generation_ms": round(gen_ms, 1),
                            "model_written_px": int((mask & filled).sum()), "prefill_kept_px": int((mask & ~filled).sum()),
                            "seam_error": round(seam_error(final, mask), 3),
                            "seam_error_unrefined": None if seam_raw is None else round(seam_raw, 3),
                            "model_colour_drift": None if drift is None else round(drift, 3)})
        best = min(range(len(results)), key=lambda i: results[i]["seam_error"])
        return {"candidates": results, "selected": best,
                "selection_rule": "lowest seam_error (boundary colour step; automatic, not a realism judgement)" if len(results) > 1 else "single candidate",
                "crops": crops_info, "load_ms": round(load_ms, 1), "prompt_ms": round(prompt_ms, 1),
                "total_ms": round((time.perf_counter() - t_all) * 1000, 1), "steps_per_crop": steps_each,
                "settings": asdict(st), "model_label": MODELS[st.model]["label"], "device": self.device,
                "dtype": str(self.dtype).replace("torch.", "")}
