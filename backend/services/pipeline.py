"""Session state and the end-to-end pipeline:
photo -> relative depth -> scene mesh -> novel view -> missing-region mask -> repair -> export.

All state lives in memory (plus the untouched original upload in runtime/sessions/<id>/).
Nothing is sent anywhere; nothing persists after the session is cleared.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .. import config
from ..geometry import masks as maskgen
from ..geometry.camera import CameraState, Intrinsics
from ..geometry import depth_refine
from ..geometry.depth_conversion import DepthMapping, normalise_inverse, scene_depth
from ..geometry.reconstruction import Mesh, build_mesh
from ..geometry.visibility import render as render_view
from ..processing import compositing, depth_vis, metrics
from ..processing.image_io import DecodedImage, diagonal_fov_from_35mm, encode, fit_long_side
from . import registry
from ..geometry import parallax as parallax_mod

DEFAULT_DIAG_FOV = 60.0  # assumed when the photo carries no focal-length EXIF (documented)
PREVIEW_LONG_SIDE = 1024


class PipelineError(RuntimeError):
    """User-facing error (message is safe to show)."""


class StaleRequest(PipelineError):
    pass


@dataclass
class SceneParams:
    depth_range: float = 4.0
    edge_threshold: float = 0.08
    edge_snap: bool = False              # v1 = True; the step upsampler makes it redundant (ablation E_snap_on)
    mesh_density: int = 640
    lo_percentile: float = 2.0
    hi_percentile: float = 98.0
    source_fov_deg: float | None = None  # diagonal; None = EXIF or default
    # --- quality corrections (docs/ARCHITECTURE.md). profile("v1") reproduces the shipped v1 exactly.
    depth_upsampling: str = "step"       # depth_refine.METHODS; v1 = "bicubic"
    edge_metric: str = "ratio"           # reconstruction.build_mesh
    stretch_metric: str = "relative"     # visibility.render; v1 = "raw"
    stretch_max: float = 1.6             # discontinuity triangles stay textured while relative stretch <= this
    supersample: int = 1                 # reference-renderer anti-aliasing (k x k samples per pixel)
    artifact_stretch: float | None = 3.0  # masks category 5 BOUNDARY; None = off (v1). 2.0 tested: more fill, lower PSNR
    bg_only_seam: bool = True            # seam band grows into background only; v1 = False
    context_px: int = 0                  # LaMa context exclusion of nearby foreground (px at a 1024 px view). OFF by
                                         # default: 12 removes a mug's ghost handle but cuts a dark notch into the
                                         # portrait's jaw and costs 0.26 dB on Middlebury. Opt-in in the Depth panel.
    chain_crops: bool = True             # later LaMa crops see earlier fills as context; v1 = False (refilled -> seams)

    @staticmethod
    def profile(name: str, **overrides) -> "SceneParams":
        base = {"v1": dict(depth_upsampling="bicubic", edge_snap=True, edge_metric="ratio", stretch_metric="raw",
                           stretch_max=1.6, supersample=1, artifact_stretch=None, bg_only_seam=False, context_px=0,
                           chain_crops=False),
                "v2": {}}[name]
        return SceneParams(**{**base, **overrides})

    def validate(self) -> "SceneParams":
        if self.depth_upsampling not in depth_refine.METHODS:
            raise PipelineError(f"depth upsampling must be one of {', '.join(depth_refine.METHODS)}")
        if self.edge_metric not in ("ratio", "inverse") or self.stretch_metric not in ("raw", "relative"):
            raise PipelineError("invalid edge or stretch metric")
        if not (1.0 <= self.stretch_max <= 4) or self.supersample not in (1, 2, 3):
            raise PipelineError("invalid stretch limit or supersampling factor")
        if self.artifact_stretch is not None and not (1.2 <= self.artifact_stretch <= 10):
            raise PipelineError("artifact stretch must be between 1.2 and 10")
        if not (0 <= self.context_px <= 64):
            raise PipelineError("context exclusion must be between 0 and 64 px")
        if not (1.5 <= self.depth_range <= 12):
            raise PipelineError("depth range must be between 1.5 and 12")
        if not (0.01 <= self.edge_threshold <= 0.5):
            raise PipelineError("edge threshold must be between 0.01 and 0.5")
        if not (128 <= self.mesh_density <= 1024):
            raise PipelineError("mesh density must be between 128 and 1024")
        if not (0 <= self.lo_percentile < self.hi_percentile <= 100):
            raise PipelineError("invalid depth percentiles")
        if self.source_fov_deg is not None and not (20 <= self.source_fov_deg <= 120):
            raise PipelineError("source field of view must be between 20 and 120 degrees")
        return self


@dataclass
class View:
    id: str
    camera: CameraState
    size: tuple[int, int]
    raw: np.ndarray
    valid: np.ndarray
    mask: np.ndarray
    categories: np.ndarray
    stats: dict
    depth: np.ndarray | None = None
    disoccluded: np.ndarray | None = None
    fx: float = 1.0
    context_exclude: np.ndarray | None = None
    stretch: np.ndarray | None = None
    quick: np.ndarray | None = None
    ai: np.ndarray | None = None
    ai_stats: dict | None = None


@dataclass
class Session:
    id: str
    image: DecodedImage
    rgb: np.ndarray                       # working copy (<= WORKING_LONG_SIDE)
    source_name: str
    created: float = field(default_factory=time.time)
    inverse: np.ndarray | None = None     # raw model output at working size
    native_depth: np.ndarray | None = None  # raw model output at the network's own resolution
    upsampled: dict = field(default_factory=dict)  # depth upsampling method -> inverse depth at working size
    depth_info: dict | None = None
    params: SceneParams = field(default_factory=SceneParams)
    norm: np.ndarray | None = None        # normalised inverse depth, 1 = near
    z: np.ndarray | None = None
    intr: Intrinsics | None = None
    mesh: Mesh | None = None
    scene_version: int = 0
    # A rebuild with parameters already built on the current depth gets that build's version back:
    # the build is deterministic (verified byte-identical renders), so view ids, LaMa results and
    # V3 results from the earlier build stay valid after a V2 -> V1 -> V2 switch.
    # Cleared whenever depth is re-estimated; new versions always come from the counter.
    version_counter: int = 0
    param_versions: dict = field(default_factory=dict)
    scene_info: dict | None = None
    views: "OrderedDict[str, View]" = field(default_factory=OrderedDict)
    latest_inpaint: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def dir(self):
        return config.SESSIONS_DIR / self.id

    def fov_info(self) -> tuple[float, str]:
        if self.params.source_fov_deg:
            return self.params.source_fov_deg, "manual"
        if self.image.focal_35mm:
            return round(diagonal_fov_from_35mm(self.image.focal_35mm), 2), "EXIF 35 mm-equivalent focal length"
        return DEFAULT_DIAG_FOV, "assumed default (no focal-length metadata)"


class Store:
    def __init__(self):
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()
        self.lock = threading.Lock()

    def add(self, image: DecodedImage, original_bytes: bytes, source_name: str) -> Session:
        sid = uuid.uuid4().hex[:12]
        rgb = fit_long_side(image.rgb, config.WORKING_LONG_SIDE)
        s = Session(sid, image, np.ascontiguousarray(rgb), source_name)
        s.dir.mkdir(parents=True, exist_ok=True)
        ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "HEIF": "heic", "MPO": "jpg"}.get(image.format, "bin")
        (s.dir / f"original.{ext}").write_bytes(original_bytes)  # preserved, never modified
        with self.lock:
            self.sessions[sid] = s
            while len(self.sessions) > config.MAX_SESSIONS:
                old_id, _ = self.sessions.popitem(last=False)
                shutil.rmtree(config.SESSIONS_DIR / old_id, ignore_errors=True)
        image.rgb = None  # drop the full-resolution decode; the original file is on disk
        return s

    def get(self, sid: str) -> Session:
        with self.lock:
            s = self.sessions.get(sid)
            if s is None:
                raise KeyError(sid)
            self.sessions.move_to_end(sid)
            return s

    def delete(self, sid: str) -> bool:
        with self.lock:
            s = self.sessions.pop(sid, None)
        shutil.rmtree(config.SESSIONS_DIR / sid, ignore_errors=True)
        return s is not None

    def clear(self) -> int:
        with self.lock:
            n = len(self.sessions)
            self.sessions.clear()
        shutil.rmtree(config.SESSIONS_DIR, ignore_errors=True)
        config.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        return n


STORE = Store()


# ----------------------------------------------------------------------------- depth
def run_depth(s: Session, force: bool = False) -> dict:
    with s.lock:
        if s.inverse is not None and not force:
            return s.depth_info
        slot = registry.DEPTH
        try:
            model = slot.ensure()
        except Exception as e:  # noqa: BLE001
            raise PipelineError(f"depth model unavailable ({slot.state})") from e
        with slot.lock:
            t = time.perf_counter()
            res = model.estimate(s.rgb)
            wall = (time.perf_counter() - t) * 1000
        inv = res.inverse_depth.astype(np.float32)
        if inv.shape != s.rgb.shape[:2]:
            inv = cv2.resize(inv, (s.rgb.shape[1], s.rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        if not np.isfinite(inv).all():
            raise PipelineError("depth model returned invalid values")
        s.inverse = inv
        s.param_versions.clear()          # new depth: earlier builds are no longer reproducible
        s.native_depth = res.native
        s.upsampled = {}
        s.depth_info = {"model": slot.entry["id"], "model_name": slot.entry["name"], "runtime": slot.entry["runtime"],
                        "precision": slot.entry["precision"], "model_input": list(res.model_input),
                        "content_box": list(res.content_box), "inference_ms": round(res.inference_ms, 1),
                        "total_ms": round(wall, 1), "working_size": [s.rgb.shape[1], s.rgb.shape[0]],
                        "output": "relative inverse depth (affine-invariant, no metric scale)"}
        build_scene(s, s.params)
        return s.depth_info


# ----------------------------------------------------------------------------- scene
def build_scene(s: Session, params: SceneParams) -> dict:
    params.validate()
    with s.lock:
        if s.inverse is None:
            raise PipelineError("estimate depth first")
        t = time.perf_counter()
        s.params = params
        inv = working_inverse(s, params.depth_upsampling)
        up_ms = (time.perf_counter() - t) * 1000
        m = DepthMapping(params.depth_range, params.lo_percentile, params.hi_percentile, params.edge_snap)
        s.norm = normalise_inverse(inv, m.lo_percentile, m.hi_percentile)
        s.z = scene_depth(inv, m)
        h, w = s.z.shape
        fov, fov_src = s.fov_info()
        s.intr = Intrinsics.from_diagonal_fov(w, h, fov)
        s.mesh = build_mesh(s.z, s.intr, params.mesh_density, params.edge_threshold, params.edge_metric)
        # key on what shapes the geometry: an explicit FOV equal to the automatic one is the same build
        pkey = json.dumps({**asdict(params), "source_fov_deg": s.fov_info()[0]}, sort_keys=True)
        if pkey not in s.param_versions:
            s.version_counter += 1
            s.param_versions[pkey] = s.version_counter
        s.scene_version = s.param_versions[pkey]
        s.views.clear()
        ms = (time.perf_counter() - t) * 1000
        ident = identity_check(s)
        s.scene_info = {"version": s.scene_version, "params": asdict(params), "mesh": s.mesh.stats,
                        "build_ms": round(ms, 1), "depth_upsampling_ms": round(up_ms, 1),
                        "subject_z": subject_depth(s.z),
                        "parallax_thresholds": {"conservative_max": parallax_mod.CONSERVATIVE_MAX, "experimental_min": parallax_mod.EXPERIMENTAL_MIN}, "intrinsics": {"fx": s.intr.fx, "fy": s.intr.fy, "cx": s.intr.cx,
                        "cy": s.intr.cy, "width": w, "height": h, "diagonal_fov_deg": fov, "fov_source": fov_src,
                        "horizontal_fov_deg": round(s.intr.horizontal_fov_deg(), 2)},
                        "z_range": [float(s.z.min()), float(s.z.max())], "histogram": depth_vis.histogram(s.norm),
                        "identity_check": ident, "units": "relative (Z = 1 is the nearest surface)"}
        return s.scene_info


def working_inverse(s: Session, method: str) -> np.ndarray:
    """Model output at working resolution, enlarged with the chosen method (cached per method)."""
    if s.native_depth is None or s.native_depth.shape == s.inverse.shape:
        return s.inverse
    if method not in s.upsampled:
        s.upsampled = {method: depth_refine.upsample(s.native_depth, s.rgb, method)}  # keep one: bounded memory
    return s.upsampled[method]


def subject_depth(z: np.ndarray) -> float:
    """Default orbit pivot: median depth of the central 40 % of the frame (where subjects usually are)."""
    h, w = z.shape
    c = z[int(h * 0.3):int(h * 0.7) + 1, int(w * 0.3):int(w * 0.7) + 1]
    return round(float(np.median(c)), 4)


def preview_size(s: Session, long_side: int = PREVIEW_LONG_SIDE) -> tuple[int, int]:
    h, w = s.rgb.shape[:2]
    k = min(1.0, long_side / max(w, h))
    return max(1, round(w * k)), max(1, round(h * k))


def identity_check(s: Session) -> dict:
    """Render the unmoved camera and compare with the photo: proves the geometry reproduces the input."""
    w, h = preview_size(s)
    tex = cv2.resize(s.rgb, (w, h), interpolation=cv2.INTER_AREA)
    t = time.perf_counter()
    r = render_view(s.mesh, s.rgb, s.intr, CameraState(), w, h, s.params.stretch_max, s.params.supersample, s.params.stretch_metric)
    ms = (time.perf_counter() - t) * 1000
    return {**metrics.compare(r.rgb, tex), "valid_fraction": round(float(r.valid.mean()), 6), "size": [w, h],
            "render_ms": round(ms, 1)}


# ----------------------------------------------------------------------------- views
def view_id(s: Session, cam: CameraState, size: tuple[int, int], expand_px: int) -> str:
    key = f"{s.id}|{s.scene_version}|{cam.key()}|{size}|{expand_px}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def render(s: Session, cam: CameraState, long_side: int = PREVIEW_LONG_SIDE, expand_px: int = 2, quick: bool = True) -> View:
    with s.lock:
        if s.mesh is None:
            raise PipelineError("estimate depth first")
        size = preview_size(s, long_side)
        vid = view_id(s, cam, size, expand_px)
        if vid in s.views:
            v = s.views[vid]
            s.views.move_to_end(vid)
            if quick and v.quick is None:
                _quick(v)
            return v
        mesh, rgb, intr, prm = s.mesh, s.rgb, s.intr, s.params
    r, mres, render_ms, mask_ms = view_core(mesh, rgb, intr, cam, size, prm, expand_px)
    stats = {**mres.stats, "render_ms": round(render_ms, 1), "mask_ms": round(mask_ms, 1), "size": list(size),
             "camera": asdict(cam), "identity": cam.is_identity(), "mask_expand_px": expand_px,
             "horizontal_fov_deg": round(r.intrinsics.horizontal_fov_deg(), 2)}
    if cam.is_identity():
        tex = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if size != (rgb.shape[1], rgb.shape[0]) else rgb
        stats["identity_metrics"] = metrics.compare(r.rgb, tex)
    stats["parallax"] = parallax_mod.measure(mesh, intr, cam, *size)
    v = View(vid, cam, size, r.rgb, r.valid, mres.mask, mres.categories, stats, r.depth, r.disoccluded, r.intrinsics.fx,
             mres.context_exclude, r.stretch)
    if quick:
        _quick(v)
    with s.lock:
        s.views[vid] = v
        while len(s.views) > 8:
            s.views.popitem(last=False)
    return v


def view_core(mesh: Mesh, rgb: np.ndarray, intr: Intrinsics, cam: CameraState, size: tuple[int, int], prm: SceneParams,
              expand_px: int = 2, render_intr: Intrinsics | None = None):
    """Render + missing-region mask with the scene's quality settings (shared by the app and
    scripts/run_ablation.py). render_intr: target intrinsics source if it differs from the photo's
    (e.g. a stereo rig whose second camera has another principal point)."""
    t = time.perf_counter()
    r = render_view(mesh, rgb, render_intr or intr, cam, *size, prm.stretch_max, prm.supersample, prm.stretch_metric)
    render_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    mres = maskgen.build(r.valid, r.disoccluded, expand_px, depth=r.depth, stretch=r.stretch,
                         artifact_stretch=prm.artifact_stretch, bg_only=prm.bg_only_seam,
                         context_px=round(prm.context_px * max(size) / PREVIEW_LONG_SIDE))
    mask_ms = (time.perf_counter() - t) * 1000
    return r, mres, render_ms, mask_ms


def _quick(v: View) -> None:
    q = compositing.quick_repair(v.raw, v.mask)
    v.quick = q.rgb
    v.stats["quick_repair"] = {"ms": round(q.ms, 1), "work_size": list(q.work_size), "method": q.method}


def get_view(s: Session, vid: str) -> View:
    with s.lock:
        v = s.views.get(vid)
    if v is None:
        raise KeyError(vid)
    return v


# ----------------------------------------------------------------------------- AI reconstruction
def inpaint(s: Session, vid: str) -> dict:
    v = get_view(s, vid)
    if v.ai is not None:
        return {**v.ai_stats, "cached": True}
    if not v.mask.any():
        v.ai = v.raw.copy()
        v.ai_stats = {"skipped": "mask is empty: no inference needed", "crops": [], "inference_ms": 0.0, "total_ms": 0.0}
        return {**v.ai_stats, "cached": False}
    slot = registry.INPAINT
    try:
        model = slot.ensure()
    except Exception as e:  # noqa: BLE001
        raise PipelineError(f"inpainting model unavailable ({slot.state})") from e
    s.latest_inpaint = vid
    t0 = time.perf_counter()
    with slot.lock:
        if s.latest_inpaint != vid:  # a newer viewpoint was requested while we queued
            raise StaleRequest("superseded by a newer viewpoint")
        out, crops, inf_ms = run_crops(model, v.raw, v.mask, v.context_exclude, s.params.chain_crops)
    v.ai = compositing.composite(v.raw, out, v.mask)
    total = (time.perf_counter() - t0) * 1000
    v.ai_stats = {"model": slot.entry["id"], "model_name": slot.entry["name"], "crops": crops,
                  "inference_ms": round(inf_ms, 1), "total_ms": round(total, 1),
                  "effective_scale_min": min(c["scale"] for c in crops) if crops else 1.0,
                  "preserved_valid_pixels": bool(np.array_equal(v.ai[~v.mask], v.raw[~v.mask]))}
    return {**v.ai_stats, "cached": False}


def run_crops(model, rgb: np.ndarray, mask: np.ndarray, hide: np.ndarray | None = None, chain_crops: bool = True) -> tuple[np.ndarray, list[dict], float]:
    """Inpaint every planned crop; returns a full-size fill image (only masked pixels matter).

    `hide` (optional): pixels the model must not see as context (nearby foreground, see masks.py).
    They are masked for the MODEL only; the fill is written to `mask` pixels only, so hidden
    pixels keep their original values."""
    out = rgb.copy()
    size = model.size[0] if model.fixed else 512
    infos, inf_total = [], 0.0
    model_mask = mask | hide if hide is not None else mask
    done = np.zeros_like(mask)  # pixels an earlier crop already filled: context for later crops (v1 refilled them -> seams)
    for c in compositing.plan_crops(model_mask, size):
        sl = (slice(c.y0, c.y1), slice(c.x0, c.x1))
        if chain_crops:
            cm = (mask[sl] & ~done[sl]) | (hide[sl] if hide is not None else False)
            write = mask[sl] & ~done[sl]
        else:
            cm, write = model_mask[sl], mask[sl]
        crop = out[sl]
        if not cm.any():
            continue
        ch, cw = cm.shape
        side = max(ch, cw)
        # pad non-square crops (image borders) to a square by reflection; padding is never masked
        pad = ((0, side - ch), (0, side - cw))
        sq = np.pad(crop, pad + ((0, 0),), mode="reflect") if (side - ch or side - cw) else crop
        sqm = np.pad(cm, pad, mode="constant") if (side - ch or side - cw) else cm
        if model.fixed:
            small = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)
            sm = cv2.resize(sqm.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
            sm = cv2.dilate(sm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) if side > size else sm
            res = model.inpaint(small, sm)
            filled = cv2.resize(res.rgb, (side, side), interpolation=cv2.INTER_CUBIC if side > size else cv2.INTER_AREA)
        else:
            res = model.inpaint(sq, sqm)
            filled = res.rgb
        inf_total += res.inference_ms
        filled = filled[:ch, :cw]
        region = out[c.y0:c.y1, c.x0:c.x1]
        region[write] = filled[write]
        done[sl] |= write
        infos.append({"box": [c.x0, c.y0, c.x1 - c.x0, c.y1 - c.y0], "model_input": list(res.model_input),
                      "scale": round(min(1.0, size / side), 4), "inference_ms": round(res.inference_ms, 1)})
    return out, infos, inf_total


# ----------------------------------------------------------------------------- images
def depth_image(s: Session, kind: str) -> np.ndarray:
    if s.norm is None:
        raise PipelineError("estimate depth first")
    return depth_vis.gray(s.norm) if kind == "gray" else depth_vis.colour(s.norm)


def outline(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw the boundary of synthesised regions in Signal Mustard with an ink core (honesty overlay)."""
    out = rgb.copy()
    m = mask.astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    out[cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = (0xFF, 0xB8, 0x2E)
    out[edge] = (0x17, 0x17, 0x17)
    return out


def view_image(v: View, kind: str) -> np.ndarray:
    if kind.endswith("_outline"):
        return outline(view_image(v, kind[: -len("_outline")]), v.mask)
    if kind == "raw":
        return v.raw
    if kind == "quick":
        if v.quick is None:
            _quick(v)
        return v.quick
    if kind == "ai":
        if v.ai is None:
            raise PipelineError("AI reconstruction has not been run for this view")
        return v.ai
    if kind == "geometry":
        return depth_vis.geometry_shading(v.depth, v.valid, v.disoccluded, v.fx)
    if kind == "valid":
        return np.repeat((v.valid * 255).astype(np.uint8)[..., None], 3, 2)
    if kind == "mask":
        return np.repeat((v.mask * 255).astype(np.uint8)[..., None], 3, 2)
    if kind == "categories":
        return depth_vis.mask_overlay(v.raw, v.categories)
    raise PipelineError(f"unknown image kind {kind}")


def png(rgb: np.ndarray) -> bytes:
    return encode(rgb, "PNG")
