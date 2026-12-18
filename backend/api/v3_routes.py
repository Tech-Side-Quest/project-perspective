"""V3 MAX QUALITY + version comparison endpoints. Local only, like the rest of the API.

Nothing here loads torch: generation runs in the isolated worker process (backend/v3/jobs.py)."""
from __future__ import annotations

import hashlib
import io
from collections import OrderedDict
from dataclasses import asdict
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from ..geometry import reliability as REL
from ..processing import compositing
from ..processing.image_io import encode
from ..services import pipeline as P, registry
from ..v3 import compare as CMP
from ..v3 import jobs as J
from ..v3 import masks as M
from ..v3 import presets as PR
from .routes import Camera, _session, _view

router = APIRouter(prefix="/api")
_MASKS: "OrderedDict[tuple, M.V3Mask]" = OrderedDict()
_EDITS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()      # (sid, vid, edit sha) -> H x W uint8 edit map
_FILLS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()      # (sid, vid, scene, mask sha) -> LaMa fill for that mask
_REL: "OrderedDict[tuple, dict]" = OrderedDict()              # (sid, vid, scene) -> reliability layers
MAX_EDIT_BYTES = 4 * 1024 * 1024


def _lru(d: OrderedDict, key, value, cap: int):
    d[key] = value
    d.move_to_end(key)
    while len(d) > cap:
        d.popitem(last=False)
    return value


class MaskReq(BaseModel):
    mode: Literal["strict", "adaptive", "maximum"] = "adaptive"
    outpaint: Literal["preserve", "crop"] = "preserve"
    edit: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")


class JobReq(BaseModel):
    preset: Literal["quick", "high", "maximum"] = "high"
    mode: Literal["strict", "adaptive", "maximum"] | None = None   # None = the preset's mask mode
    outpaint: Literal["preserve", "crop"] = "preserve"
    prompt: str | None = Field(None, max_length=400)
    negative_prompt: str | None = Field(None, max_length=400)
    seed: int | None = Field(None, ge=0, le=2 ** 31 - 1)
    candidates: int | None = Field(None, ge=1, le=4)
    steps: int | None = Field(None, ge=8, le=50)
    strength: float | None = Field(None, ge=0.2, le=1.0)
    guidance: float | None = Field(None, ge=1.0, le=15.0)
    edit: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")       # stored mask edit (PUT .../v3/edits)
    roi: list[int] | None = Field(None, min_length=4, max_length=4)   # [x, y, w, h] in target-image pixels
    roi_pad: float | None = Field(None, ge=0.0, le=1.0)
    roi_only: bool | None = None
    force: bool = False                                               # run again even if an identical job exists


class CompareReq(BaseModel):
    camera: Camera = Camera()
    long_side: int = Field(P.PREVIEW_LONG_SIDE, ge=256, le=2048)


def _png(rgb: np.ndarray) -> Response:
    return Response(encode(rgb, "PNG"), media_type="image/png", headers={"Cache-Control": "no-store"})


def _err(e: J.V3Error):
    raise HTTPException(e.status, str(e))


def v3_mask(s: P.Session, v: P.View, mode: str, outpaint: str) -> M.V3Mask:
    key = (s.id, v.id, s.scene_version, mode, outpaint)
    if key not in _MASKS:
        _MASKS[key] = M.build(v.valid, v.categories, v.depth, v.stretch, mode, outpaint)
        while len(_MASKS) > 16:
            _MASKS.popitem(last=False)
    return _MASKS[key]


def _edit(sid: str, vid: str, edit: str | None) -> np.ndarray | None:
    if not edit:
        return None
    e = _EDITS.get((sid, vid, edit))
    if e is None:
        raise HTTPException(404, "unknown mask edit for this view (edits are kept for recent views only): save it again")
    return e


def final_mask(s: P.Session, v: P.View, mode: str, outpaint: str, edit: str | None) -> M.V3Mask:
    m = v3_mask(s, v, mode, outpaint)
    e = _edit(s.id, v.id, edit)
    if e is None:
        return m
    try:
        return M.apply_edits(m, e, v.valid, edit)
    except ValueError as err:
        raise HTTPException(400, str(err))


def mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask).tobytes() + str(mask.shape).encode()).hexdigest()[:16]


def lama_fill(s: P.Session, v: P.View, mask: np.ndarray) -> np.ndarray:
    """LaMa fill of exactly this mask (cached): the prefill for an edited mask. Equal to the render outside it."""
    key = (s.id, v.id, s.scene_version, mask_sha(mask))
    if key in _FILLS:
        return _FILLS[key]
    model = registry.INPAINT.ensure()
    with registry.INPAINT.lock:
        out, _, _ = P.run_crops(model, v.raw, mask, v.context_exclude, s.params.chain_crops)
    return _lru(_FILLS, key, compositing.composite(v.raw, out, mask), 6)


@router.put("/sessions/{sid}/views/{vid}/v3/edits")
async def put_edits(sid: str, vid: str, request: Request):
    """Body: a PNG, single channel, the view's exact size, values 0 none / 1 repair / 2 protect."""
    s = _session(sid)
    v = _view(s, vid)
    body = await request.body()
    if len(body) > MAX_EDIT_BYTES:
        raise HTTPException(413, "edit map too large")
    try:
        e = np.asarray(Image.open(io.BytesIO(body)).convert("L"))
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "edit map must be a PNG")
    w, h = v.size
    if e.shape != (h, w):
        raise HTTPException(400, f"edit map is {e.shape[1]}x{e.shape[0]}; this view is {w}x{h} (target-image pixels)")
    if e.max(initial=0) > M.EDIT_PROTECT:
        raise HTTPException(400, "edit map values must be 0 (none), 1 (repair) or 2 (protect)")
    e = np.ascontiguousarray(e, dtype=np.uint8)
    sha = hashlib.sha256(e.tobytes() + str(e.shape).encode()).hexdigest()[:16]
    _lru(_EDITS, (sid, vid, sha), e, 32)
    return {"edit": sha, "view_id": vid, "repair_pixels": int((e == M.EDIT_REPAIR).sum()),
            "protect_pixels": int((e == M.EDIT_PROTECT).sum())}


def reliability(s: P.Session, v: P.View) -> dict:
    key = (s.id, v.id, s.scene_version)
    if key not in _REL:
        w, h = v.size
        layers = REL.maps(s.mesh, s.intr, v.camera, w, h, v.valid, v.depth, v.stretch, s.z, s.params.edge_threshold)
        _lru(_REL, key, layers, 6)
    return _REL[key]


@router.get("/sessions/{sid}/views/{vid}/reliability")
def reliability_stats(sid: str, vid: str):
    s = _session(sid)
    v = _view(s, vid)
    L = reliability(s, v)
    n = v.valid.size
    return {"view_id": vid, "layers": {k: {"fraction": float(m.sum() / n), "pixels": int(m.sum()),
                                            "outside_strict_mask": int((m & ~v.mask).sum())} for k, m in L.items()},
            "evidence": "benchmarks/v31_reliability_heldout.json: no layer is repaired automatically"}


@router.get("/sessions/{sid}/views/{vid}/reliability/{layer}.png")
def reliability_png(sid: str, vid: str, layer: str):
    s = _session(sid)
    v = _view(s, vid)
    L = reliability(s, v)
    if layer == "view":
        return _png(REL.visualize(v.raw, L))
    if layer not in L:
        raise HTTPException(404, "unknown reliability layer")
    return _png(np.repeat((L[layer] * 255).astype(np.uint8)[..., None], 3, 2))


@router.get("/v3/status")
def v3_status():
    return J.manager().status()


@router.post("/sessions/{sid}/views/{vid}/v3/mask")
def mask_stats(sid: str, vid: str, req: MaskReq):
    s = _session(sid)
    v = _view(s, vid)
    m = final_mask(s, v, req.mode, req.outpaint, req.edit)
    return {"view_id": vid, "scene_version": s.scene_version, "mask_sha": mask_sha(m.mask), **m.stats}


@router.get("/sessions/{sid}/views/{vid}/v3/{mode}/{outpaint}/{kind}.png")
def mask_png(sid: str, vid: str, mode: str, outpaint: str, kind: str, edit: str | None = None):
    if mode not in M.MODES or outpaint not in M.OUTPAINT or kind not in ("regions", "mask", "auto"):
        raise HTTPException(404, "unknown mask view")
    s = _session(sid)
    v = _view(s, vid)
    if kind == "auto":   # the automatic categories, for the editor (0 kept, 1-5 unsupported, 6 adaptive, 7 protected, 8 cropped)
        return _png(np.repeat(v3_mask(s, v, mode, outpaint).categories[..., None], 3, 2))
    m = final_mask(s, v, mode, outpaint, edit)
    if kind == "mask":
        return _png(np.repeat((m.mask * 255).astype(np.uint8)[..., None], 3, 2))
    return _png(M.region_view(v.raw, m.categories))


@router.post("/sessions/{sid}/views/{vid}/v3/jobs")
def submit(sid: str, vid: str, req: JobReq):
    s = _session(sid)
    v = _view(s, vid)
    mode = req.mode or PR.PRESETS[req.preset]["mask_mode"]
    m = final_mask(s, v, mode, req.outpaint, req.edit)
    render, mask, cats = v.raw, m.mask, m.categories
    if not mask.any():
        raise HTTPException(400, "the final mask is empty: nothing to generate")
    prefill = None
    init = PR.PRESETS[req.preset]["settings"].get("init")
    if req.roi_only and init != "prefill":
        raise HTTPException(400, "LaMa + local SDXL (roi_only) needs a preset that starts from the LaMa fill")
    if init == "prefill":
        if req.edit:
            prefill = lama_fill(s, v, mask)   # LaMa over the EDITED mask: the start image matches what may change
        else:
            P.inpaint(s, vid)  # the V2 LaMa fill (cached per view): V3 starts from it and regenerates the masked pixels
            prefill = v.ai
    roi = list(req.roi) if req.roi else None
    if m.crop:
        x, y, w, h = m.crop
        render, mask, cats = render[y:y + h, x:x + w], mask[y:y + h, x:x + w], cats[y:y + h, x:x + w]
        prefill = prefill[y:y + h, x:x + w] if prefill is not None else None
        if roi:
            roi = [roi[0] - x, roi[1] - y, roi[2], roi[3]]   # target-image -> cropped-output coordinates
    overrides = {k: getattr(req, k) for k in ("prompt", "negative_prompt", "seed", "candidates", "steps", "strength",
                                              "guidance", "roi_pad", "roi_only")}
    overrides["roi"] = roi
    try:
        j = J.manager().submit(session_id=sid, view_id=vid, scene_version=s.scene_version, camera=asdict(v.camera),
                               render=np.ascontiguousarray(render), mask=np.ascontiguousarray(mask), mask_stats=m.stats,
                               crop=list(m.crop) if m.crop else None, mode=mode, outpaint=req.outpaint, preset=req.preset,
                               overrides=overrides, prefill=None if prefill is None else np.ascontiguousarray(prefill),
                               edit=req.edit, force=req.force)
    except J.V3Error as e:
        _err(e)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not (J.JOBS_DIR / j.id / "categories.png").exists():
        Image.fromarray(np.ascontiguousarray(cats)).save(J.JOBS_DIR / j.id / "categories.png")
    return _public(j)


def _public(j: J.Job) -> dict:
    d = j.public()
    try:
        s = P.STORE.get(j.session_id)
        d["stale"] = s.scene_version != j.scene_version
    except KeyError:
        d["stale"] = True
    d["stale_reason"] = "the scene was rebuilt or the session cleared after this job started" if d["stale"] else None
    return d


@router.get("/v3/jobs/{jid}")
def job(jid: str):
    try:
        return _public(J.manager().get(jid))
    except J.V3Error as e:
        _err(e)


@router.post("/v3/jobs/{jid}/cancel")
def cancel(jid: str):
    try:
        return _public(J.manager().cancel(jid))
    except J.V3Error as e:
        _err(e)


@router.get("/v3/jobs/{jid}/candidates/{idx}/{kind}.png")
def candidate_png(jid: str, idx: int, kind: str):
    try:
        p = J.manager().image_path(jid, idx)
    except J.V3Error as e:
        _err(e)
    if kind == "final":
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})
    img = np.asarray(Image.open(p).convert("RGB"))
    d = J.JOBS_DIR / jid
    if kind == "outline":
        mask = np.asarray(Image.open(d / "mask.png")) > 127
        return _png(P.outline(img, mask))
    if kind == "regions":
        return _png(M.region_view(img, np.asarray(Image.open(d / "categories.png"))))
    raise HTTPException(404, "unknown image kind")


@router.post("/v3/worker/stop")
def stop_worker():
    return {"stopped": J.manager().stop_worker("user")}


@router.post("/sessions/{sid}/compare")
def compare(sid: str, req: CompareReq):
    s = _session(sid)
    return CMP.compare(s, req.camera.state(), req.long_side)


@router.get("/compare/{cid}/{profile}/{kind}.png")
def compare_png(cid: str, profile: str, kind: str):
    try:
        return _png(CMP.image(cid, profile, kind))
    except KeyError:
        raise HTTPException(404, "comparison expired or unknown image")
