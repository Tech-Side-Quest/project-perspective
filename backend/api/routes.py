"""HTTP API. Local only (127.0.0.1). Every error returned to the browser is sanitised."""
from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
import time
from dataclasses import asdict
from typing import Literal

import numpy as np
import psutil
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .. import config
from ..geometry.camera import CameraState
from ..processing.image_io import ImageError, decode, encode
from ..services import exporter, registry
from ..services import pipeline as P

router = APIRouter(prefix="/api")
STARTED = time.time()


class Camera(BaseModel):
    """Bounded on purpose: a single photo supports modest viewpoint changes only."""
    tx: float = Field(0, ge=-1.5, le=1.5)
    ty: float = Field(0, ge=-1.5, le=1.5)
    tz: float = Field(0, ge=-1.5, le=0.9)
    yaw: float = Field(0, ge=-45, le=45)
    pitch: float = Field(0, ge=-45, le=45)
    roll: float = Field(0, ge=-45, le=45)
    orbit_az: float = Field(0, ge=-35, le=35)
    orbit_el: float = Field(0, ge=-25, le=25)
    pivot_z: float = Field(2.0, ge=1.0, le=12.0)
    zoom: float = Field(1.0, ge=0.5, le=3.0)

    def state(self) -> CameraState:
        return CameraState(**self.model_dump())


class RenderReq(BaseModel):
    camera: Camera = Camera()
    long_side: int = Field(P.PREVIEW_LONG_SIDE, ge=256, le=config.WORKING_LONG_SIDE)
    expand_px: int = Field(2, ge=0, le=12)


class SceneReq(BaseModel):
    engine: Literal["v2", "v1"] = "v2"   # v1 = the original EP.004 implementation, kept for comparison
    depth_range: float = Field(4.0, ge=1.5, le=12)
    edge_threshold: float = Field(0.08, ge=0.01, le=0.5)
    edge_snap: bool | None = None       # None = the engine's default
    context_px: int | None = Field(None, ge=0, le=64)  # LaMa context exclusion; None = the engine's default (0)
    mesh_density: int = Field(640, ge=128, le=1024)
    lo_percentile: float = Field(2.0, ge=0, le=20)
    hi_percentile: float = Field(98.0, ge=80, le=100)
    source_fov_deg: float | None = Field(None, ge=20, le=120)


class ExportReq(BaseModel):
    view_id: str | None = None
    kind: str
    format: str = "png"
    quality: int = Field(92, ge=50, le=100)


def _session(sid: str) -> P.Session:
    try:
        return P.STORE.get(sid)
    except KeyError:
        raise HTTPException(404, "session not found (it may have been cleared)")


def _view(s: P.Session, vid: str) -> P.View:
    try:
        return P.get_view(s, vid)
    except KeyError:
        raise HTTPException(404, "view expired; render it again")


def _png(rgb: np.ndarray, fmt: str = "png") -> Response:
    if fmt == "jpg":
        return Response(encode(rgb, "JPEG", 90), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    return Response(encode(rgb, "PNG"), media_type="image/png", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------- status
_power_cache: dict = {"t": 0}


def _power() -> dict:
    if time.time() - _power_cache["t"] < 30:
        return _power_cache["v"]
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=3).stdout
        lpm = "lowpowermode         1" in subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=3).stdout
        v = {"power": "AC" if "AC Power" in batt else ("battery" if "Battery Power" in batt else "unknown"), "low_power_mode": lpm}
    except Exception:  # noqa: BLE001
        v = {"power": "unknown", "low_power_mode": None}
    _power_cache.update(t=time.time(), v=v)
    return v


@router.get("/health")
def health():
    return {"ok": True, "status": registry.status(), "models": [registry.DEPTH.info(), registry.INPAINT.info()],
            "uptime_s": round(time.time() - STARTED, 1), "bind": f"{config.HOST}:{config.PORT}",
            "network": "local only — no telemetry, no cloud inference"}


_CHIP: dict = {}


def _chip() -> str:
    if "v" not in _CHIP:
        try:
            _CHIP["v"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3).stdout.strip() or platform.processor()
        except Exception:  # noqa: BLE001
            _CHIP["v"] = platform.processor() or "unknown"
    return _CHIP["v"]


@router.get("/system")
def system():
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {"process_rss_mb": round(proc.memory_info().rss / 2**20, 1), "system_memory_gb": round(vm.total / 2**30, 1),
            "available_memory_mb": round(vm.available / 2**20), "sessions": len(P.STORE.sessions),
            "load_average": [round(x, 2) for x in os.getloadavg()], "python": platform.python_version(), "chip": _chip(), **_power()}


@router.get("/models")
def models():
    m = config.manifest()
    keep = ("id", "role", "selected", "name", "variant", "precision", "runtime", "repo", "revision", "license", "license_url", "upstream_license", "upstream", "attribution")
    return {"models": [{**{k: e.get(k) for k in keep}, "bytes": config.model_bytes(e)} for e in m["models"]],
            "loaded": [registry.DEPTH.info(), registry.INPAINT.info()]}


@router.get("/gallery")
def gallery():
    p = config.GALLERY_DIR / "gallery.json"
    return json.loads(p.read_text()) if p.exists() else {"items": []}


# ----------------------------------------------------------------------------- sessions
def _new_session(data: bytes, name: str) -> dict:
    try:
        img = decode(data)
    except ImageError as e:
        raise HTTPException(415, str(e))
    meta = {"format": img.format, "original_size": list(img.original_size), "exif_orientation": img.exif_orientation,
            "had_icc_profile": img.had_icc_profile, "converted_to_srgb": img.converted_to_srgb,
            "focal_35mm": img.focal_35mm, "camera": img.camera, "notes": img.notes}
    s = P.STORE.add(img, data, name)
    fov, src = s.fov_info()
    return {"session": s.id, "name": name, "working_size": [s.rgb.shape[1], s.rgb.shape[0]], "metadata": meta,
            "diagonal_fov_deg": fov, "fov_source": src}


@router.post("/sessions")
async def upload(file: UploadFile = File(...)):
    data = await file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file is larger than {config.MAX_UPLOAD_BYTES // 2**20} MB")
    if not data:
        raise HTTPException(400, "empty file")
    return _new_session(data, os.path.basename(file.filename or "upload"))


@router.post("/sessions/gallery/{item_id}")
def from_gallery(item_id: str):
    items = gallery()["items"]
    item = next((i for i in items if i["id"] == item_id), None)
    if item is None:
        raise HTTPException(404, "unknown gallery item")
    path = (config.GALLERY_DIR / item["file"]).resolve()
    if config.GALLERY_DIR.resolve() not in path.parents:
        raise HTTPException(400, "invalid gallery path")
    return _new_session(path.read_bytes(), item["file"])


@router.delete("/sessions/{sid}")
def delete_session(sid: str):
    return {"deleted": P.STORE.delete(sid)}


@router.delete("/sessions")
def clear_sessions():
    return {"cleared": P.STORE.clear()}


@router.get("/sessions/{sid}/original.jpg")
def original(sid: str):
    return _png(_session(sid).rgb, "jpg")


@router.get("/sessions/{sid}/texture.jpg")
def texture(sid: str):
    return _png(_session(sid).rgb, "jpg")


@router.post("/sessions/{sid}/depth")
def depth(sid: str, force: bool = False):
    s = _session(sid)
    info = P.run_depth(s, force)
    return {"depth": info, "scene": s.scene_info}


@router.get("/sessions/{sid}/depth/{kind}.png")
def depth_png(sid: str, kind: str):
    if kind not in ("gray", "colour"):
        raise HTTPException(404, "unknown depth view")
    return _png(P.depth_image(_session(sid), kind))


@router.post("/sessions/{sid}/scene")
def scene(sid: str, req: SceneReq):
    s = _session(sid)
    fields = {k: v for k, v in req.model_dump().items() if k != "engine" and v is not None}
    return {"scene": P.build_scene(s, P.SceneParams.profile(req.engine, **fields))}


@router.get("/sessions/{sid}/mesh.bin")
def mesh_bin(sid: str):
    """[u32 nv, nt, nr, version] + f32 xyz*nv + f32 uv*nv + u32 tri*3*nt + u32 rejected*3*nr"""
    s = _session(sid)
    m = s.mesh
    if m is None:
        raise HTTPException(409, "estimate depth first")
    head = struct.pack("<4I", len(m.vertices), len(m.triangles), len(m.rejected), s.scene_version)
    body = b"".join(a.astype(dt).tobytes() for a, dt in ((m.vertices, "<f4"), (m.uvs, "<f4"), (m.triangles, "<u4"), (m.rejected, "<u4")))
    return Response(head + body, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@router.post("/sessions/{sid}/render")
def render(sid: str, req: RenderReq):
    s = _session(sid)
    v = P.render(s, req.camera.state(), req.long_side, req.expand_px)
    return {"view_id": v.id, "camera_key": v.camera.key(), "stats": v.stats, "ai": v.ai_stats}


@router.get("/sessions/{sid}/views/{vid}/{kind}.png")
def view_png(sid: str, vid: str, kind: str):
    s = _session(sid)
    return _png(P.view_image(_view(s, vid), kind))


@router.post("/sessions/{sid}/views/{vid}/inpaint")
def inpaint(sid: str, vid: str):
    s = _session(sid)
    _view(s, vid)
    return {"view_id": vid, "ai": P.inpaint(s, vid)}


@router.post("/sessions/{sid}/export")
def export(sid: str, req: ExportReq):
    s = _session(sid)
    v = _view(s, req.view_id) if req.view_id else None
    data, name, mime = exporter.export(s, v, req.kind, req.format, req.quality)
    return Response(data, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


def install_error_handlers(app) -> None:
    @app.exception_handler(P.StaleRequest)
    async def _stale(_: Request, e: P.StaleRequest):
        return JSONResponse({"error": str(e), "stale": True}, status_code=409)

    @app.exception_handler(P.PipelineError)
    async def _pipe(_: Request, e: P.PipelineError):
        return JSONResponse({"error": str(e)}, status_code=400)

    @app.exception_handler(ImageError)
    async def _img(_: Request, e: ImageError):
        return JSONResponse({"error": str(e)}, status_code=415)

    @app.exception_handler(Exception)
    async def _any(_: Request, e: Exception):
        import logging

        logging.getLogger("perspective").exception("unhandled error")
        return JSONResponse({"error": "internal error (see runtime/server.log)"}, status_code=500)
