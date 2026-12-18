"""V4 STUDIO endpoints: single photo -> 3D Gaussians (Apple SHARP). Local only.

Nothing here imports torch; heavy work runs in the .venv-v4 worker (backend/v4/jobs.py)."""
from __future__ import annotations

import io
import json
import re
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel

from .. import config
from ..processing.image_io import ImageError, decode
from ..v4 import jobs as J
from ..v4 import photo_check as PC

router = APIRouter(prefix="/api/v4")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
SERVED = {"scene.ply": "application/octet-stream", "input.png": "image/png"}


def _err(e: J.V4Error):
    raise HTTPException(e.status, str(e))


@router.get("/status")
def status():
    return J.manager().status()


@router.get("/scenes")
def scenes():
    return {"scenes": J.list_scenes()}


def _save_photo(d: Path, idx: int, filename: str, data: bytes) -> dict:
    img = decode(data)                                    # validates format, pixel bounds; sRGB + orientation
    stem = _SAFE.sub("_", Path(filename or f"photo{idx}").stem)[:40] or f"photo{idx}"
    name = f"{idx:02d}_{stem}.jpg"
    orig = d / "inputs" / "originals"
    orig.mkdir(parents=True, exist_ok=True)
    (orig / f"{idx:02d}_{stem}{Path(filename or '').suffix.lower()[:6] or '.bin'}").write_bytes(data)
    exif_bytes = None
    try:
        ex = Image.open(io.BytesIO(data)).getexif()
        if ex:
            ex[0x0112] = 1                                 # pixels are already upright
            exif_bytes = ex.tobytes()
    except Exception:  # noqa: BLE001
        exif_bytes = None
    kw = {"quality": 95}
    if exif_bytes:
        kw["exif"] = exif_bytes
    Image.fromarray(img.rgb).save(d / "inputs" / name, **kw)
    return {"name": name, "original_name": filename, "format": img.format, "size": list(img.original_size),
            "focal_35mm": img.focal_35mm, "focal_mm": img.focal_mm, "camera": img.camera, "notes": img.notes}


@router.post("/scenes")
async def create_scene(files: list[UploadFile] = File(...), mode: str = Form("single"), title: str | None = Form(None)):
    if mode != "single":
        raise HTTPException(400, "mode must be 'single'")
    if not files:
        raise HTTPException(400, "no photo")
    if len(files) != 1:
        raise HTTPException(400, "V4 takes exactly one photo")
    sid, d = J.new_scene("single", title)
    photos, rejected = [], []
    for i, f in enumerate(files):
        data = await f.read(config.MAX_UPLOAD_BYTES + 1)
        try:
            if len(data) > config.MAX_UPLOAD_BYTES:
                raise ImageError(f"larger than {config.MAX_UPLOAD_BYTES // 2 ** 20} MB")
            photos.append(_save_photo(d, i, f.filename or "", data))
        except ImageError as e:
            rejected.append({"file": f.filename, "reason": str(e)})
    if not photos:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "no readable photos: " + "; ".join(f"{r['file']}: {r['reason']}" for r in rejected))
    report = PC.photo_report(d / "inputs" / photos[0]["name"])
    meta = J.read_meta(sid)
    meta.update({"photos": photos, "rejected": rejected, "reference": photos[0]["name"], "capture_report": report})
    J.write_meta(sid, meta)
    return meta


@router.get("/scenes/{sid}")
def get_scene(sid: str):
    try:
        m = J.read_meta(sid)
        m["id"] = sid
        m["has_scene"] = (J.scene_dir(sid) / "scene.ply").exists()
        return m
    except J.V4Error as e:
        _err(e)


@router.delete("/scenes/{sid}")
def delete_scene(sid: str):
    try:
        J.delete_scene(sid)
    except J.V4Error as e:
        _err(e)
    return {"deleted": sid}


@router.post("/scenes/{sid}/build")
def build(sid: str):
    try:
        meta = J.read_meta(sid)
        d = J.scene_dir(sid)
        payload = {"image": str(d / "inputs" / meta["reference"]), "out_dir": str(d)}
        job = J.manager().submit(sid, "sharp", payload)
        meta["status"] = "building"
        J.write_meta(sid, meta)
        return job.public()
    except J.V4Error as e:
        _err(e)


@router.get("/jobs/{jid}")
def job(jid: str):
    j = J.manager().jobs.get(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j.public()


@router.post("/jobs/{jid}/cancel")
def cancel(jid: str):
    try:
        return J.manager().cancel(jid).public()
    except J.V4Error as e:
        _err(e)


class RenderRequest(BaseModel):
    viewmat: list[list[float]]
    K: list[list[float]]
    size: list[int]


@router.post("/scenes/{sid}/render")
def render(sid: str, body: RenderRequest):
    """Full-resolution export of the current camera with the reference renderer (same maths as SHARP's)."""
    try:
        d = J.scene_dir(sid)
        if not (d / "scene.ply").exists():
            raise J.V4Error("scene has not been built", 409)
        w, h = body.size
        if not (64 <= w <= 4096 and 64 <= h <= 4096) or len(body.viewmat) != 4 or len(body.K) != 3:
            raise J.V4Error("bad camera")
        out = config.RUNTIME_DIR / "v4" / "renders" / f"{sid}-{uuid.uuid4().hex[:8]}.png"
        job = J.manager().submit(sid, "render", {"ply": str(d / "scene.ply"), "viewmat": body.viewmat, "K": body.K,
                                                 "size": [w, h], "out": str(out)})
        return job.public()
    except J.V4Error as e:
        _err(e)


@router.get("/renders/{jid}.png")
def render_png(jid: str):
    j = J.manager().jobs.get(jid)
    if not j or j.kind != "render" or j.state != "done":
        raise HTTPException(404, "render not ready")
    return FileResponse(j.result["out"], media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/scenes/{sid}/file/{name}")
def scene_file(sid: str, name: str):
    try:
        d = J.scene_dir(sid)
    except J.V4Error as e:
        _err(e)
    if name not in SERVED or not (d / name).exists():
        raise HTTPException(404, "not found")
    return FileResponse(d / name, media_type=SERVED[name], headers={"Cache-Control": "no-store"})


@router.get("/scenes/{sid}/photo/{name}")
def photo(sid: str, name: str, size: int = 0):
    try:
        d = J.scene_dir(sid)
    except J.V4Error as e:
        _err(e)
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", name):
        raise HTTPException(404, "not found")
    p = d / "inputs" / name
    if not p.exists():
        raise HTTPException(404, "not found")
    if size and 32 <= size <= 1024:
        im = Image.open(p)
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85)
        return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
