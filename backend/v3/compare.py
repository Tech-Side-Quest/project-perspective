"""V1 / V2 renders of ONE camera on ONE photo, for the version selector and the Comparison Lab.

Uses the session's cached depth (no new depth inference) and the user's scene settings (depth range,
FOV, percentiles, mesh density, edge threshold); only the quality profile differs (SceneParams.profile).
Never mutates the live session scene: meshes are built on the side and cached per (scene version, profile).
"""
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from dataclasses import asdict

import numpy as np

from ..geometry.camera import CameraState, Intrinsics
from ..geometry.depth_conversion import DepthMapping, scene_depth
from ..geometry.reconstruction import build_mesh
from ..processing import compositing
from ..services import pipeline as P
from ..services import registry

USER_FIELDS = ("depth_range", "edge_threshold", "mesh_density", "lo_percentile", "hi_percentile", "source_fov_deg")
RESULTS: "OrderedDict[str, dict]" = OrderedDict()
MAX_RESULTS = 6


def profile_params(s: P.Session, profile: str) -> P.SceneParams:
    return P.SceneParams.profile(profile, **{k: getattr(s.params, k) for k in USER_FIELDS})


def _mesh(s: P.Session, profile: str):
    cache = s.__dict__.setdefault("_profile_meshes", {})
    key = (s.scene_version, profile)
    if key not in cache:
        prm = profile_params(s, profile)
        inv = P.working_inverse(s, prm.depth_upsampling)
        z = scene_depth(inv, DepthMapping(prm.depth_range, prm.lo_percentile, prm.hi_percentile, prm.edge_snap))
        h, w = z.shape
        fov, _ = s.fov_info()
        intr = Intrinsics.from_diagonal_fov(w, h, fov)
        cache.clear()  # one profile mesh at a time beside the live one: bounded memory
        cache[key] = (build_mesh(z, intr, prm.mesh_density, prm.edge_threshold, prm.edge_metric), intr, prm)
    return cache[key]


def version_view(s: P.Session, cam: CameraState, profile: str, long_side: int = P.PREVIEW_LONG_SIDE) -> dict:
    """Render + mask + LaMa for `profile` at `cam`. Returns images and measured timings."""
    with s.lock:
        if s.inverse is None:
            raise P.PipelineError("estimate depth first")
        size = P.preview_size(s, long_side)
        t = time.perf_counter()
        mesh, intr, prm = _mesh(s, profile)
        mesh_ms = (time.perf_counter() - t) * 1000
        rgb = s.rgb
    r, mres, render_ms, mask_ms = P.view_core(mesh, rgb, intr, cam, size, prm, 2)
    t = time.perf_counter()
    if mres.mask.any():
        lama = registry.INPAINT.ensure()
        with registry.INPAINT.lock:
            fill, crops, inf_ms = P.run_crops(lama, r.rgb, mres.mask, mres.context_exclude, prm.chain_crops)
        final = compositing.composite(r.rgb, fill, mres.mask)
    else:
        final, crops, inf_ms = r.rgb.copy(), [], 0.0
    lama_ms = (time.perf_counter() - t) * 1000
    return {"profile": profile, "raw": r.rgb, "final": final, "mask": mres.mask, "categories": mres.categories,
            "stats": {"coverage": mres.stats["coverage"], "disoccluded_fraction": mres.stats["disoccluded_fraction"],
                      "out_of_frame_fraction": mres.stats["out_of_frame_fraction"],
                      "seam_fraction": mres.stats["seam_fraction"], "boundary_fraction": mres.stats["boundary_fraction"],
                      "mesh_ms": round(mesh_ms, 1), "render_ms": round(render_ms, 1), "mask_ms": round(mask_ms, 1),
                      "repair_ms": round(lama_ms, 1), "repair_inference_ms": round(inf_ms, 1), "repair_crops": len(crops),
                      "repair_model": registry.INPAINT.entry["id"] if mres.mask.any() else None,
                      "preserved": bool(np.array_equal(final[~mres.mask], r.rgb[~mres.mask])),
                      "params": asdict(prm)}}


def compare(s: P.Session, cam: CameraState, long_side: int = P.PREVIEW_LONG_SIDE) -> dict:
    cid = uuid.uuid4().hex[:12]
    out = {"id": cid, "session_id": s.id, "scene_version": s.scene_version, "camera": asdict(cam),
           "camera_note": "identical CameraState for every version (same pose, pivot, zoom); "
                          "only the reconstruction quality profile differs",
           "versions": {}}
    imgs = {}
    for prof in ("v1", "v2"):
        v = version_view(s, cam, prof, long_side)
        imgs[prof] = {k: v[k] for k in ("raw", "final", "mask", "categories")}
        out["versions"][prof] = v["stats"]
    RESULTS[cid] = {"meta": out, "images": imgs}
    while len(RESULTS) > MAX_RESULTS:
        RESULTS.popitem(last=False)
    return out


def image(cid: str, profile: str, kind: str) -> np.ndarray:
    r = RESULTS.get(cid)
    if r is None or profile not in r["images"]:
        raise KeyError(cid)
    im = r["images"][profile]
    if kind == "raw":
        return im["raw"]
    if kind == "final":
        return im["final"]
    if kind == "final_outline":
        return P.outline(im["final"], im["mask"])
    if kind == "mask":
        return np.repeat((im["mask"] * 255).astype(np.uint8)[..., None], 3, 2)
    raise KeyError(kind)
