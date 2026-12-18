"""Generate synthetic scenes with EXACT ground truth by analytic ray casting.

For each scene we write (tests/fixtures/synthetic/<scene>/):
  source.png              the 'photo' seen by the source camera
  z.npy                   true camera-space depth of every source pixel
  target_<move>.png       the TRUE novel view from a moved camera
  target_<move>_z.npy     its true depth
  target_<move>_seen.png  255 where the target pixel's surface point was visible to the source
                          camera (inside its frame and not occluded) — the true reprojectable set
  meta.json               camera, moves, scene description

Scenes are built from planes and discs with procedural textures (no photos, no licences).
These let tests measure reprojection accuracy and mask quality against the truth.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.geometry.camera import CameraState, Intrinsics, pose  # noqa: E402

import os

OUT = Path(os.environ.get("SYN_OUT", str(ROOT / "tests" / "fixtures" / "synthetic")))
# SYN_SCALE=2 renders 1920 x 1280 copies for the depth-upsampling benchmark (scripts/benchmark_depth_edges.py)
_K = int(os.environ.get("SYN_SCALE", "1"))
W, H, FOV, SS = 960 * _K, 640 * _K, 60.0, 2

FILM = np.array([0xF2, 0xEB, 0xDD]) / 255
PETROL = np.array([0x19, 0x2B, 0x29]) / 255
TEAL = np.array([0x42, 0x7F, 0x78]) / 255
MIST = np.array([0x90, 0xC5, 0xBE]) / 255
TANG = np.array([0xEB, 0x79, 0x4D]) / 255
AMBER = np.array([0xF6, 0xC5, 0x68]) / 255


def tex_wall(p):
    u, v = p[:, 0], p[:, 1]
    g = (np.abs(((u * 4) % 1) - 0.5) < 0.04) | (np.abs(((v * 4) % 1) - 0.5) < 0.04)
    c = np.where(g[:, None], TEAL, FILM)
    ring = np.abs(np.hypot(((u * 2) % 1) - 0.5, ((v * 2) % 1) - 0.5) - 0.3) < 0.03
    return np.where(ring[:, None], TANG, c)


def tex_floor(p):
    k = (np.floor(p[:, 0] * 3) + np.floor(p[:, 2] * 3)) % 2
    return np.where(k[:, None] > 0, MIST * 0.85, PETROL * 1.6)


def tex_card(p):
    bars = np.floor((p[:, 0] + 2) * 10) % 4
    cols = np.stack([TANG, AMBER, TEAL, FILM])
    c = cols[bars.astype(int)]
    edge = (np.abs(((p[:, 1] * 10) % 1) - 0.5) < 0.05)
    return np.where(edge[:, None], PETROL, c)


def tex_disc(p, centre):
    r = np.hypot(p[:, 0] - centre[0], p[:, 1] - centre[1])
    return np.where(((r * 14) % 1 < 0.5)[:, None], AMBER, TANG * 0.9)


# ---------------------------------------------------------------- 'mug_on_table': curved + thin + low contrast
LIGHT = np.array([-0.45, -0.75, -0.5]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
GLAZE = np.array([0.93, 0.92, 0.89])
WALLC = np.array([0.95, 0.94, 0.91])
MUG = {"cx": -0.05, "cz": 2.0, "R": 0.3, "Ri": 0.265, "top": 0.1, "bottom": 0.55, "floor": 0.48,
       "handle": {"c": (0.36, 0.33, 2.0), "Rt": 0.14, "rt": 0.035}}


def _shade(base, n):
    lam = 0.55 + 0.45 * np.clip(n @ LIGHT, 0, 1)
    return base * lam[:, None]


def _cyl_roots(o, d, cx, cz, r):
    ox, oz = o[0] - cx, o[2] - cz
    a = d[:, 0] ** 2 + d[:, 2] ** 2
    b = 2 * (ox * d[:, 0] + oz * d[:, 2])
    c = ox * ox + oz * oz - r * r
    disc = b * b - 4 * a * c
    sq = np.sqrt(np.maximum(disc, 0))
    t1 = np.where(disc >= 0, (-b - sq) / (2 * a), np.inf)
    t2 = np.where(disc >= 0, (-b + sq) / (2 * a), np.inf)
    return t1, t2


def cast_mug(o, d):
    m = MUG
    n = len(d)
    best = np.full(n, np.inf)
    col = np.zeros((n, 3))

    def take(t, ok, colour_fn):
        nonlocal best
        hit = ok & (t > 1e-6) & (t < best)
        if hit.any():
            best[hit] = t[hit]
            col[hit] = colour_fn(o + d[hit] * t[hit, None], hit)

    # wall z = 3.4 (low-contrast, faint grid) and wood table y = bottom
    tw = (3.4 - o[2]) / d[:, 2]
    take(tw, np.ones(n, bool), lambda p, h: np.where(((np.abs(((p[:, 0] * 2) % 1) - 0.5) < 0.012) | (np.abs(((p[:, 1] * 2) % 1) - 0.5) < 0.012))[:, None], WALLC * 0.9, WALLC))
    tt = (m["bottom"] - o[1]) / np.where(np.abs(d[:, 1]) < 1e-12, 1e-12, d[:, 1])
    pt = o + d * tt[:, None]
    take(tt, (pt[:, 2] < 3.4) & (pt[:, 2] > 0.3), lambda p, h: (np.array([0.62, 0.42, 0.25]) * (0.85 + 0.15 * np.sin(p[:, 0] * 37 + np.sin(p[:, 2] * 5) * 2))[:, None]))
    # outer wall
    for t in _cyl_roots(o, d, m["cx"], m["cz"], m["R"]):
        y = o[1] + d[:, 1] * t
        def c_out(p, h):
            nrm = np.stack([(p[:, 0] - m["cx"]) / m["R"], np.zeros(len(p)), (p[:, 2] - m["cz"]) / m["R"]], 1)
            band = (np.abs(p[:, 1] - (m["top"] + 0.07)) < 0.012)[:, None]
            return _shade(np.where(band, TEAL, GLAZE), nrm)
        take(t, (y >= m["top"]) & (y <= m["bottom"]), c_out)
    # inner wall (cavity), seen from inside
    for t in _cyl_roots(o, d, m["cx"], m["cz"], m["Ri"]):
        y = o[1] + d[:, 1] * t
        take(t, (y >= m["top"]) & (y <= m["floor"]),
             lambda p, h: _shade(GLAZE * 0.92, -np.stack([(p[:, 0] - m["cx"]) / m["Ri"], np.zeros(len(p)), (p[:, 2] - m["cz"]) / m["Ri"]], 1)))
    # rim annulus and cavity floor
    ty = (m["top"] - o[1]) / np.where(np.abs(d[:, 1]) < 1e-12, 1e-12, d[:, 1])
    py = o + d * ty[:, None]
    rho = np.hypot(py[:, 0] - m["cx"], py[:, 2] - m["cz"])
    take(ty, (rho >= m["Ri"]) & (rho <= m["R"]), lambda p, h: _shade(GLAZE, np.tile([0, -1.0, 0], (len(p), 1))))
    tf = (m["floor"] - o[1]) / np.where(np.abs(d[:, 1]) < 1e-12, 1e-12, d[:, 1])
    pf = o + d * tf[:, None]
    take(tf, np.hypot(pf[:, 0] - m["cx"], pf[:, 2] - m["cz"]) <= m["Ri"], lambda p, h: _shade(GLAZE * 0.8, np.tile([0, -1.0, 0], (len(p), 1))))
    # torus handle in the x-y plane (sphere tracing inside its bounding sphere)
    hc, Rt, rt = np.array(m["handle"]["c"]), m["handle"]["Rt"], m["handle"]["rt"]
    oc = o - hc
    b = d @ oc
    a = (d * d).sum(1)
    c = oc @ oc - (Rt + rt + 1e-3) ** 2
    disc = b * b - a * c
    cand = disc > 0
    t_h = np.full(n, np.inf)
    if cand.any():
        idx = np.nonzero(cand)[0]
        t = np.maximum((-b[idx] - np.sqrt(disc[idx])) / a[idx], 0)
        dd = d[idx] / np.sqrt(a[idx])[:, None]
        t = t * np.sqrt(a[idx])
        hitm = np.zeros(len(idx), bool)
        for _ in range(160):
            q = o + dd * t[:, None] - hc
            sdf = np.hypot(np.hypot(q[:, 0], q[:, 1]) - Rt, q[:, 2]) - rt
            hitm |= sdf < 1e-5
            t = np.where(hitm, t, t + sdf * 0.9)
        q = o + dd * t[:, None] - hc
        sdf = np.hypot(np.hypot(q[:, 0], q[:, 1]) - Rt, q[:, 2]) - rt
        ok = (sdf < 1e-4) & (np.hypot(q[:, 0] + hc[0] - m["cx"], q[:, 2] + hc[2] - m["cz"]) > m["R"] - 1e-3)
        t_h[idx[ok]] = (t / np.sqrt(a[idx]))[ok]

    def c_handle(p, h):
        q = p - hc
        rr = np.hypot(q[:, 0], q[:, 1])
        ctr = np.stack([q[:, 0] / rr * Rt, q[:, 1] / rr * Rt, np.zeros(len(p))], 1)
        nrm = (q - ctr) / rt
        return _shade(GLAZE, nrm)
    take(t_h, np.isfinite(t_h), c_handle)
    return best, col


# Each object: (kind, params, texture) -- planes are z = const (fronto-parallel) or y = const (floor)
SCENES = {
    "card_and_wall": {
        "desc": "fronto-parallel colour card at Z=1.4 in front of a gridded wall at Z=4; checker floor",
        "objects": [("zplane", {"z": 4.0}, tex_wall), ("floor", {"y": 0.9, "zmax": 4.0}, tex_floor),
                    ("rect", {"z": 1.4, "x0": -0.42, "x1": 0.18, "y0": -0.32, "y1": 0.30}, tex_card)],
    },
    "disc_layers": {
        "desc": "three discs at Z=1.2, 2.0, 2.8 in front of a wall at Z=5 (stacked occlusions)",
        "objects": [("zplane", {"z": 5.0}, tex_wall),
                    ("disc", {"z": 1.2, "c": (0.25, 0.05), "r": 0.16}, None),
                    ("disc", {"z": 2.0, "c": (-0.15, -0.1), "r": 0.35}, None),
                    ("disc", {"z": 2.8, "c": (0.35, -0.35), "r": 0.5}, None)],
    },
    "mug_on_table": {
        "desc": "off-white glazed mug (cylinder with open cavity, rim, torus handle) on a wood table, low-contrast pale wall at Z=3.4",
        "objects": [("custom", cast_mug, None)],
    },
    "corridor": {
        "desc": "slanted floor and a slanted side wall receding from Z=1 to Z=6 (smooth depth, no hard edges except the far wall)",
        "objects": [("zplane", {"z": 6.0}, tex_wall), ("floor", {"y": 0.6, "zmax": 6.0}, tex_floor),
                    ("xwall", {"x": -0.9, "zmax": 6.0}, tex_wall)],
    },
}
MOVES = {"right": CameraState(tx=0.08), "up": CameraState(ty=0.06), "push": CameraState(tz=0.25),
         "orbit": CameraState(orbit_az=5, pivot_z=2.0)}


def cast(objects, origin, dirs):
    n = len(dirs)
    best = np.full(n, np.inf)
    col = np.zeros((n, 3))
    for kind, prm, tex in objects:
        if kind == "custom":
            t, c = prm(origin, dirs)
            hit = t < best
            best[hit], col[hit] = t[hit], c[hit]
            continue
        if kind in ("zplane", "rect", "disc"):
            t = (prm["z"] - origin[2]) / np.where(np.abs(dirs[:, 2]) < 1e-12, 1e-12, dirs[:, 2])
        elif kind == "floor":
            t = (prm["y"] - origin[1]) / np.where(np.abs(dirs[:, 1]) < 1e-12, 1e-12, dirs[:, 1])
        else:  # xwall
            t = (prm["x"] - origin[0]) / np.where(np.abs(dirs[:, 0]) < 1e-12, 1e-12, dirs[:, 0])
        p = origin + dirs * t[:, None]
        ok = t > 1e-6
        if kind == "rect":
            ok &= (p[:, 0] >= prm["x0"]) & (p[:, 0] <= prm["x1"]) & (p[:, 1] >= prm["y0"]) & (p[:, 1] <= prm["y1"])
        elif kind == "disc":
            ok &= np.hypot(p[:, 0] - prm["c"][0], p[:, 1] - prm["c"][1]) <= prm["r"]
        elif kind in ("floor", "xwall"):
            ok &= (p[:, 2] > 0.2) & (p[:, 2] <= prm["zmax"])
        hit = ok & (t < best)
        if hit.any():
            best[hit] = t[hit]
            c = tex_disc(p[hit], prm["c"]) if kind == "disc" else tex(p[hit])
            col[hit] = c
    return best, col


def render(objects, state: CameraState, intr: Intrinsics, ss: int = SS):
    r, c = pose(state)
    k = intr.scaled(intr.width * ss, intr.height * ss, state.zoom)
    xs = (np.arange(k.width) + 0.5 - k.cx) / k.fx
    ys = (np.arange(k.height) + 0.5 - k.cy) / k.fy
    gx, gy = np.meshgrid(xs, ys)
    d_cam = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1)
    dirs = d_cam @ r.T  # camera -> world
    t, col = cast(objects, c, dirs)
    z_cam = t  # d_cam has unit z, so ray parameter t == camera-space depth
    pts = c + dirs * t[:, None]
    col = col.reshape(k.height, k.width, 3)
    z_cam = z_cam.reshape(k.height, k.width)
    pts = pts.reshape(k.height, k.width, 3)
    if ss > 1:  # box-filter supersampling for the image; depth/points taken at pixel centres of the sub-grid
        col = col.reshape(intr.height, ss, intr.width, ss, 3).mean((1, 3))
        z_cam = z_cam[ss // 2::ss, ss // 2::ss]
        pts = pts[ss // 2::ss, ss // 2::ss]
    return (np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8), z_cam.astype(np.float32), pts


def seen_by_source(pts, src_z, intr: Intrinsics):
    """True where a world point projects inside the source frame and is the nearest surface there."""
    p = pts.reshape(-1, 3)
    x = intr.fx * p[:, 0] / p[:, 2] + intr.cx
    y = intr.fy * p[:, 1] / p[:, 2] + intr.cy
    inside = (p[:, 2] > 0) & (x >= 0) & (x < intr.width) & (y >= 0) & (y < intr.height)
    ix = np.clip(x.astype(int), 0, intr.width - 1)
    iy = np.clip(y.astype(int), 0, intr.height - 1)
    zs = src_z[iy, ix]
    vis = inside & (p[:, 2] <= zs * 1.02 + 1e-6)
    return vis.reshape(pts.shape[:2])


def main() -> int:
    from PIL import Image

    intr = Intrinsics.from_diagonal_fov(W, H, FOV)
    only = set(sys.argv[1:])
    for name, sc in SCENES.items():
        if only and name not in only:
            continue
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        src, z, _ = render(sc["objects"], CameraState(), intr)
        Image.fromarray(src).save(d / "source.png")
        np.save(d / "z.npy", z)
        meta = {"scene": name, "description": sc["desc"], "width": W, "height": H, "diagonal_fov_deg": FOV,
                "z_min": float(z.min()), "z_max": float(z.max()), "supersampling": SS, "moves": {}}
        for mv, st in MOVES.items():
            img, tz, pts = render(sc["objects"], st, intr)
            seen = seen_by_source(pts, z, intr)
            Image.fromarray(img).save(d / f"target_{mv}.png")
            np.save(d / f"target_{mv}_z.npy", tz)
            Image.fromarray((seen * 255).astype(np.uint8)).save(d / f"target_{mv}_seen.png")
            meta["moves"][mv] = {"camera": st.__dict__, "unseen_fraction": round(float(1 - seen.mean()), 5)}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{name}: z {meta['z_min']:.2f}..{meta['z_max']:.2f}  " + "  ".join(f"{k} unseen {v['unseen_fraction']:.3f}" for k, v in meta["moves"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
