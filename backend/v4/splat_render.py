"""Reference 3D-Gaussian rasteriser in pure PyTorch (CPU or MPS). Runs inside .venv-v4.

Why it exists: SHARP renders with gsplat, whose rasteriser is CUDA-only, and this Mac has no CUDA. The
browser renders with Spark (WebGL). For exports, ground-truth metrics and tests we need a renderer that
reproduces SHARP's own rendering maths exactly and runs headless. This module is that renderer.

It follows gsplat 1.5.3 'classic' mode as SHARP calls it (sharp/utils/gsplat.py):
  * EWA projection with the same Jacobian, including gsplat's clamp of x/z, y/z to 1.3x the field of view;
  * eps2d = 0 (SHARP passes low_pass_filter_eps=0.0); 2D extent 3.33 sigma (gsplat _fully_fused_projection);
  * per-pixel alpha = min(0.999, opacity * exp(-0.5 d^T conic d)); fragments with alpha < 1/255 are skipped;
  * front-to-back compositing by camera depth with early termination once transmittance falls below 1e-4;
  * colours composited in LINEAR RGB over a black background, then converted to sRGB (SHARP's colour space).
Pixel (i, j) has its centre at (j + 0.5, i + 0.5) in the same coordinates as K (gsplat convention).

Algorithm: Gaussians are sorted by depth once. For each horizontal band of rows the visible Gaussians'
bounding boxes are expanded into (pixel, gaussian) fragments IN DEPTH ORDER; a stable sort by pixel keeps
depth order inside each pixel; transmittance is an exclusive segmented cumulative sum of log(1 - alpha),
done in float64 on the CPU (a float32 global cumsum over millions of fragments loses too much precision).
Not a fused kernel: correct, deterministic, ~seconds per frame, not interactive. The browser is interactive.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.999
T_MIN = 1e-4
EXTENT = 3.33
NEAR = 0.01


@dataclass
class Splats:
    means: torch.Tensor      # [N,3] metric, OpenCV camera convention of the SOURCE camera (x right, y down, z fwd)
    quats: torch.Tensor      # [N,4] wxyz
    scales: torch.Tensor     # [N,3] linear (not log)
    opacities: torch.Tensor  # [N]   0..1 (not logit)
    colors: torch.Tensor     # [N,3] base colour in the compositing space (see `space`)
    sh_rest: torch.Tensor | None = None   # [N,K-1,3] higher-order SH (standard 3DGS layout), None = view-independent
    space: str = "linear"    # "linear": SHARP - composite linear RGB, convert to sRGB after;
                             # "display": standard 3DGS - SH evaluated to display values, composited as-is

    @classmethod
    def from_arrays(cls, d: dict, device: str = "cpu") -> "Splats":
        t = lambda k: torch.as_tensor(np.asarray(d[k]), dtype=torch.float32, device=device)  # noqa: E731
        return cls(t("means"), t("quats"), t("scales"), t("opacities").reshape(-1), t("colors_linear"))

    def __len__(self) -> int:
        return int(self.means.shape[0])


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def intrinsics(f_px: float, width: int, height: int, cx: float | None = None, cy: float | None = None) -> np.ndarray:
    return np.array([[f_px, 0, width / 2 if cx is None else cx], [0, f_px, height / 2 if cy is None else cy], [0, 0, 1]], np.float64)


def sh_colors(s: Splats, viewmat: torch.Tensor) -> torch.Tensor:
    """View-dependent colour (3DGS convention): c = SH_C0*dc + sum_l Y_l(d) * f_l + 0.5, clamped at 0, where
    d = normalise(mean - camera centre). `colors` already holds SH_C0*dc + 0.5."""
    if s.sh_rest is None or s.sh_rest.shape[1] == 0:
        return s.colors
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    cam = -R.T @ t
    d = torch.nn.functional.normalize(s.means - cam, dim=-1)
    x, y, z = d.unbind(-1)
    C1, C2, C3 = 0.4886025119029199, [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396], \
        [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    basis = [-C1 * y, C1 * z, -C1 * x,
             C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy),
             C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy), C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
             C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)]
    k = s.sh_rest.shape[1]
    B = torch.stack(basis[:k], -1)                     # [N,k]
    return (s.colors + torch.einsum("nk,nkc->nc", B, s.sh_rest)).clamp(min=0)


def project(s: Splats, viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int, eps2d: float = 0.0,
            return_compensation: bool = False):
    """World -> image. Returns means2d [N,2], conic [N,3] (a, b, c of the inverse 2D covariance with the
    gsplat convention sigma = 0.5*(a dx^2 + c dy^2) + b dx dy), depth [N], radius [N,2] (0 = culled)."""
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    mc = s.means @ R.T + t
    Rq = quat_to_rotmat(s.quats)
    M = Rq * s.scales[:, None, :]
    cov = M @ M.transpose(1, 2)
    covc = R @ cov @ R.T
    x, y, z = mc.unbind(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    tanx, tany = 0.5 * width / fx, 0.5 * height / fy
    zs = torch.where(z.abs() < 1e-8, torch.full_like(z, 1e-8), z)
    xc = zs * torch.clamp(x / zs, min=-(cx / fx + 0.3 * tanx), max=(width - cx) / fx + 0.3 * tanx)
    yc = zs * torch.clamp(y / zs, min=-(cy / fy + 0.3 * tany), max=(height - cy) / fy + 0.3 * tany)
    O = torch.zeros_like(z)
    J = torch.stack([fx / zs, O, -fx * xc / zs ** 2, O, fy / zs, -fy * yc / zs ** 2], -1).reshape(-1, 2, 3)
    c2 = J @ covc @ J.transpose(1, 2)
    det0 = c2[:, 0, 0] * c2[:, 1, 1] - c2[:, 0, 1] * c2[:, 1, 0]
    if eps2d:
        c2 = c2 + eps2d * torch.eye(2, device=c2.device, dtype=c2.dtype)
    m2 = torch.stack([fx * x / zs + cx, fy * y / zs + cy], -1)
    det = (c2[:, 0, 0] * c2[:, 1, 1] - c2[:, 0, 1] * c2[:, 1, 0]).clamp(min=1e-10)
    conic = torch.stack([c2[:, 1, 1] / det, -(c2[:, 0, 1] + c2[:, 1, 0]) / 2 / det, c2[:, 0, 0] / det], -1)
    rad = torch.stack([torch.ceil(EXTENT * c2[:, 0, 0].clamp(min=0).sqrt()), torch.ceil(EXTENT * c2[:, 1, 1].clamp(min=0).sqrt())], -1)
    valid = (det > 1e-10) & (z > NEAR) & torch.isfinite(m2).all(-1)
    inside = (m2[:, 0] + rad[:, 0] > 0) & (m2[:, 0] - rad[:, 0] < width) & (m2[:, 1] + rad[:, 1] > 0) & (m2[:, 1] - rad[:, 1] < height)
    rad[~(valid & inside)] = 0
    if return_compensation:     # gsplat 'antialiased' mode: opacity *= sqrt(det_before_blur / det_after_blur)
        return m2, conic, z, rad, torch.sqrt(torch.clamp(det0 / det, min=0.0))
    return m2, conic, z, rad


@torch.no_grad()
def render(s: Splats, viewmat: np.ndarray, K: np.ndarray, width: int, height: int, *, band: int = 64,
           max_fragments: int = 24_000_000, background=(0.0, 0.0, 0.0), max_radius: int = 512,
           eps2d: float | None = None, antialiased: bool = False) -> dict:
    """Render one view. viewmat: 4x4 world->camera (OpenCV). Returns float32 numpy arrays:
    rgb (sRGB 0..1, composited over `background` given in linear RGB), alpha, depth (alpha-normalised,
    inf where alpha==0), and stats. Gaussians with a 2D radius above max_radius px are reported (stats) and
    clipped to that radius - they would otherwise dominate the fragment budget; 0 in all tested scenes so far."""
    dev = s.means.device
    vm = torch.as_tensor(viewmat, dtype=torch.float32, device=dev)
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    if eps2d is None:
        eps2d = 0.0 if s.space == "linear" else 0.3     # SHARP passes 0.0; standard 3DGS uses 0.3
    m2, conic, z, rad, comp = project(s, vm, Kt, width, height, eps2d, return_compensation=True)
    # opacity-aware extent: a Gaussian whose peak alpha is op never exceeds 1/255 beyond sqrt(2 ln(op*255)) sigma
    op = s.opacities * comp if antialiased else s.opacities
    keep = (rad[:, 0] > 0) & (op >= ALPHA_MIN)
    ext = torch.sqrt(2 * torch.log((op * 255).clamp(min=1.0))).clamp(max=EXTENT)
    rad = torch.ceil(rad / EXTENT * ext[:, None])
    keep &= (rad > 0).all(-1)
    idx = torch.nonzero(keep).squeeze(1)
    order = torch.argsort(z[idx], stable=True)
    idx = idx[order]
    m2, conic, z, rad, op, col = m2[idx], conic[idx], z[idx], rad[idx], op[idx], sh_colors(s, vm)[idx]
    huge = int((rad > max_radius).any(-1).sum())
    rad = rad.clamp(max=max_radius)
    x0 = (m2[:, 0] - rad[:, 0]).floor().clamp(0, width - 1).long()
    x1 = (m2[:, 0] + rad[:, 0]).ceil().clamp(0, width - 1).long()
    y0 = (m2[:, 1] - rad[:, 1]).floor().clamp(0, height - 1).long()
    y1 = (m2[:, 1] + rad[:, 1]).ceil().clamp(0, height - 1).long()

    out_c = torch.zeros(height * width, 3, dtype=torch.float64)
    out_a = torch.zeros(height * width, dtype=torch.float64)
    out_d = torch.zeros(height * width, dtype=torch.float64)
    frag_total, frag_peak, bands = 0, 0, 0
    pending = [(r, min(height, r + band)) for r in range(0, height, band)]
    while pending:
        r0, r1 = pending.pop(0)
        sel = torch.nonzero((y1 >= r0) & (y0 < r1)).squeeze(1)       # still in depth order
        if sel.numel() == 0:
            continue
        by0, by1 = y0[sel].clamp(min=r0), y1[sel].clamp(max=r1 - 1)
        bw = x1[sel] - x0[sel] + 1
        bh = by1 - by0 + 1
        cnt = bw * bh
        total = int(cnt.sum())
        if total > max_fragments and r1 - r0 > 1:                      # too many fragments: halve the band
            mid = (r0 + r1) // 2
            pending[:0] = [(r0, mid), (mid, r1)]
            continue
        bands += 1
        frag_total += total
        frag_peak = max(frag_peak, total)
        g = torch.repeat_interleave(torch.arange(sel.numel(), device=dev), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        local = torch.arange(total, device=dev) - start[g]
        px = x0[sel][g] + local % bw[g]
        py = by0[g] + local // bw[g]
        gi = sel[g]
        dx = px.float() + 0.5 - m2[gi, 0]
        dy = py.float() + 0.5 - m2[gi, 1]
        cc = conic[gi]
        sig = 0.5 * (cc[:, 0] * dx * dx + cc[:, 2] * dy * dy) + cc[:, 1] * dx * dy
        a = torch.clamp(op[gi] * torch.exp(-sig), max=ALPHA_MAX)
        ok = (a >= ALPHA_MIN) & (sig >= 0)
        pix = (py * width + px)[ok]
        a, gi = a[ok], gi[ok]
        if pix.numel() == 0:
            continue
        pix_s, perm = torch.sort(pix.cpu(), stable=True)          # gaussian order == depth order inside a pixel
        a = a.cpu()[perm].double()
        gi_c = gi.cpu()[perm]
        la = torch.log1p(-a)
        cs = torch.cumsum(la, 0)
        newseg = torch.ones_like(pix_s, dtype=torch.bool)
        newseg[1:] = pix_s[1:] != pix_s[:-1]
        seg_id = torch.cumsum(newseg.long(), 0) - 1
        seg_start = torch.nonzero(newseg).squeeze(1)
        base = (cs - la)[seg_start]                                   # cumsum just before each segment
        logT = cs - la - base[seg_id]                                 # exclusive, per pixel
        T = torch.exp(logT)
        # gsplat stops when the transmittance AFTER this fragment would drop below T_MIN (that fragment is skipped)
        w = torch.where(T * (1 - a) < T_MIN, torch.zeros_like(a), a * T)
        cols = col.cpu()[gi_c].double()
        out_c.index_add_(0, pix_s, cols * w[:, None])
        out_a.index_add_(0, pix_s, w)
        out_d.index_add_(0, pix_s, z.cpu()[gi_c].double() * w)
    bg = torch.as_tensor(background, dtype=torch.float64)
    lin = out_c + (1 - out_a)[:, None] * bg
    rgb = (linear_to_srgb(lin.clamp(0, 1)) if s.space == "linear" else lin.clamp(0, 1)).float().reshape(height, width, 3).numpy()
    alpha = out_a.float().reshape(height, width).numpy()
    depth = torch.where(out_a > 1e-8, out_d / out_a.clamp(min=1e-8), torch.full_like(out_d, float("inf"))).float().reshape(height, width).numpy()
    return {"rgb": rgb, "alpha": alpha, "depth": depth,
            "stats": {"visible": int(idx.numel()), "fragments": frag_total, "fragment_peak": frag_peak,
                      "bands": bands, "clipped_huge": huge}}


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-12) ** (1 / 2.4) - 0.055)


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def look_at(eye, target, up=(0.0, -1.0, 0.0)) -> np.ndarray:
    """world->camera 4x4 (OpenCV: +z forward, +y down) for a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)               # (0,0,1)x(0,-1,0) = (1,0,0): x right when +y is down
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])          # rows: camera axes in world coords
    V = np.eye(4)
    V[:3, :3] = R
    V[:3, 3] = -R @ eye
    return V


def hfov_deg(f_px: float, width: int) -> float:
    return math.degrees(2 * math.atan(width / 2 / f_px))


SH_C0 = 0.28209479177387814  # sqrt(1 / (4 pi))


def load_ply(path, device: str = "cpu") -> tuple["Splats", dict]:
    """Read a SHARP PLY back into linear-RGB splats (inverse of sharp.utils.gaussians.save_ply) plus its
    metadata (image_size [w, h], intrinsic 3x3). Plain binary little-endian PLY parsing, no plyfile needed."""
    raw = open(path, "rb").read()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    elements, cur = [], None
    for line in header:
        parts = line.split()
        if parts[:1] == ["format"] and parts[1] != "binary_little_endian":
            raise ValueError(f"unsupported PLY format {parts[1]}")
        if parts[:1] == ["element"]:
            cur = {"name": parts[1], "count": int(parts[2]), "props": []}
            elements.append(cur)
        elif parts[:1] == ["property"]:
            if parts[1] == "list":
                raise ValueError("PLY list properties are not supported")
            cur["props"].append((parts[2], {"float": "<f4", "float32": "<f4", "half": "<f2", "double": "<f8", "uchar": "u1",
                                            "uint8": "u1", "uint": "<u4", "int": "<i4", "short": "<i2", "ushort": "<u2"}[parts[1]]))
    off, data = end, {}
    for e in elements:
        dt = np.dtype(e["props"])
        data[e["name"]] = np.frombuffer(raw, dt, e["count"], off)
        off += dt.itemsize * e["count"]
    v = data["vertex"]
    names = v.dtype.names
    base = np.stack([v[f"f_dc_{i}"] for i in range(3)], -1).astype(np.float32) * SH_C0 + 0.5
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=device)  # noqa: E731
    sharp = "color_space" in data          # SHARP writes a color_space element; generic 3DGS exporters do not
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n[7:]))
    sh_rest = None
    if rest:
        k = len(rest) // 3                  # 3DGS layout: all R coefficients, then all G, then all B
        sh_rest = t(np.stack([v[n] for n in rest], -1).reshape(-1, 3, k).transpose(0, 2, 1))
    sp = Splats(means=t(np.stack([v["x"], v["y"], v["z"]], -1)),
                quats=t(np.stack([v[f"rot_{i}"] for i in range(4)], -1)),
                scales=t(np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], -1))),
                opacities=t(1 / (1 + np.exp(-v["opacity"].astype(np.float64)))),
                colors=srgb_to_linear(t(base).clamp(0, 1)) if sharp else t(base),
                sh_rest=None if sharp else sh_rest, space="linear" if sharp else "display")
    meta = {}
    if "image_size" in data:
        meta["image_size"] = [int(x) for x in data["image_size"]["image_size"]]
    if "intrinsic" in data:
        meta["intrinsic"] = data["intrinsic"]["intrinsic"].astype(np.float64).reshape(3, 3)
    return sp, meta
