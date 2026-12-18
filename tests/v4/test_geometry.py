"""V4 geometry tests. Run with the ISOLATED environment:
    .venv-v4/bin/python -I -m pytest tests/v4 -q
They check the headless reference renderer against gsplat 1.5.3's own PyTorch reference implementation
(projection, SH) and against a brute-force per-pixel compositor, plus PLY decoding."""
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.v4 import splat_render as SR  # noqa: E402

gs = pytest.importorskip("gsplat.cuda._torch_impl")


def _scene(n=300, seed=0, space="display", sh=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    means = torch.stack([(r(n) - 0.5) * 2.0, (r(n) - 0.5) * 1.5, 2 + 3 * r(n)], -1)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    scales = 0.01 + 0.08 * r(n, 3)
    return SR.Splats(means, quats, scales, 0.05 + 0.94 * r(n), r(n, 3),
                     sh_rest=(0.2 * torch.randn(n, sh, 3, generator=g) if sh else None), space=space)


def _view(seed=1):
    V = SR.look_at([0.3, -0.2, -0.4], [0.0, 0.1, 3.0])
    return V


def test_look_at_points_the_camera_at_the_target():
    V = SR.look_at([1.0, 2.0, -3.0], [0.5, 0.0, 4.0])
    p = V @ np.array([0.5, 0.0, 4.0, 1.0])
    assert abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9 and p[2] > 0
    assert np.allclose(V[:3, :3] @ V[:3, :3].T, np.eye(3)) and np.linalg.det(V[:3, :3]) > 0
    assert np.allclose(-V[:3, :3].T @ V[:3, 3], [1.0, 2.0, -3.0])


@pytest.mark.parametrize("eps2d", [0.0, 0.3])
def test_projection_matches_gsplat_reference(eps2d):
    s = _scene()
    V, K = torch.tensor(_view(), dtype=torch.float32), torch.tensor(SR.intrinsics(420.0, 320, 240, 150.0, 128.0), dtype=torch.float32)
    m2, conic, z, rad = SR.project(s, V, K, 320, 240, eps2d)
    R = SR.quat_to_rotmat(s.quats)
    M = R * s.scales[:, None, :]
    radii, m2g, zg, conicg, _ = gs._fully_fused_projection(s.means, M @ M.transpose(1, 2), V[None], K[None], 320, 240, eps2d=eps2d)
    vis = radii[0].sum(-1) > 0
    assert torch.equal(vis, rad.sum(-1) > 0)
    assert vis.sum() > 100
    assert torch.allclose(m2[vis], m2g[0][vis], atol=1e-3)
    assert torch.allclose(z, zg[0], atol=1e-6)
    assert torch.allclose(conic[vis], conicg[0][vis], rtol=1e-3, atol=1e-4)
    assert torch.equal(rad[vis].int(), radii[0][vis])


def test_sh_degree3_matches_gsplat_reference():
    s = _scene(sh=15)
    V = torch.tensor(_view(), dtype=torch.float32)
    ours = SR.sh_colors(s, V)
    dc = (s.colors - 0.5) / SR.SH_C0
    coeffs = torch.cat([dc[:, None, :], s.sh_rest], 1)               # [N,16,3]
    cam = -V[:3, :3].T @ V[:3, 3]
    ref = (gs._spherical_harmonics(3, s.means - cam, coeffs) + 0.5).clamp(min=0)
    assert (ours - ref).abs().max() < 1e-5


def _brute(s, V, K, w, h, eps2d):
    """Per-pixel front-to-back compositing with gsplat's rules, in float64, no banding / fragments."""
    m2, conic, z, rad = (t.double() for t in SR.project(s, torch.tensor(V, dtype=torch.float32), torch.tensor(K, dtype=torch.float32), w, h, eps2d))
    col = SR.sh_colors(s, torch.tensor(V, dtype=torch.float32)).double()
    op = s.opacities.double()
    order = [i for i in torch.argsort(z, stable=True).tolist() if rad[i].sum() > 0]
    img = np.zeros((h, w, 3))
    for py in range(h):
        for px in range(w):
            T, c = 1.0, np.zeros(3)
            for i in order:
                dx, dy = px + 0.5 - m2[i, 0].item(), py + 0.5 - m2[i, 1].item()
                a_, b_, c_ = conic[i].tolist()
                sig = 0.5 * (a_ * dx * dx + c_ * dy * dy) + b_ * dx * dy
                if sig < 0:
                    continue
                a = min(SR.ALPHA_MAX, op[i].item() * math.exp(-sig))
                if a < SR.ALPHA_MIN:
                    continue
                if T * (1 - a) < SR.T_MIN:
                    break
                c += col[i].numpy() * a * T
                T *= 1 - a
            img[py, px] = c
    return img


def test_compositing_matches_brute_force():
    s = _scene(n=40, seed=3)
    V, K = _view(), SR.intrinsics(60.0, 40, 30)
    out = SR.render(s, V, K, 40, 30, band=7, max_fragments=400)      # tiny budget: exercises band splitting
    ref = _brute(s, V, K, 40, 30, 0.3)
    assert out["stats"]["bands"] > 5
    assert np.abs(out["rgb"] - ref.clip(0, 1)).max() < 2e-4


def test_single_gaussian_centre_pixel_alpha_equals_opacity():
    s = SR.Splats(torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([[1.0, 0, 0, 0]]), torch.full((1, 3), 0.05),
                  torch.tensor([0.6]), torch.tensor([[1.0, 0.5, 0.25]]), space="display")
    out = SR.render(s, np.eye(4), SR.intrinsics(100.0, 32, 32, 16.5, 16.5), 32, 32)
    assert abs(out["alpha"][16, 16] - 0.6) < 1e-6
    assert np.allclose(out["rgb"][16, 16], [0.6, 0.3, 0.15], atol=1e-6)
    assert abs(out["depth"][16, 16] - 2.0) < 1e-6


def test_linear_space_is_converted_to_srgb():
    s = SR.Splats(torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([[1.0, 0, 0, 0]]), torch.full((1, 3), 0.5),
                  torch.tensor([0.999]), torch.tensor([[0.2140, 0.2140, 0.2140]]), space="linear")
    out = SR.render(s, np.eye(4), SR.intrinsics(100.0, 16, 16, 8.5, 8.5), 16, 16)
    expected = SR.linear_to_srgb(torch.tensor(0.2140 * 0.999, dtype=torch.float64)).item()   # composited in LINEAR, then sRGB
    assert abs(out["rgb"][8, 8, 0] - expected) < 1e-5
    assert abs(expected - 0.2140 * 0.999) > 0.2                     # i.e. not composited in display space


def _write_ply(path, n, rest=9, extra_elements=b""):
    rng = np.random.default_rng(0)
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + sorted(f"f_rest_{i}" for i in range(rest)) + \
            ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]   # alphabetical f_rest, as some 3DGS trainers write
    vals = rng.normal(size=(n, len(names))).astype("<f4")
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {k}\n" for k in names) + "end_header\n"
    path.write_bytes(hdr.encode() + vals.tobytes())
    return dict(zip(names, vals.T))


def test_ply_decoding_reads_rest_coefficients_by_name(tmp_path):
    cols = _write_ply(tmp_path / "s.ply", 7, rest=9)
    s, meta = SR.load_ply(tmp_path / "s.ply")
    assert s.space == "display" and len(s) == 7 and meta == {}
    assert torch.allclose(s.scales, torch.tensor(np.exp(np.stack([cols[f"scale_{i}"] for i in range(3)], -1))), rtol=1e-5)
    assert torch.allclose(s.opacities, torch.tensor(1 / (1 + np.exp(-cols["opacity"].astype(np.float64))), dtype=torch.float32), atol=1e-6)
    assert torch.allclose(s.colors[:, 1], torch.tensor(cols["f_dc_1"] * SR.SH_C0 + 0.5), atol=1e-6)
    # 3DGS layout: f_rest_0..2 are the three degree-1 coefficients of RED; f_rest_3.. of GREEN
    assert s.sh_rest.shape == (7, 3, 3)
    assert torch.allclose(s.sh_rest[:, 1, 0], torch.tensor(cols["f_rest_1"]))
    assert torch.allclose(s.sh_rest[:, 0, 1], torch.tensor(cols["f_rest_3"]))
    assert torch.allclose(s.sh_rest[:, 2, 2], torch.tensor(cols["f_rest_8"]))


def test_antialiased_compensation_matches_gsplat_reference():
    s = _scene(seed=7)
    V, K = torch.tensor(_view(), dtype=torch.float32), torch.tensor(SR.intrinsics(300.0, 200, 150), dtype=torch.float32)
    *_, comp = SR.project(s, V, K, 200, 150, 0.3, return_compensation=True)
    R = SR.quat_to_rotmat(s.quats)
    M = R * s.scales[:, None, :]
    radii, *_, compg = gs._fully_fused_projection(s.means, M @ M.transpose(1, 2), V[None], K[None], 200, 150, eps2d=0.3, calc_compensations=True)
    vis = radii[0].sum(-1) > 0
    assert torch.allclose(comp[vis], compg[0][vis], atol=1e-5)
