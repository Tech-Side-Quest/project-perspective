"""V3.1: mask editor semantics, geometric reliability (tear leaks), overrides and job reuse."""
import numpy as np
import pytest

from backend.geometry import reliability as REL
from backend.geometry.camera import CameraState, Intrinsics
from backend.geometry.reconstruction import build_mesh
from backend.geometry.visibility import render as render_view
from backend.v3 import masks as M
from backend.v3 import presets as PR
from tests.unit.test_v3_masks import _wait, manager  # noqa: F401  (fixture)


def _auto(h=40, w=60, crop=None):
    cats = np.zeros((h, w), np.uint8)
    cats[10:20, 10:20] = 1                     # unsupported hole (invalid)
    valid = cats == 0
    mask = cats > 0
    if crop:
        x, y, cw, ch = crop
        inside = np.zeros_like(mask)
        inside[y:y + ch, x:x + cw] = True
        mask = mask & inside
    return M.V3Mask("strict", "preserve" if not crop else "crop", mask, cats, crop, {"mode": "strict"}), valid


def test_repair_adds_pixels_and_is_distinguishable():
    m, valid = _auto()
    e = np.zeros_like(m.categories)
    e[30:35, 40:50] = M.EDIT_REPAIR           # damaged but valid pixels
    e[12:14, 12:14] = M.EDIT_REPAIR           # already unsupported: no change, not counted as manual
    f = M.apply_edits(m, e, valid, "abc")
    assert f.mask[30:35, 40:50].all() and f.mask[10:20, 10:20].all()
    assert (f.categories[30:35, 40:50] == M.MANUAL_REPAIR).all()
    assert (f.categories[10:20, 10:20] == 1).all()            # unsupported stays category 1
    assert f.stats["manual_repair_pixels"] == 50


def test_protect_removes_only_valid_pixels():
    m, valid = _auto()
    m.mask[25:30, 25:30] = True                # e.g. an adaptive band on valid pixels
    e = np.zeros_like(m.categories)
    e[25:30, 25:30] = M.EDIT_PROTECT
    e[10:12, 10:20] = M.EDIT_PROTECT           # unsupported: cannot be protected (the render is black there)
    f = M.apply_edits(m, e, valid)
    assert not f.mask[25:30, 25:30].any() and (f.categories[25:30, 25:30] == M.MANUAL_PROTECT).all()
    assert f.mask[10:12, 10:20].all()
    assert f.stats["protect_ignored_pixels"] == 20 and f.stats["manual_protect_pixels"] == 25


def test_repair_respects_the_output_crop():
    m, valid = _auto(crop=(0, 0, 30, 40))
    e = np.zeros_like(m.categories)
    e[0:5, 25:40] = M.EDIT_REPAIR              # half inside, half outside the crop box
    f = M.apply_edits(m, e, valid)
    assert f.mask[0:5, 25:30].all() and not f.mask[0:5, 30:40].any()


def test_edit_map_validation():
    m, valid = _auto()
    with pytest.raises(ValueError):
        M.apply_edits(m, np.zeros((5, 5), np.uint8), valid)
    with pytest.raises(ValueError):
        M.apply_edits(m, np.full_like(m.categories, 3), valid)


def test_region_view_hatches_manual_edits():
    m, valid = _auto()
    e = np.zeros_like(m.categories)
    e[30:40, 40:60] = M.EDIT_REPAIR
    f = M.apply_edits(m, e, valid)
    img = M.region_view(np.full((40, 60, 3), 128, np.uint8), f.categories)
    patch = img[30:40, 40:60].reshape(-1, 3)
    assert len(np.unique(patch, axis=0)) >= 2                 # stripes, not a solid colour
    assert not np.array_equal(img[12, 12], img[32, 42])       # differs from unsupported


def _two_near_surfaces():
    """Wall at Z=4 above and below a near band whose left half is Z=1.2 and right half Z=1.5 (a 25 % jump,
    so the mesh is torn between them); the band's top and bottom edges are free silhouettes onto the wall."""
    h, w = 120, 160
    z = np.full((h, w), 4.0, np.float32)
    z[30:90, :80] = 1.2
    z[30:90, 80:] = 1.5
    intr = Intrinsics.from_diagonal_fov(w, h, 60)
    mesh = build_mesh(z, intr, 160, 0.08, "ratio")
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:] = (200, 200, 200)
    rgb[30:90] = (90, 70, 60)
    return mesh, intr, rgb, z


def test_tear_leak_flags_far_surface_between_adjacent_near_surfaces():
    mesh, intr, rgb, z = _two_near_surfaces()
    # orbit right and up: the 1.2 and 1.5 halves separate, and wall from below the band slides in behind
    # the opened tear (this is what happened behind the vase stems)
    cam = CameraState(orbit_az=12, orbit_el=12, pivot_z=1.3)
    r = render_view(mesh, rgb, intr, cam, 160, 120, 1.6, 1, "relative")
    leak = REL.tear_leak(mesh, intr, cam, 160, 120, r.valid, r.depth)
    assert leak.sum() > 50                                   # wall visible through the torn band
    assert (r.depth[leak] > 3.0).all()                       # and it IS the wall
    ys, xs = np.nonzero(leak)
    assert 66 <= xs.min() and xs.max() <= 94                 # only at the seam between the halves
    # silhouettes (band edge -> wall) are not flagged: wall seen right above/below the band is clean
    wall = r.valid & (r.depth > 3.0)
    assert (wall & ~leak).sum() > 3 * leak.sum()


def test_no_tear_no_leak():
    h, w = 120, 160
    z = np.full((h, w), 4.0, np.float32)
    z[30:90, :] = 1.2                                        # one near surface, only silhouettes
    intr = Intrinsics.from_diagonal_fov(w, h, 60)
    mesh = build_mesh(z, intr, 160, 0.08, "ratio")
    rgb = np.full((h, w, 3), 150, np.uint8)
    cam = CameraState(orbit_az=12, orbit_el=12, pivot_z=1.3)
    r = render_view(mesh, rgb, intr, cam, w, h, 1.6, 1, "relative")
    assert not REL.tear_leak(mesh, intr, cam, w, h, r.valid, r.depth).any()


def test_reliability_layers_are_subsets_of_valid():
    mesh, intr, rgb, z = _two_near_surfaces()
    cam = CameraState(orbit_az=-10, pivot_z=1.3)
    r = render_view(mesh, rgb, intr, cam, 160, 120, 1.6, 1, "relative")
    L = REL.maps(mesh, intr, cam, 160, 120, r.valid, r.depth, r.stretch, z, 0.08)
    assert set(L) == set(REL.LAYERS)
    for name, m in L.items():
        assert m.shape == r.valid.shape and not (m & ~r.valid).any(), name
    assert REL.visualize(rgb, L).shape == rgb.shape


def test_strength_guidance_roi_overrides_and_effective_steps():
    s = PR.settings_for("high", {"steps": 50, "strength": 0.6, "guidance": 6.5, "roi": [10, 20, 100, 80], "roi_only": True})
    assert s["steps"] == 50 and s["strength"] == 0.6 and s["guidance"] == 6.5 and s["roi"] == [10, 20, 100, 80]
    assert PR.effective_steps(s) == 30                       # what actually runs per crop and candidate
    assert PR.effective_steps({"model": "sdxl-inpainting-0.1-fp16"}) == 29
    for bad in ({"strength": 0.05}, {"guidance": 40}, {"roi": [0, 0, 4, 4]}, {"roi": [1, 2, 3]}):
        with pytest.raises(ValueError):
            PR.settings_for("high", bad)


def _sub(mgr, **over):
    render = np.full((32, 48, 3), 90, np.uint8)
    mask = np.zeros((32, 48), bool)
    mask[10:20, 10:30] = True
    if over.pop("bigger_mask", False):
        mask[20:25, 10:30] = True
    force = over.pop("force", False)
    return mgr.submit(session_id="s", view_id="v", scene_version=1, camera={}, render=render, mask=mask, mask_stats={},
                      crop=None, mode="strict", outpaint="preserve", preset="quick",
                      overrides={"seed": 1, "steps": 8, **over}, force=force)


def test_identical_request_reuses_result_and_any_change_runs_again(manager):  # noqa: F811
    a = _sub(manager)
    assert _wait(a) == "done"
    again = _sub(manager)
    assert again is a and a.reused == 1                      # same inputs: the finished result, no new inference
    changed = []
    for over in ({"steps": 9}, {"prompt": "a different prompt"}, {"strength": 0.7}, {"guidance": 5.0},
                 {"bigger_mask": True}, {"force": True}):
        j = _sub(manager, **over)
        assert j is not a and j.input_key != a.input_key or over.get("force"), over
        assert _wait(j) == "done"
        changed.append(j.id)
    assert len(set(changed)) == len(changed)
