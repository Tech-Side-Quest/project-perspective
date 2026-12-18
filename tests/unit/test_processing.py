import io

import numpy as np
import pytest
from PIL import Image

from backend.processing import compositing
from backend.processing.image_io import ImageError, decode, encode, fit_long_side
from backend.processing.metrics import compare, psnr, ssim


def test_composite_preserves_valid_pixels_exactly():
    rng = np.random.default_rng(0)
    render = rng.integers(0, 255, (50, 60, 3), dtype=np.uint8)
    fill = rng.integers(0, 255, (50, 60, 3), dtype=np.uint8)
    mask = np.zeros((50, 60), bool); mask[10:20, 10:30] = True
    out = compositing.composite(render, fill, mask)
    assert np.array_equal(out[~mask], render[~mask]) and np.array_equal(out[mask], fill[mask])


def test_quick_repair_only_touches_mask():
    img = np.full((300, 400, 3), 120, np.uint8)
    mask = np.zeros((300, 400), bool); mask[100:150, 100:200] = True
    img[mask] = 0
    q = compositing.quick_repair(img, mask, max_side=200)
    assert np.array_equal(q.rgb[~mask], img[~mask])
    assert abs(int(q.rgb[mask].mean()) - 120) < 15


def test_plan_crops_cover_mask_and_tile_strips():
    mask = np.zeros((680, 1024), bool)
    mask[:, 1000:] = True               # out-of-frame strip
    mask[300:340, 200:260] = True       # small disocclusion
    crops = compositing.plan_crops(mask, 512)
    cover = np.zeros_like(mask)
    for c in crops:
        cover[c.y0:c.y1, c.x0:c.x1] = True
        assert c.x1 - c.x0 <= 768 and c.y1 - c.y0 <= 768
    assert cover[mask].all()
    assert compositing.plan_crops(np.zeros((10, 10), bool)) == []


def jpeg_with_orientation(orientation: int) -> bytes:
    im = Image.new("RGB", (200, 100), (255, 0, 0))
    im.paste((0, 0, 255), (0, 0, 100, 100))   # left half blue
    exif = Image.Exif(); exif[0x0112] = orientation
    b = io.BytesIO(); im.save(b, "JPEG", exif=exif.tobytes()); return b.getvalue()


def test_exif_orientation_applied():
    d = decode(jpeg_with_orientation(6))   # rotate 90 CW on display
    assert d.rgb.shape[:2] == (200, 100) and d.exif_orientation == 6
    assert d.rgb[5, 50, 2] > 200            # blue (left half) now on top


def test_png_alpha_composited_on_white():
    im = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    b = io.BytesIO(); im.save(b, "PNG")
    d = decode(b.getvalue())
    assert d.rgb.mean() > 250


def test_rejects_garbage_and_tiny():
    with pytest.raises(ImageError):
        decode(b"not an image at all")
    b = io.BytesIO(); Image.new("RGB", (20, 20)).save(b, "PNG")
    with pytest.raises(ImageError):
        decode(b.getvalue())


def test_heic_roundtrip_if_supported():
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    b = io.BytesIO()
    try:
        Image.new("RGB", (160, 120), (10, 200, 30)).save(b, "HEIF")
    except Exception:
        pytest.skip("HEIF encoder not available")
    d = decode(b.getvalue())
    assert d.rgb.shape == (120, 160, 3) and abs(int(d.rgb[..., 1].mean()) - 200) < 8


def test_encode_strips_metadata():
    rgb = np.zeros((64, 64, 3), np.uint8)
    for fmt in ("PNG", "JPEG"):
        im = Image.open(io.BytesIO(encode(rgb, fmt)))
        assert len(im.getexif()) == 0 and "icc_profile" not in im.info


def test_fit_long_side_never_upscales():
    a = np.zeros((100, 50, 3), np.uint8)
    assert fit_long_side(a, 400).shape == a.shape
    assert fit_long_side(np.zeros((1000, 500, 3), np.uint8), 400).shape == (400, 200, 3)


def test_metrics():
    a = np.full((40, 40, 3), 100, np.uint8)
    assert psnr(a, a) == float("inf") and ssim(a, a) > 0.999
    b = a.copy(); b[0, 0] = 0
    c = compare(a, b)
    assert c["mae"] > 0 and c["psnr_db"] > 30
