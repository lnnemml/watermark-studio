"""Standalone tests for core.crop_planner (no Qt)."""

from __future__ import annotations

import numpy as np
import pytest

from core.crop_planner import compute_crop_box, crop_mask


def _mask(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w), dtype=np.uint8)


def test_basic_center():
    mask = _mask(100, 100)
    mask[30:70, 30:70] = 255  # 40x40 block centered
    cx, cy, cw, ch = compute_crop_box(mask, 100, 100, max_crop=320)

    assert cw == ch  # square
    assert cw % 16 == 0
    # Crop fully contains the painted block.
    assert cx <= 30 and cy <= 30
    assert cx + cw >= 70 and cy + ch >= 70
    # Within frame bounds.
    assert 0 <= cx and cx + cw <= 100
    assert 0 <= cy and cy + ch <= 100


def test_mask_near_edge():
    mask = _mask(200, 200)
    mask[180:200, 180:200] = 255  # bottom-right corner
    cx, cy, cw, ch = compute_crop_box(mask, 200, 200, max_crop=320)

    assert cx + cw <= 200
    assert cy + ch <= 200
    assert cx >= 0 and cy >= 0


def test_mask_near_origin():
    mask = _mask(200, 200)
    mask[0:20, 0:20] = 255  # top-left corner
    cx, cy, cw, ch = compute_crop_box(mask, 200, 200, max_crop=320)

    assert cx >= 0
    assert cy >= 0
    # Must still cover the painted region.
    assert cx == 0 and cy == 0


@pytest.mark.parametrize(
    "fw,fh,y0,y1,x0,x1",
    [
        (300, 300, 50, 90, 60, 130),
        (640, 480, 100, 260, 200, 210),
        (128, 128, 10, 20, 10, 20),
        (500, 500, 0, 400, 0, 400),
    ],
)
def test_div16(fw, fh, y0, y1, x0, x1):
    mask = _mask(fh, fw)
    mask[y0:y1, x0:x1] = 255
    _, _, cw, ch = compute_crop_box(mask, fw, fh, max_crop=320)
    assert cw % 16 == 0
    assert ch % 16 == 0


def test_small_mask_gets_max_crop():
    """A small watermark on a large frame should produce a max_crop-sized box,
    not a tight bbox-sized one — ProPainter needs surrounding context (L14)."""
    mask = _mask(1080, 1920)
    mask[500:520, 900:920] = 255  # 20×20 watermark
    cx, cy, cw, ch = compute_crop_box(mask, 1920, 1080, max_crop=320)
    assert cw == 320 and ch == 320
    assert cw % 16 == 0
    # Crop contains the mask.
    assert cx <= 900 and cx + cw >= 920
    assert cy <= 500 and cy + ch >= 520


def test_max_crop_cap():
    mask = _mask(1000, 1000)
    mask[100:900, 100:900] = 255  # huge painted area
    _, _, cw, ch = compute_crop_box(mask, 1000, 1000, max_crop=320)
    assert cw <= 320
    assert ch <= 320


def test_small_frame():
    # Frame smaller than 16 in one dimension.
    mask = _mask(10, 50)
    mask[2:8, 10:20] = 255
    cx, cy, cw, ch = compute_crop_box(mask, 50, 10, max_crop=320)
    # Crop side clamps to the largest multiple of 16 that fits, min 16.
    assert cw == 16 and ch == 16
    # Box origin stays non-negative even though crop exceeds frame height.
    assert cx >= 0 and cy >= 0


def test_empty_mask():
    mask = _mask(100, 100)
    with pytest.raises(ValueError, match="mask is empty"):
        compute_crop_box(mask, 100, 100)


def test_crop_mask():
    mask = _mask(100, 100)
    mask[30:70, 30:70] = 255
    cx, cy, cw, ch = compute_crop_box(mask, 100, 100)

    sub = crop_mask(mask, cx, cy, cw, ch)
    assert sub.shape == (ch, cw)
    # Equals the corresponding region of the original.
    np.testing.assert_array_equal(sub, mask[cy : cy + ch, cx : cx + cw])

    # Mutating the crop must not touch the source (it is a copy).
    sub[:] = 123
    assert not np.array_equal(mask[cy : cy + ch, cx : cx + cw], sub)
