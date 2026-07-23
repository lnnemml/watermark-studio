"""Standalone tests for core.compositor (no Qt)."""

from __future__ import annotations

import cv2
import numpy as np

from core.compositor import build_feathered_alpha, composite_frame


def _circle_mask(size: int, radius: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), radius, 255, -1)
    return mask


def test_alpha_shape_and_range():
    mask = _circle_mask(64, 12)
    alpha = build_feathered_alpha(mask, feather_px=12)
    assert alpha.dtype == np.float32
    assert alpha.shape == mask.shape
    assert alpha.min() >= 0.0
    assert alpha.max() <= 1.0


def test_alpha_covers_mask():
    mask = _circle_mask(64, 12)
    alpha = build_feathered_alpha(mask, feather_px=12)
    # Every originally-masked pixel keeps positive alpha after dilate+blur.
    assert np.all(alpha[mask == 255] > 0.0)


def test_alpha_zero_outside():
    feather = 8
    mask = _circle_mask(128, 10)
    alpha = build_feathered_alpha(mask, feather_px=feather)

    # Distance from every pixel to the nearest masked pixel.
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    far = dist > feather * 3
    assert far.any()
    assert np.all(alpha[far] < 1e-3)


def test_composite_frame_no_mutation():
    frame = np.full((64, 64, 3), 100, dtype=np.uint8)
    original = frame.copy()
    crop = np.full((16, 16, 3), 200, dtype=np.uint8)
    alpha = np.ones((16, 16), dtype=np.float32)

    composite_frame(frame, crop, 8, 8, alpha)
    np.testing.assert_array_equal(frame, original)


def test_composite_frame_identity_outside_crop():
    frame = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    crop = np.full((16, 16, 3), 200, dtype=np.uint8)
    alpha = np.ones((16, 16), dtype=np.float32)
    cx, cy, cw, ch = 20, 24, 16, 16

    result = composite_frame(frame, crop, cx, cy, alpha)

    # Mask out the crop region; everything else must be byte-identical.
    outside = np.ones((64, 64), dtype=bool)
    outside[cy : cy + ch, cx : cx + cw] = False
    np.testing.assert_array_equal(result[outside], frame[outside])


def test_composite_frame_blend():
    frame = np.full((64, 64, 3), 50, dtype=np.uint8)
    crop = np.full((16, 16, 3), 220, dtype=np.uint8)
    alpha = np.ones((16, 16), dtype=np.float32)  # fully inpainted
    cx, cy = 8, 8

    result = composite_frame(frame, crop, cx, cy, alpha)
    region = result[cy : cy + 16, cx : cx + 16]
    assert np.all(np.abs(region.astype(int) - 220) <= 1)


def test_composite_frame_passthrough_zero_alpha():
    frame = np.full((64, 64, 3), 50, dtype=np.uint8)
    crop = np.full((16, 16, 3), 220, dtype=np.uint8)
    alpha = np.zeros((16, 16), dtype=np.float32)  # no inpaint contribution
    cx, cy = 8, 8

    result = composite_frame(frame, crop, cx, cy, alpha)
    np.testing.assert_array_equal(result, frame)


def test_feather_px_zero():
    mask = _circle_mask(64, 12)
    alpha = build_feathered_alpha(mask, feather_px=0)
    assert alpha.dtype == np.float32
    assert alpha.shape == mask.shape
    # With no feather the alpha is essentially binary (0 or 1).
    near = np.minimum(alpha, 1.0 - alpha)
    assert np.all(near < 1e-6)
