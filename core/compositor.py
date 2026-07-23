"""Masked, feathered compositing of inpainted crops back onto the source.

Only the pixels under the user's mask are blended back; everything outside the
feathered alpha stays byte-identical to the source. This prevents the color
drift that a whole-crop overlay introduces through ProPainter's encode
round-trip (a laptop lid visibly changed tone in prototyping). See ADR-0003 and
learnings.md L4.

Ported from ``composite_back`` in ``raw/prototypes/propainter_clean.py``
(lines 298–325): dilate the mask, gaussian-blur it into a soft alpha, then
alpha-blend the inpainted crop into the crop region of the original.

Qt-free: depends only on numpy, cv2, and stdlib.
"""

from __future__ import annotations

import cv2
import numpy as np


def build_feathered_alpha(mask: np.ndarray, feather_px: int = 12) -> np.ndarray:
    """Build a soft alpha matte from a binary mask.

    The mask is dilated (so the blend covers a little beyond the painted glyph —
    watermarks glow past their visible edge, learnings.md L5) and then gaussian
    blurred into a feathered 0.0–1.0 alpha.

    Args:
        mask: uint8 ``(H, W)`` mask where ``255`` marks pixels to replace.
        feather_px: Feather radius in pixels (drives both dilation and blur).

    Returns:
        float32 ``(H, W)`` alpha in ``[0.0, 1.0]``.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (feather_px * 2 + 1, feather_px * 2 + 1)
    )
    dilated = cv2.dilate(mask, kernel, iterations=1)

    ksize = feather_px * 4 + 1
    if ksize % 2 == 0:
        ksize += 1

    alpha = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (ksize, ksize), 0)
    return alpha


def composite_frame(
    original_frame: np.ndarray,
    inpainted_crop: np.ndarray,
    cx: int,
    cy: int,
    alpha: np.ndarray,
) -> np.ndarray:
    """Blend an inpainted crop into one frame, masked by a feathered alpha.

    Args:
        original_frame: BGR uint8 ``(H, W, 3)`` full source frame.
        inpainted_crop: BGR uint8 ``(ch, cw, 3)`` engine output for the crop.
        cx: Crop box top-left x in the original frame.
        cy: Crop box top-left y in the original frame.
        alpha: float32 ``(ch, cw)`` feathered alpha from
            :func:`build_feathered_alpha` applied to the cropped mask.

    Returns:
        A new BGR uint8 ``(H, W, 3)`` frame. The input is not mutated; pixels
        outside the crop region are byte-identical to ``original_frame``.
    """
    result = original_frame.copy()
    ch, cw = inpainted_crop.shape[:2]

    alpha3 = alpha[:, :, np.newaxis]  # (ch, cw, 1)
    roi = result[cy : cy + ch, cx : cx + cw].astype(np.float32)
    inp = inpainted_crop.astype(np.float32)
    blended = inp * alpha3 + roi * (1.0 - alpha3)
    result[cy : cy + ch, cx : cx + cw] = blended.astype(np.uint8)

    return result


def composite_photo(
    original: np.ndarray,
    inpainted_crop: np.ndarray,
    cx: int,
    cy: int,
    alpha: np.ndarray,
) -> np.ndarray:
    """Composite an inpainted crop back onto a still photo.

    Identical logic to :func:`composite_frame`; provided as a named entry point
    for the photo pipeline (Stage C) so call sites read clearly.

    Args:
        original: BGR uint8 ``(H, W, 3)`` source image.
        inpainted_crop: BGR uint8 ``(ch, cw, 3)`` engine output for the crop.
        cx: Crop box top-left x in the original image.
        cy: Crop box top-left y in the original image.
        alpha: float32 ``(ch, cw)`` feathered alpha.

    Returns:
        A new BGR uint8 ``(H, W, 3)`` image; the input is not mutated.
    """
    return composite_frame(original, inpainted_crop, cx, cy, alpha)
