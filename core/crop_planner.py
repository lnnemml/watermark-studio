"""Crop planning for the ProPainter pipeline.

Given a paint mask, compute the smallest square crop box that fully covers the
masked region, aligned to a multiple of 16, capped by the active VRAM preset's
``max_crop`` and clamped to the frame. ProPainter runs on this crop only — never
the full frame — which keeps a 4GB GPU comfortably within budget and preserves
every pixel outside the crop untouched. See ADR-0002.

Ported from ``compute_crop_box`` in ``raw/prototypes/propainter_clean.py``, but
takes a mask array (as produced by ``core.mask_model.MaskModel.get_mask``)
instead of a pre-computed bounding rectangle.

Qt-free: depends only on numpy and stdlib.
"""

from __future__ import annotations

import numpy as np


def compute_crop_box(
    mask: np.ndarray,
    frame_width: int,
    frame_height: int,
    max_crop: int = 320,
) -> tuple[int, int, int, int]:
    """Compute a square crop box around the masked region.

    Args:
        mask: uint8 ``(H, W)`` mask where non-zero marks pixels to remove.
        frame_width: Width of the source frame in pixels.
        frame_height: Height of the source frame in pixels.
        max_crop: Maximum crop side length (from the active VRAM preset).

    Returns:
        ``(cx, cy, cw, ch)`` — top-left corner and size of the crop box. The box
        is always square (``cw == ch``), a multiple of 16, and fully contained
        within ``(0, 0, frame_width, frame_height)``.

    Raises:
        ValueError: If the mask has no non-zero pixels.
    """
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError(
            "Cannot process — the mask is empty. Paint the area to remove first."
        )

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox_w = x_max - x_min + 1
    bbox_h = y_max - y_min + 1
    center_x = x_min + bbox_w // 2
    center_y = y_min + bbox_h // 2

    # Start from max_crop as the floor — ProPainter needs surrounding context
    # to reconstruct the background (a tight bbox crop produces black fill).
    # If the mask is larger than max_crop, expand to cover it; the cap below
    # brings it back to max_crop for VRAM safety (L14). Round *up* to a
    # multiple of 16 so the crop never clips the mask (ProPainter needs /16).
    crop_size = max(bbox_w, bbox_h, max_crop)
    crop_size = ((crop_size + 15) // 16) * 16

    # Cap at the VRAM preset's budget (max_crop is itself a multiple of 16).
    crop_size = min(crop_size, max_crop)

    # Never larger than the frame; if it is, shrink to fit and re-align *down*
    # to a multiple of 16 so the box stays inside the frame.
    if crop_size > frame_width or crop_size > frame_height:
        crop_size = min(frame_width, frame_height)
        crop_size -= crop_size % 16

    # Minimum viable crop.
    if crop_size < 16:
        crop_size = 16

    # Center on the bbox, then clamp so the box stays inside the frame.
    cx = max(0, min(center_x - crop_size // 2, frame_width - crop_size))
    cy = max(0, min(center_y - crop_size // 2, frame_height - crop_size))

    return int(cx), int(cy), int(crop_size), int(crop_size)


def crop_mask(
    mask: np.ndarray, cx: int, cy: int, cw: int, ch: int
) -> np.ndarray:
    """Extract the portion of ``mask`` within the crop box.

    Args:
        mask: uint8 ``(H, W)`` mask.
        cx: Crop box top-left x (from :func:`compute_crop_box`).
        cy: Crop box top-left y.
        cw: Crop box width.
        ch: Crop box height.

    Returns:
        A copy of ``mask[cy:cy+ch, cx:cx+cw]`` — safe to hand to ProPainter and
        the compositor without aliasing the source mask.
    """
    return mask[cy : cy + ch, cx : cx + cw].copy()
