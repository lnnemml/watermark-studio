"""Mask data model: the paintable mask array plus a stroke-granular undo stack.

Pure OpenCV + numpy, no Qt — tested standalone. The mask is ``uint8`` (H, W)
where ``255`` marks pixels to remove and ``0`` is clear. Stroke drawing is
ported from ``raw/prototypes/propainter_clean.py`` (``_stroke``): a thick line
plus an end cap so fast mouse moves leave no gaps (learnings.md L10).
"""

from __future__ import annotations

import cv2
import numpy as np

_UNDO_CAP = 50


class MaskModel:
    """Owns the mask array and an undo/redo history of whole strokes."""

    def __init__(self, width: int, height: int) -> None:
        self._mask = np.zeros((height, width), dtype=np.uint8)
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []

    # --- State -----------------------------------------------------------

    def get_mask(self) -> np.ndarray:
        """Return a copy of the current mask (external mutation is prevented)."""
        return self._mask.copy()

    def is_empty(self) -> bool:
        """True if no pixel is masked."""
        return not bool(self._mask.any())

    # --- History ---------------------------------------------------------

    def begin_stroke(self) -> None:
        """Snapshot the mask before a new gesture; drop the redo history.

        Call once on mouse-down so one undo step equals one continuous stroke.
        """
        self._push_undo()
        self._redo.clear()

    def _push_undo(self) -> None:
        self._undo.append(self._mask.copy())
        if len(self._undo) > _UNDO_CAP:
            self._undo.pop(0)

    def undo(self) -> bool:
        """Restore the mask to before the last stroke. True if anything changed."""
        if not self._undo:
            return False
        self._redo.append(self._mask.copy())
        self._mask = self._undo.pop()
        return True

    def redo(self) -> bool:
        """Reapply the last undone stroke. True if anything changed."""
        if not self._redo:
            return False
        self._undo.append(self._mask.copy())
        self._mask = self._redo.pop()
        return True

    # --- Mutations -------------------------------------------------------

    def apply_stroke(
        self,
        p_from: tuple[int, int] | None,
        p_to: tuple[int, int],
        radius: int,
        value: int,
    ) -> None:
        """Draw a stroke segment into the mask.

        A thick line from ``p_from`` to ``p_to`` (thickness ``radius * 2``) plus
        a filled circle at ``p_to`` (radius ``radius``). ``value`` is ``255`` to
        paint, ``0`` to erase. A ``None`` ``p_from`` draws a single dot. Points
        outside the mask are clipped by OpenCV.
        """
        if p_from is None:
            p_from = p_to
        cv2.line(self._mask, p_from, p_to, value, radius * 2)
        cv2.circle(self._mask, p_to, radius, value, -1)

    def clear(self) -> None:
        """Zero the mask, recording the previous state for undo."""
        self._push_undo()
        self._redo.clear()
        self._mask[:] = 0

    def load_mask(self, mask: np.ndarray) -> None:
        """Replace the current mask with a preset mask.

        Pushes the current state to undo (so applying a preset is undoable) and
        clears the redo stack. The incoming ``mask`` must match the model's
        ``(H, W)``.

        :raises ValueError: if ``mask`` shape does not match the model.
        """
        if mask.shape != self._mask.shape:
            raise ValueError(
                f"Preset mask shape {mask.shape} does not match model "
                f"{self._mask.shape}."
            )
        self._push_undo()
        self._redo.clear()
        self._mask = mask.astype(np.uint8, copy=True)
