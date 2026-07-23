"""Shared interface for all inpainting engines (ProPainter, LaMa, OpenCV).

Every engine — video or photo — implements :class:`BaseEngine` so the JobRunner
can drive them uniformly via ``process()``. This module is Qt-free (it lives in
``core/``); engines depend only on stdlib, numpy, and cv2.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np


class CancelledError(Exception):
    """Raised by an engine when its ``cancel_event`` is set during processing.

    A synchronous analogue of ``asyncio.CancelledError`` (which is async-only);
    engines run in QThread workers and signal cancellation between threads with
    a plain :class:`threading.Event`.
    """


class BaseEngine(ABC):
    """Abstract interface for inpainting engines.

    Every engine — video or photo — implements this contract so the JobRunner
    can drive them uniformly.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable engine name for UI display and logs."""
        ...

    @abstractmethod
    def process(
        self,
        media_path: str,
        mask: np.ndarray,
        options: dict[str, Any],
        progress_cb: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Run inpainting and return the path to the result file.

        Args:
            media_path: Path to the input media (cropped video or photo).
            mask: uint8 (H, W) mask, 255 = pixels to remove.
            options: Engine-specific options (VRAM preset values, paths, etc.).
            progress_cb: Called with a float in [0.0, 1.0] as work progresses.
                         None means the caller doesn't need progress updates.
            cancel_event: When set, the engine should abort as soon as possible
                          and raise CancelledError.

        Returns:
            Path to the inpainted result file.

        Raises:
            CancelledError: If cancel_event was set during processing.
            RuntimeError: If the engine fails (with a human-readable message).
            FileNotFoundError: If a required external tool is missing.
        """
        ...
