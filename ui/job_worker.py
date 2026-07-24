"""QThread wrappers around the Qt-free removal pipelines.

Run :func:`core.job_runner.run_video_pipeline` / ``run_photo_pipeline`` in a
background thread so the UI thread never blocks (conventions.md). Progress/log
callbacks from the core functions are translated into Qt signals, which deliver
thread-safely to slots in the main window. Cancellation is a
:class:`threading.Event` the UI thread sets via ``cancel()``.

Both workers expose the same signal set so :class:`~ui.main_window.MainWindow`
can wire them identically regardless of media type.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QThread, Signal

from core.engines.base import BaseEngine, CancelledError
from core.job_runner import run_photo_pipeline, run_video_pipeline


class VideoJobWorker(QThread):
    """Runs the video pipeline in a background thread."""

    progress_updated = Signal(float)  # 0.0–1.0
    log_message = Signal(str)  # human-readable log line
    finished_ok = Signal(str)  # output_path on success
    finished_error = Signal(str)  # human-readable error message on failure

    def __init__(
        self,
        input_path: str,
        mask: np.ndarray,
        output_path: str,
        engine: BaseEngine,
        propainter_path: str,
        vram_preset: dict[str, Any],
        feather_px: int = 12,
        propainter_python: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._input_path = input_path
        self._mask = mask.copy()  # snapshot — mask might change in UI thread
        self._output_path = output_path
        self._engine = engine
        self._propainter_path = propainter_path
        self._propainter_python = propainter_python
        self._vram_preset = vram_preset
        self._feather_px = feather_px
        self._cancel_event = threading.Event()

    def run(self) -> None:
        try:
            result = run_video_pipeline(
                self._input_path,
                self._mask,
                self._output_path,
                self._engine,
                self._propainter_path,
                self._vram_preset,
                self._feather_px,
                self._propainter_python,
                progress_cb=self.progress_updated.emit,
                log_cb=self.log_message.emit,
                cancel_event=self._cancel_event,
            )
            self.finished_ok.emit(result)
        except CancelledError:
            self.log_message.emit("Processing cancelled.")
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            self.finished_error.emit(str(exc))

    def cancel(self) -> None:
        """Request cancellation. Thread-safe (called from the UI thread)."""
        self._cancel_event.set()


class PhotoJobWorker(QThread):
    """Runs the photo pipeline in a background thread."""

    progress_updated = Signal(float)  # 0.0–1.0
    log_message = Signal(str)  # human-readable log line
    finished_ok = Signal(str)  # output_path on success
    finished_error = Signal(str)  # human-readable error message on failure

    def __init__(
        self,
        input_path: str,
        mask: np.ndarray,
        output_path: str,
        engine: BaseEngine,
        feather_px: int = 12,
        max_crop: int = 320,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._input_path = input_path
        self._mask = mask.copy()  # snapshot — mask might change in UI thread
        self._output_path = output_path
        self._engine = engine
        self._feather_px = feather_px
        self._max_crop = max_crop
        self._cancel_event = threading.Event()

    def run(self) -> None:
        try:
            result = run_photo_pipeline(
                self._input_path,
                self._mask,
                self._output_path,
                self._engine,
                self._feather_px,
                self._max_crop,
                progress_cb=self.progress_updated.emit,
                log_cb=self.log_message.emit,
                cancel_event=self._cancel_event,
            )
            self.finished_ok.emit(result)
        except CancelledError:
            self.log_message.emit("Processing cancelled.")
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            self.finished_error.emit(str(exc))

    def cancel(self) -> None:
        """Request cancellation. Thread-safe (called from the UI thread)."""
        self._cancel_event.set()


# Backward-compat alias: JobWorker was the video worker before photos arrived
# (C10). Kept so any external reference keeps resolving.
JobWorker = VideoJobWorker
