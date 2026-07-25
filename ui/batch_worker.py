"""Sequential batch processing in a background thread (D12).

:class:`BatchWorker` runs a list of pre-planned :class:`BatchItem`s one at a
time, reusing the Qt-free pipelines in :mod:`core.job_runner` unchanged. Files
are processed strictly sequentially — GPU VRAM cannot host two ProPainter runs
at once, and even the photo engines avoid memory spikes this way (L6).

One :class:`threading.Event` is shared across the whole batch: cancelling stops
the current pipeline (which raises :class:`CancelledError`) and the loop breaks,
leaving the remaining items untouched. Per-item outcomes are reported as Qt
signals so the dialog can update each row independently; an error on one item is
logged and the batch continues with the next.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

import config
from core.engines.base import CancelledError
from core.engines.propainter import ProPainterEngine
from core.job_runner import (
    run_photo_pipeline,
    run_video_pipeline,
    select_photo_engine,
)
from core.media_probe import MediaInfo


@dataclass
class BatchItem:
    """One planned unit of batch work.

    ``output_path`` is pre-computed by the dialog (before processing starts) so
    the collision-avoidance naming is stable and visible up front. ``mask`` is
    the item's own preset mask at full media resolution — each item may use a
    different preset, so the mask travels with the item rather than the worker.
    ``status`` is advisory bookkeeping; the dialog table is the source of truth
    for the UI.
    """

    path: str
    info: MediaInfo
    output_path: str
    mask: np.ndarray
    status: str = "Pending"


class BatchWorker(QThread):
    """Processes a list of :class:`BatchItem`s sequentially."""

    item_started = Signal(int)  # index in items list
    item_progress = Signal(int, float, str)  # index, 0.0–1.0, stage description
    item_finished = Signal(int, str)  # index, output_path
    item_error = Signal(int, str)  # index, error message
    item_skipped = Signal(int, str)  # index, reason
    batch_finished = Signal(int, int)  # total_done, total_errors
    log_message = Signal(str)  # pipeline log line

    def __init__(
        self,
        items: list[BatchItem],
        settings: dict,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._items = items
        self._settings = settings
        self._cancel_event = threading.Event()

    # --- Thread body -----------------------------------------------------

    def run(self) -> None:
        done = 0
        errors = 0
        for i, item in enumerate(self._items):
            if self._cancel_event.is_set():
                break
            self.item_started.emit(i)
            try:
                if item.info.media_type == "video":
                    self._process_video(i, item)
                else:
                    self._process_photo(i, item)
                done += 1
                item.status = "Done"
                self.item_finished.emit(i, item.output_path)
            except CancelledError:
                break
            except Exception as exc:  # noqa: BLE001 - surface any failure per item
                errors += 1
                item.status = "Error"
                self.item_error.emit(i, str(exc))
        self.batch_finished.emit(done, errors)

    def cancel(self) -> None:
        """Request cancellation. Thread-safe (called from the UI thread)."""
        self._cancel_event.set()

    # --- Per-item pipelines ----------------------------------------------

    def _process_video(self, index: int, item: BatchItem) -> None:
        """Run the video pipeline for one item, emitting index-aware progress."""
        preset_key = self._settings.get("vram_preset", "4gb_safe")
        vram_preset = config.VRAM_PRESETS.get(
            preset_key, config.VRAM_PRESETS["4gb_safe"]
        )
        propainter_path = str(Path(self._settings["propainter_path"]).expanduser())
        propainter_python = self._settings.get("propainter_python", "")
        feather_px = self._settings.get("feather_px", 12)

        run_video_pipeline(
            item.path,
            item.mask,
            item.output_path,
            ProPainterEngine(),
            propainter_path,
            vram_preset,
            feather_px,
            propainter_python,
            progress_cb=self._make_progress_cb(index),
            log_cb=self._make_log_cb(index),
            cancel_event=self._cancel_event,
        )

    def _process_photo(self, index: int, item: BatchItem) -> None:
        """Run the photo pipeline for one item, emitting index-aware progress."""
        feather_px = self._settings.get("feather_px", 12)
        run_photo_pipeline(
            item.path,
            item.mask,
            item.output_path,
            select_photo_engine(),
            feather_px,
            progress_cb=self._make_progress_cb(index),
            log_cb=self._make_log_cb(index),
            cancel_event=self._cancel_event,
        )

    # --- Callback factories ----------------------------------------------

    def _make_log_cb(self, index: int):
        """Log callback that mirrors the pipeline's latest stage into progress.

        The pipeline reports progress as a bare fraction; its log lines carry the
        human-readable stage ("Compositing...", "Muxing audio..."). We keep the
        latest line so :meth:`_make_progress_cb` can pair a stage label with each
        fraction. Both callbacks run inline on this thread, so the shared holder
        needs no locking.
        """
        holder = self._stage_holder(index)

        def on_log(message: str) -> None:
            holder["stage"] = message
            self.log_message.emit(message)

        return on_log

    def _make_progress_cb(self, index: int):
        holder = self._stage_holder(index)

        def on_progress(fraction: float) -> None:
            self.item_progress.emit(index, fraction, holder["stage"])

        return on_progress

    def _stage_holder(self, index: int) -> dict:
        """Return a per-item mutable dict shared by the log/progress callbacks."""
        if not hasattr(self, "_stages"):
            self._stages: dict[int, dict] = {}
        return self._stages.setdefault(index, {"stage": "Starting"})
