"""Batch queue dialog (D12): process many files, each with its own preset mask.

Combined with D11's mask presets, this unlocks the primary workflow — add N
files, Process All, walk away. The dialog owns the whole flow: file selection,
per-row resolution-keyed preset choice, sequential processing via
:class:`~ui.batch_worker.BatchWorker`, and a per-item status table.

Each row has its own preset dropdown filtered to that file's resolution, so a
single batch can mix resolutions (portrait + landscape) as long as each file
has a matching preset. Presets are auto-assigned when files are added, so the
common case (one resolution) needs zero manual work. Rows left on "(none)" are
marked "No preset" and never sent to the worker — a mask only aligns to the
frame it was painted for.

Processing is strictly sequential (one pipeline at a time); the constraint lives
in the worker, this module only drives it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import config
from core import media_probe, preset_manager
from core.engines.propainter import check_installation, check_vram
from core.job_runner import check_ffmpeg
from ui.batch_worker import BatchItem, BatchWorker

_FILE_FILTER = "Media (*.mp4 *.mov *.webm *.png *.jpg *.jpeg *.webp)"
_VRAM_WARN_MIB = 2560

# Status column text. Processing/Error are formatted per-item at runtime.
_STATUS_PENDING = "Pending"
_STATUS_DONE = "Done ✓"
_STATUS_NO_PRESET = "No preset"
_STATUS_CANCELLED = "Cancelled"

_COL_FILE = 0
_COL_RES = 1
_COL_PRESET = 2
_COL_STATUS = 3

# Sentinel label for the "no preset assigned" combo entry (userData = None).
_NONE_LABEL = "(none)"


class BatchDialog(QDialog):
    """File list + per-row preset combos + sequential processing with status."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Batch Process")
        self.setMinimumSize(680, 460)

        # Row-aligned metadata; the table is the source of truth for status text.
        self._entries: list[dict] = []  # {"path": str, "info": MediaInfo}
        self._paths: set[str] = set()  # abs paths, for duplicate rejection

        self._worker: BatchWorker | None = None
        self._worker_rows: list[int] = []  # worker index → table row
        self._worker_total = 0
        self._completed = 0
        self._current_fraction = 0.0
        self._close_after_finish = False

        self._build_ui()
        self._replan()

    # --- UI construction -------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Top row: file actions. Presets are chosen per-row in the table.
        top = QHBoxLayout()
        self._add_btn = QPushButton("Add Files...")
        self._add_btn.clicked.connect(self._on_add_files)
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.clicked.connect(self._on_remove)
        self._apply_all_btn = QPushButton("Apply Preset to All...")
        self._apply_all_btn.clicked.connect(self._on_apply_to_all)
        top.addWidget(self._add_btn)
        top.addWidget(self._remove_btn)
        top.addWidget(self._apply_all_btn)
        top.addStretch(1)
        layout.addLayout(top)

        # File table. Each row's Preset column holds a QComboBox (set in
        # _add_row) filtered to that file's resolution.
        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(
            ["File", "Resolution", "Preset", "Status"]
        )
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(_COL_FILE, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(
            _COL_RES, QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            _COL_PRESET, QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            _COL_STATUS, QHeaderView.ResizeMode.ResizeToContents
        )
        layout.addWidget(self._table)

        # Overall progress bar (0.1% granularity, hidden when idle).
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 1000)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.hide()
        layout.addWidget(self._progress_bar)

        # Log area.
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(200)
        self._log.setFixedHeight(96)
        layout.addWidget(self._log)

        # Bottom buttons.
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._process_btn = QPushButton("Process All")
        self._process_btn.clicked.connect(self._on_process_all)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._on_cancel)
        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.close)
        buttons.addWidget(self._process_btn)
        buttons.addWidget(self._cancel_btn)
        buttons.addWidget(self._close_btn)
        layout.addLayout(buttons)

    # --- Preset selection (per row) --------------------------------------

    def _make_preset_combo(self, info: media_probe.MediaInfo) -> QComboBox:
        """Build a preset combo filtered to ``info``'s resolution.

        Index 0 is always ``"(none)"`` (userData ``None``); each matching preset
        follows with its dict as userData. If any preset matches, the first is
        auto-selected so the common case needs no manual choice.
        """
        combo = QComboBox()
        combo.setMinimumWidth(200)
        combo.addItem(_NONE_LABEL, None)
        for preset in preset_manager.list_presets((info.width, info.height)):
            combo.addItem(preset["name"], preset)
        if combo.count() > 1:  # ≥1 match → auto-assign the first
            combo.setCurrentIndex(1)
        combo.currentIndexChanged.connect(self._replan)
        return combo

    def _preset_for_row(self, row: int) -> dict | None:
        """Return the preset dict selected in ``row``'s combo, or None."""
        combo = self._table.cellWidget(row, _COL_PRESET)
        if combo is None:
            return None
        return combo.currentData()

    def _on_apply_to_all(self) -> None:
        """Convenience: set every resolution-matching row to a chosen preset."""
        if self._worker is not None:
            return
        presets = preset_manager.list_presets()
        if not presets:
            QMessageBox.information(
                self,
                "No presets",
                "Save a mask preset first (Ctrl+S in the main window).",
            )
            return

        labels = [
            f"{p['name']} ({p['width']}×{p['height']})" for p in presets
        ]
        label, ok = QInputDialog.getItem(
            self, "Apply Preset to All", "Preset:", labels, 0, False
        )
        if not ok or not label:
            return
        chosen = presets[labels.index(label)]
        target = (chosen["width"], chosen["height"])

        for row in range(self._table.rowCount()):
            info = self._entries[row]["info"]
            if (info.width, info.height) != target:
                continue  # combo has no matching item; leave it untouched
            combo = self._table.cellWidget(row, _COL_PRESET)
            if combo is None:
                continue
            for i in range(combo.count()):
                data = combo.itemData(i)
                if data is not None and data["path"] == chosen["path"]:
                    combo.setCurrentIndex(i)
                    break
        self._replan()

    # --- File list -------------------------------------------------------

    def _on_add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add Files", "", _FILE_FILTER
        )
        if not paths:
            return

        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for path in paths:
                abs_path = os.path.abspath(os.path.expanduser(path))
                if abs_path in self._paths:
                    continue  # silently skip duplicates
                try:
                    info = media_probe.probe(abs_path)
                except ValueError as err:
                    self._log.appendPlainText(f"Skipped {os.path.basename(path)}: {err}")
                    continue
                self._add_row(info)
        finally:
            QGuiApplication.restoreOverrideCursor()

        self._replan()

    def _add_row(self, info: media_probe.MediaInfo) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._table.setItem(row, _COL_FILE, QTableWidgetItem(os.path.basename(info.path)))
        self._table.setItem(
            row, _COL_RES, QTableWidgetItem(f"{info.width}×{info.height}")
        )
        self._table.setCellWidget(row, _COL_PRESET, self._make_preset_combo(info))
        self._table.setItem(row, _COL_STATUS, QTableWidgetItem(_STATUS_PENDING))
        self._entries.append({"path": info.path, "info": info})
        self._paths.add(info.path)

    def _on_remove(self) -> None:
        if self._worker is not None:
            return  # disabled during processing, but guard anyway
        rows = sorted(
            {idx.row() for idx in self._table.selectedIndexes()}, reverse=True
        )
        for row in rows:
            self._paths.discard(self._entries[row]["path"])
            del self._entries[row]
            self._table.removeRow(row)
        self._replan()

    # --- Planning (per-row preset presence) ------------------------------

    def _replan(self) -> None:
        """Re-mark every idle row Pending or No-preset from its combo."""
        if self._worker is not None:
            return
        for row in range(self._table.rowCount()):
            if self._preset_for_row(row) is not None:
                self._set_status(row, _STATUS_PENDING)
            else:
                self._set_status(row, _STATUS_NO_PRESET)

    def _set_status(self, row: int, text: str) -> None:
        item = self._table.item(row, _COL_STATUS)
        if item is None:
            item = QTableWidgetItem()
            self._table.setItem(row, _COL_STATUS, item)
        item.setText(text)

    # --- Processing ------------------------------------------------------

    def _on_process_all(self) -> None:
        processable_rows = [
            row
            for row in range(self._table.rowCount())
            if self._preset_for_row(row) is not None
        ]
        if not processable_rows:
            QMessageBox.information(
                self,
                "No preset assigned",
                "No files have a preset assigned. Assign a preset to at least "
                "one file (or save a mask preset first with Ctrl+S in the main "
                "window).",
            )
            return

        settings = config.load()
        has_video = any(
            self._entries[row]["info"].media_type == "video"
            for row in processable_rows
        )
        if has_video and not self._video_preflight_ok(settings):
            return

        # Pre-compute output paths and build the worker's item list. Preset
        # masks are cached by path so a preset shared across rows is read once.
        from ui.main_window import build_output_path  # deferred: avoids cycle

        mask_cache: dict[Path, np.ndarray] = {}
        items: list[BatchItem] = []
        self._worker_rows = []
        for row in processable_rows:
            preset = self._preset_for_row(row)
            if preset["path"] not in mask_cache:
                try:
                    mask, _meta = preset_manager.load_preset(preset["path"])
                except (FileNotFoundError, ValueError, OSError) as err:
                    QMessageBox.warning(self, "Could not load preset", str(err))
                    return
                mask_cache[preset["path"]] = mask
            info = self._entries[row]["info"]
            ext = self._output_ext(info)
            output_path = build_output_path(info.path, settings, ext)
            items.append(
                BatchItem(
                    path=info.path,
                    info=info,
                    output_path=output_path,
                    mask=mask_cache[preset["path"]],
                )
            )
            self._worker_rows.append(row)
            self._set_status(row, _STATUS_PENDING)

        self._worker_total = len(items)
        self._completed = 0
        self._current_fraction = 0.0

        worker = BatchWorker(items, settings, parent=self)
        worker.item_started.connect(self._on_item_started)
        worker.item_progress.connect(self._on_item_progress)
        worker.item_finished.connect(self._on_item_finished)
        worker.item_error.connect(self._on_item_error)
        worker.log_message.connect(self._log.appendPlainText)
        worker.batch_finished.connect(self._on_batch_finished)
        self._worker = worker

        self._set_processing(True)
        self._log.appendPlainText(f"Processing {self._worker_total} file(s)...")
        worker.start()

    def _video_preflight_ok(self, settings: dict) -> bool:
        """Run the one-time video prerequisites (shared with single-file mode)."""
        if not check_ffmpeg():
            QMessageBox.critical(
                self,
                "ffmpeg not found",
                "ffmpeg is required for video processing but was not found on "
                "PATH. Install it with: sudo apt install ffmpeg",
            )
            return False

        propainter_path = str(Path(settings["propainter_path"]).expanduser())
        if not check_installation(propainter_path):
            QMessageBox.critical(
                self,
                "ProPainter not found",
                f"ProPainter was not found at:\n{propainter_path}\n\n"
                "Clone it with:\n"
                "git clone https://github.com/sczhou/ProPainter.git\n\n"
                "Then update the path in Settings if needed.",
            )
            return False

        free_vram = check_vram()
        if free_vram is not None and free_vram < _VRAM_WARN_MIB:
            answer = QMessageBox.warning(
                self,
                "Low VRAM",
                f"Only {free_vram} MiB of GPU memory is free "
                f"(recommended: {_VRAM_WARN_MIB}+ MiB).\n\n"
                "Close your browser and other GPU-heavy apps to free VRAM, "
                "or switch to the 'CPU only' preset in Settings.\n\n"
                "Continue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        return True

    @staticmethod
    def _output_ext(info: media_probe.MediaInfo) -> str:
        """Output extension per media type (jpg/jpeg → png, as in single-file)."""
        if info.media_type == "video":
            return ".mp4"
        input_ext = Path(info.path).suffix.lower()
        if input_ext in (".jpg", ".jpeg"):
            return ".png"
        return input_ext or ".png"

    # --- Worker signal handlers ------------------------------------------

    def _on_item_started(self, index: int) -> None:
        row = self._worker_rows[index]
        self._set_status(row, f"{index + 1}/{self._worker_total} 0%")

    def _on_item_progress(self, index: int, fraction: float, stage: str) -> None:
        row = self._worker_rows[index]
        pct = int(fraction * 100)
        self._set_status(row, f"{index + 1}/{self._worker_total} {pct}%")
        status_item = self._table.item(row, _COL_STATUS)
        if status_item is not None and stage:
            status_item.setToolTip(stage)
        self._current_fraction = fraction
        self._update_overall_progress()

    def _on_item_finished(self, index: int, output_path: str) -> None:
        row = self._worker_rows[index]
        self._set_status(row, _STATUS_DONE)
        self._log.appendPlainText(f"Saved: {output_path}")
        self._advance_completed()

    def _on_item_error(self, index: int, message: str) -> None:
        row = self._worker_rows[index]
        self._set_status(row, f"Error: {message[:80]}")
        self._log.appendPlainText(f"Error on {os.path.basename(self._entries[row]['path'])}: {message}")
        self._advance_completed()

    def _advance_completed(self) -> None:
        self._completed += 1
        self._current_fraction = 0.0
        self._update_overall_progress()

    def _update_overall_progress(self) -> None:
        if self._worker_total == 0:
            return
        overall = (self._completed + self._current_fraction) / self._worker_total
        self._progress_bar.setValue(int(overall * 1000))

    def _on_batch_finished(self, done: int, errors: int) -> None:
        # Any worker row not resolved to Done/Error was cancelled (current item
        # interrupted, or later items never reached).
        for row in self._worker_rows:
            item = self._table.item(row, _COL_STATUS)
            text = item.text() if item is not None else ""
            if text != _STATUS_DONE and not text.startswith("Error:"):
                self._set_status(row, _STATUS_CANCELLED)

        self._worker = None
        self._set_processing(False)
        self._log.appendPlainText(
            f"Batch finished: {done} done, {errors} error(s)."
        )

        if self._close_after_finish:
            self._close_after_finish = False
            self.close()

    # --- State toggling --------------------------------------------------

    def _set_processing(self, active: bool) -> None:
        self._add_btn.setEnabled(not active)
        self._remove_btn.setEnabled(not active)
        self._apply_all_btn.setEnabled(not active)
        for row in range(self._table.rowCount()):
            combo = self._table.cellWidget(row, _COL_PRESET)
            if combo is not None:
                combo.setEnabled(not active)
        self._process_btn.setEnabled(not active)
        self._cancel_btn.setText("Cancel")
        self._cancel_btn.setEnabled(True)
        if active:
            self._progress_bar.setValue(0)
            self._progress_bar.show()
        else:
            self._progress_bar.hide()

    # --- Cancel / close --------------------------------------------------

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._cancel_btn.setEnabled(False)
            self._cancel_btn.setText("Cancelling...")
        else:
            self.close()

    def closeEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._worker is not None:
            answer = QMessageBox.question(
                self,
                "Batch in progress",
                "Processing is in progress. Cancel and close?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            # Defer the actual close until the worker stops so its signals never
            # reach a destroyed dialog.
            self._close_after_finish = True
            self._worker.cancel()
            self._cancel_btn.setEnabled(False)
            self._cancel_btn.setText("Cancelling...")
            event.ignore()
            return
        event.accept()
