"""Batch queue dialog (D12): process many files with one preset mask.

Combined with D11's mask presets, this unlocks the primary workflow — add N
files, pick a preset, Process All, walk away. The dialog owns the whole flow:
file selection, resolution-keyed preset choice, sequential processing via
:class:`~ui.batch_worker.BatchWorker`, and a per-item status table.

Processing is strictly sequential (one pipeline at a time); the constraint lives
in the worker, this module only drives it. Files whose resolution does not match
the selected preset are marked Skipped and never sent to the worker — a mask
only aligns to the frame it was painted for.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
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
_STATUS_SKIPPED = "Skipped (resolution mismatch)"
_STATUS_CANCELLED = "Cancelled"

_COL_FILE = 0
_COL_RES = 1
_COL_STATUS = 2


class BatchDialog(QDialog):
    """File list + preset selector + sequential processing with per-item status."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Batch Process")
        self.setMinimumSize(620, 460)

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
        self._reload_presets()
        self._replan()

    # --- UI construction -------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Top row: file actions on the left, preset selector on the right.
        top = QHBoxLayout()
        self._add_btn = QPushButton("Add Files...")
        self._add_btn.clicked.connect(self._on_add_files)
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.clicked.connect(self._on_remove)
        top.addWidget(self._add_btn)
        top.addWidget(self._remove_btn)
        top.addStretch(1)
        top.addWidget(QLabel("Preset:"))
        self._preset_combo = QComboBox()
        self._preset_combo.setMinimumWidth(220)
        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        top.addWidget(self._preset_combo)
        layout.addLayout(top)

        # File table.
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["File", "Resolution", "Status"])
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

    # --- Preset selection ------------------------------------------------

    def _reload_presets(self) -> None:
        """Populate the combo from all presets (all resolutions)."""
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        for preset in preset_manager.list_presets():
            label = f"{preset['name']} ({preset['width']}×{preset['height']})"
            self._preset_combo.addItem(label, preset)
        self._preset_combo.blockSignals(False)

    def _selected_preset(self) -> dict | None:
        """Return the selected preset dict, or None if there are none."""
        if self._preset_combo.count() == 0:
            return None
        return self._preset_combo.currentData()

    def _on_preset_changed(self, _index: int) -> None:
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

    # --- Planning (resolution matching) ----------------------------------

    def _replan(self) -> None:
        """Re-mark every idle row as Pending or Skipped against the preset."""
        if self._worker is not None:
            return
        preset = self._selected_preset()
        target = None if preset is None else (preset["width"], preset["height"])
        for row, entry in enumerate(self._entries):
            info = entry["info"]
            if target is not None and (info.width, info.height) != target:
                self._set_status(row, _STATUS_SKIPPED)
            else:
                self._set_status(row, _STATUS_PENDING)

    def _set_status(self, row: int, text: str) -> None:
        item = self._table.item(row, _COL_STATUS)
        if item is None:
            item = QTableWidgetItem()
            self._table.setItem(row, _COL_STATUS, item)
        item.setText(text)

    # --- Processing ------------------------------------------------------

    def _on_process_all(self) -> None:
        preset = self._selected_preset()
        if preset is None:
            QMessageBox.information(
                self,
                "No presets",
                "Save a mask preset first (Ctrl+S in the main window).",
            )
            return

        target = (preset["width"], preset["height"])
        pending_rows = [
            row
            for row, entry in enumerate(self._entries)
            if (entry["info"].width, entry["info"].height) == target
        ]
        if not pending_rows:
            QMessageBox.information(
                self,
                "Nothing to process",
                f"No files match the preset resolution "
                f"({target[0]}×{target[1]}). Add matching files or pick "
                "another preset.",
            )
            return

        # Load the preset mask up front so a bad preset fails before any work.
        try:
            mask, _meta = preset_manager.load_preset(preset["path"])
        except (FileNotFoundError, ValueError, OSError) as err:
            QMessageBox.warning(self, "Could not load preset", str(err))
            return

        settings = config.load()
        has_video = any(
            self._entries[row]["info"].media_type == "video" for row in pending_rows
        )
        if has_video and not self._video_preflight_ok(settings):
            return

        # Pre-compute output paths and build the worker's item list.
        from ui.main_window import build_output_path  # deferred: avoids cycle

        items: list[BatchItem] = []
        self._worker_rows = []
        for row in pending_rows:
            info = self._entries[row]["info"]
            ext = self._output_ext(info)
            output_path = build_output_path(info.path, settings, ext)
            items.append(BatchItem(path=info.path, info=info, output_path=output_path))
            self._worker_rows.append(row)
            self._set_status(row, _STATUS_PENDING)

        self._worker_total = len(items)
        self._completed = 0
        self._current_fraction = 0.0

        worker = BatchWorker(items, mask, settings, parent=self)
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
        self._preset_combo.setEnabled(not active)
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
