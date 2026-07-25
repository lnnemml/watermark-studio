"""Main application window for Watermark Studio.

This is the only Qt-importing layer per project convention. The central widget
is a QStackedWidget with two pages: the DropZone (shown when no media is loaded)
and the MaskCanvas (shown once a file is dropped).

A canvas toolbar sits above the stack with the tool-mode buttons
(Navigate / Paint / Erase, L12) and a Mean Frame toggle. Video preview defaults
to the first frame — clear and orienting — with the mean frame available on
demand (computed lazily, cached) for checking watermark alignment.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
)
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import config
from core import preset_manager
from core.engines.opencv_inpaint import OpenCVInpaintEngine
from core.engines.propainter import ProPainterEngine, check_installation, check_vram
from core.frame_extractor import FrameExtractor
from core.job_runner import check_ffmpeg, select_photo_engine
from core.mean_frame import compute_mean_frame
from core.media_probe import MediaInfo, probe
from ui.drop_zone import _SUPPORTED_EXTENSIONS, DropZone
from ui.job_worker import PhotoJobWorker, VideoJobWorker
from ui.mask_canvas import (
    TOOL_ERASE,
    TOOL_NAVIGATE,
    TOOL_PAINT,
    MaskCanvas,
)

_PAGE_DROP = 0
_PAGE_PREVIEW = 1


class MainWindow(QMainWindow):
    """Top-level window: drop target → mask canvas, with a status readout."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Watermark Studio")
        self.setMinimumSize(900, 600)
        # Accept drops on the whole window so a new file can be loaded even once
        # the MaskCanvas page is showing (D14 — fixes single-file-per-session).
        self.setAcceptDrops(True)

        self._current_info: MediaInfo | None = None
        self._first_frame = None  # base preview image (photo, or video frame 0)
        self._mean_frame = None  # lazy per-video cache for the mean-frame toggle

        # D13: random-access reader for timeline scrubbing (video only) and the
        # last result path for the Compare action.
        self._frame_extractor: FrameExtractor | None = None
        self._last_result_path: str | None = None

        self._drop_zone = DropZone()
        self._drop_zone.file_dropped.connect(self._on_file_dropped)

        self._mask_canvas = MaskCanvas()
        self._mask_canvas.brush_size_changed.connect(self._on_brush_size_changed)
        self._mask_canvas.tool_changed.connect(self._on_tool_changed)

        self._batch_dialog: QDialog | None = None
        self._build_menu_bar()
        self._build_toolbar()

        self._stack = QStackedWidget()
        self._stack.addWidget(self._drop_zone)  # index 0
        self._stack.addWidget(self._mask_canvas)  # index 1

        # Central widget: canvas stack above a timeline row (video scrubbing).
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.addWidget(self._stack, stretch=1)

        self._timeline_widget = QWidget()
        tl_layout = QHBoxLayout(self._timeline_widget)
        tl_layout.setContentsMargins(8, 2, 8, 2)
        self._timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self._timeline_slider.valueChanged.connect(self._on_timeline_changed)
        self._timeline_label = QLabel("Frame 0 / 0")
        tl_layout.addWidget(self._timeline_slider, stretch=1)
        tl_layout.addWidget(self._timeline_label)
        self._timeline_widget.hide()  # shown for video only
        central_layout.addWidget(self._timeline_widget)

        self.setCentralWidget(central)

        # Debounced scrub: dragging the slider only decodes a frame once motion
        # settles, so long videos stay responsive.
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(80)
        self._scrub_timer.timeout.connect(self._on_scrub_timeout)

        self._worker: VideoJobWorker | PhotoJobWorker | None = None
        self._media_noun = "video"  # updated per job for success/error messages
        self._build_job_ui()

        self.statusBar().showMessage("Drop a video or photo to begin.")

    # --- Job progress UI -------------------------------------------------

    def _build_job_ui(self) -> None:
        """Progress bar + cancel button in the status bar, and a log dock.

        All idle-hidden; :meth:`_set_processing` shows and hides them. The
        Process button that starts a job arrives in B8 and calls
        :meth:`_start_worker`.
        """
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 1000)  # 0.1% granularity
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFixedWidth(200)
        self._progress_bar.hide()
        self.statusBar().addPermanentWidget(self._progress_bar)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.hide()
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        self.statusBar().addPermanentWidget(self._cancel_btn)

        self._log_text = QPlainTextEdit()
        self._log_text.setReadOnly(True)
        self._log_text.setMaximumBlockCount(500)  # prevent unbounded growth
        log_dock = QDockWidget("Log", self)
        log_dock.setWidget(self._log_text)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, log_dock)
        log_dock.hide()
        self._log_dock = log_dock

    # --- Menu bar --------------------------------------------------------

    def _build_menu_bar(self) -> None:
        """File menu: Open · Batch Process · Settings · Quit.

        Batch Process and Settings are always enabled (they don't need a loaded
        file); Open works at any time to load or replace the current media.
        """
        file_menu = self.menuBar().addMenu("&File")

        self._open_action = QAction("&Open...", self)
        self._open_action.setShortcut("Ctrl+O")
        self._open_action.setToolTip("Open a video or photo file")
        self._open_action.triggered.connect(self._on_open_file)
        file_menu.addAction(self._open_action)
        file_menu.addSeparator()

        self._batch_action = QAction("&Batch Process...", self)
        self._batch_action.setShortcut("Ctrl+B")
        self._batch_action.setToolTip("Process multiple files with a preset mask")
        self._batch_action.triggered.connect(self._on_batch_process)
        file_menu.addAction(self._batch_action)
        file_menu.addSeparator()

        self._settings_action = QAction("&Settings...", self)
        self._settings_action.setToolTip("Edit paths, VRAM preset, and output naming")
        self._settings_action.triggered.connect(self._on_settings)
        file_menu.addAction(self._settings_action)
        file_menu.addSeparator()

        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _on_open_file(self) -> None:
        """Prompt for a media file and load it (works at any time)."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open media file",
            "",
            "Media files (*.mp4 *.mov *.webm *.png *.jpg *.jpeg *.webp)",
        )
        if path:
            self._on_file_dropped(os.path.abspath(path))

    def _on_settings(self) -> None:
        """Open the modal Settings dialog; changes take effect on next Process."""
        from ui.settings_dialog import SettingsDialog  # deferred: avoids cycle

        SettingsDialog(self).exec()

    def _on_batch_process(self) -> None:
        """Open the modeless batch dialog (reusing an existing one if open)."""
        from ui.batch_dialog import BatchDialog  # deferred: avoids import cycle

        if self._batch_dialog is not None and self._batch_dialog.isVisible():
            self._batch_dialog.raise_()
            self._batch_dialog.activateWindow()
            return
        self._batch_dialog = BatchDialog(self)
        self._batch_dialog.show()

    # --- Toolbar ---------------------------------------------------------

    def _build_toolbar(self) -> None:
        """One canvas-control strip: tool modes + the mean-frame toggle."""
        toolbar = self.addToolBar("Canvas")
        toolbar.setMovable(False)
        self._toolbar = toolbar

        # Mutually-exclusive tool modes (L12). Shortcuts mirror Photoshop.
        self._tool_group = QActionGroup(self)
        self._tool_group.setExclusive(True)
        self._navigate_action = self._add_tool_action("Navigate", "V", TOOL_NAVIGATE)
        self._paint_action = self._add_tool_action("Paint", "B", TOOL_PAINT)
        self._erase_action = self._add_tool_action("Erase", "E", TOOL_ERASE)
        self._navigate_action.setChecked(True)

        toolbar.addSeparator()

        self._mean_frame_action = QAction("Mean Frame", self)
        self._mean_frame_action.setCheckable(True)
        self._mean_frame_action.setShortcut("M")
        self._mean_frame_action.setToolTip(
            "Show the averaged frame to check watermark alignment (video only)"
        )
        self._mean_frame_action.toggled.connect(self._on_mean_frame_toggled)
        toolbar.addAction(self._mean_frame_action)

        toolbar.addSeparator()

        # Mask presets (D11): save the current mask, apply a resolution-matched
        # one, or open the housekeeping dialog. Live in the toolbar so they are
        # disabled together with it (no media / during processing).
        self._save_preset_action = QAction("Save Preset", self)
        self._save_preset_action.setShortcut("Ctrl+S")
        self._save_preset_action.setToolTip(
            "Save the painted mask as a reusable preset for this resolution "
            "(Ctrl+S)"
        )
        self._save_preset_action.triggered.connect(self._on_save_preset)
        toolbar.addAction(self._save_preset_action)

        self._load_preset_action = QAction("Load Preset", self)
        self._load_preset_action.setShortcut("Ctrl+L")
        self._load_preset_action.setToolTip(
            "Apply a saved mask preset matching this media's resolution (Ctrl+L)"
        )
        self._load_preset_action.triggered.connect(self._on_load_preset)
        toolbar.addAction(self._load_preset_action)

        self._manage_presets_action = QAction("Manage Presets...", self)
        self._manage_presets_action.setToolTip(
            "View and delete saved mask presets (all resolutions)"
        )
        self._manage_presets_action.triggered.connect(self._on_manage_presets)
        toolbar.addAction(self._manage_presets_action)

        toolbar.addSeparator()

        self._process_action = QAction("Process", self)
        self._process_action.setShortcut("Ctrl+Return")
        self._process_action.setToolTip(
            "Remove the masked area from the video or photo (Ctrl+Enter)"
        )
        self._process_action.triggered.connect(self._on_process)
        self._process_action.setEnabled(False)  # needs media + mask
        toolbar.addAction(self._process_action)

        toolbar.addSeparator()

        self._compare_action = QAction("Compare", self)
        self._compare_action.setShortcut("Ctrl+D")
        self._compare_action.setToolTip("Compare source and result side by side")
        self._compare_action.triggered.connect(self._on_compare)
        self._compare_action.setEnabled(False)  # enabled after processing
        toolbar.addAction(self._compare_action)

        toolbar.setEnabled(False)  # nothing to control until a file loads

    def _add_tool_action(self, label: str, shortcut: str, mode: str) -> QAction:
        action = QAction(label, self)
        action.setCheckable(True)
        action.setShortcut(shortcut)
        action.triggered.connect(lambda _checked, m=mode: self._mask_canvas.set_tool(m))
        self._tool_group.addAction(action)
        self._toolbar.addAction(action)
        return action

    def _tool_action(self, mode: str) -> QAction:
        return {
            TOOL_NAVIGATE: self._navigate_action,
            TOOL_PAINT: self._paint_action,
            TOOL_ERASE: self._erase_action,
        }[mode]

    # --- Drag & drop (window-wide, so it works over the canvas too) ------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._first_supported_path(event) is not None:
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        path = self._first_supported_path(event)
        if path is not None:
            event.acceptProposedAction()
            self._on_file_dropped(path)
        else:
            super().dropEvent(event)

    @staticmethod
    def _first_supported_path(event) -> str | None:  # noqa: ANN001 - Qt event
        """Return the first dropped local file with a supported extension."""
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            local = url.toLocalFile()
            if os.path.splitext(local)[1].lower() in _SUPPORTED_EXTENSIONS:
                return os.path.abspath(local)
        return None

    # --- File handling ---------------------------------------------------

    def _on_file_dropped(self, path: str) -> None:
        """Probe the file, build its first-frame preview, and show the canvas.

        Re-entrant: loading a second file resets the mask, mean-frame cache,
        frame extractor, and Compare state (D14 — the app is no longer
        single-file-per-session).
        """
        if self._worker is not None:
            QMessageBox.information(
                self,
                "Processing in progress",
                "Wait for the current job to finish before opening another file.",
            )
            return
        try:
            info = probe(path)
        except ValueError as err:
            QMessageBox.warning(self, "Cannot open file", str(err))
            return

        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            image = self._build_preview(info)
        except ValueError as err:
            QMessageBox.warning(self, "Cannot open file", str(err))
            return
        finally:
            QGuiApplication.restoreOverrideCursor()

        self._current_info = info
        self._first_frame = image
        self._mean_frame = None  # recomputed lazily for this file
        is_video = info.media_type == "video"

        # Reset the toggle without triggering a preview swap; photos have no
        # mean frame, so disable it for them.
        self._mean_frame_action.blockSignals(True)
        self._mean_frame_action.setChecked(False)
        self._mean_frame_action.blockSignals(False)
        self._mean_frame_action.setEnabled(is_video)

        # Timeline scrubbing (video only): open a random-access reader and size
        # the slider to the frame count. Photos get no timeline.
        if self._frame_extractor is not None:
            self._frame_extractor.close()
            self._frame_extractor = None
        if is_video:
            try:
                self._frame_extractor = FrameExtractor(info.path)
            except ValueError:
                self._frame_extractor = None
            total = info.frame_count or 1
            self._timeline_slider.blockSignals(True)
            self._timeline_slider.setRange(0, max(0, total - 1))
            self._timeline_slider.setValue(0)
            self._timeline_slider.blockSignals(False)
            self._timeline_label.setText(f"Frame 0 / {info.frame_count or 0}")
            self._timeline_widget.setVisible(self._frame_extractor is not None)
        else:
            self._timeline_widget.hide()

        # A fresh file has no result yet — reset the Compare action.
        self._last_result_path = None
        self._compare_action.setEnabled(False)

        self._mask_canvas.set_media(image)  # resets the tool to Navigate
        self._toolbar.setEnabled(True)
        self._process_action.setEnabled(True)
        self._stack.setCurrentIndex(_PAGE_PREVIEW)
        self._update_status()

    def _on_mean_frame_toggled(self, checked: bool) -> None:
        """Swap the canvas background to the mean frame (or back), keeping the mask.

        The mean frame and the timeline are two views of the same video; the
        toggle only picks which is shown. Untoggling restores the frame at the
        current slider position (not frame 0), so the scrub location persists.
        """
        if self._current_info is None or self._current_info.media_type != "video":
            return
        if checked:
            if self._mean_frame is None:
                QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    self._mean_frame = compute_mean_frame(self._current_info.path)
                except ValueError as err:
                    self._mean_frame_action.setChecked(False)
                    QMessageBox.warning(self, "Cannot build mean frame", str(err))
                    return
                finally:
                    QGuiApplication.restoreOverrideCursor()
            self._mask_canvas.set_preview(self._mean_frame)
        elif self._frame_extractor is not None:
            frame = self._frame_extractor.get_frame(self._timeline_slider.value())
            self._mask_canvas.set_preview(frame)
        elif self._first_frame is not None:
            self._mask_canvas.set_preview(self._first_frame)

    # --- Timeline scrubbing (D13) ----------------------------------------

    def _on_timeline_changed(self, value: int) -> None:
        """Update the frame label and (unless Mean Frame is on) debounce a scrub."""
        info = self._current_info
        total = info.frame_count if info is not None else 0
        fps = info.fps if info is not None else None
        seconds = value / fps if fps and fps > 0 else 0.0
        self._timeline_label.setText(
            f"Frame {value} / {total or 0}  ·  {seconds:.1f}s"
        )
        # Mean Frame overrides the scrub display — only update the label then.
        if not self._mean_frame_action.isChecked():
            self._scrub_timer.start()

    def _on_scrub_timeout(self) -> None:
        """Show the frame at the current slider position (mask untouched)."""
        if self._frame_extractor is None:
            return
        frame = self._frame_extractor.get_frame(self._timeline_slider.value())
        self._mask_canvas.set_preview(frame)

    def _on_tool_changed(self, mode: str) -> None:
        """Keep the toolbar in sync with keyboard-driven tool switches."""
        action = self._tool_action(mode)
        if not action.isChecked():
            action.setChecked(True)
        self._update_status()

    def _on_brush_size_changed(self, size: int) -> None:
        self._update_status()

    # --- Mask presets (D11) ----------------------------------------------

    def _on_save_preset(self) -> None:
        """Save the current mask as a resolution-keyed preset (Ctrl+S)."""
        if self._current_info is None:
            return
        mask = self._mask_canvas.get_mask()
        if mask is None or not mask.any():
            QMessageBox.warning(
                self,
                "Empty mask",
                "Paint the area you want to remove before saving a preset.",
            )
            return

        width, height = self._current_info.width, self._current_info.height
        suggestion = f"{width}×{height} preset"
        name, ok = QInputDialog.getText(
            self, "Save Preset", "Preset name:", text=suggestion
        )
        if not ok or not name.strip():
            return

        try:
            preset_manager.save_preset(name.strip(), mask, width, height)
        except (ValueError, OSError) as err:
            QMessageBox.warning(self, "Could not save preset", str(err))
            return
        self.statusBar().showMessage(f"Preset '{name.strip()}' saved.", 5000)

    def _on_load_preset(self) -> None:
        """Apply a preset matching the current media's resolution (Ctrl+L)."""
        if self._current_info is None:
            return
        width, height = self._current_info.width, self._current_info.height

        try:
            presets = preset_manager.list_presets((width, height))
        except OSError as err:
            QMessageBox.warning(self, "Could not list presets", str(err))
            return

        if not presets:
            QMessageBox.information(
                self,
                "No presets",
                f"No presets for this resolution ({width}×{height}). "
                "Paint a mask and save it with Ctrl+S.",
            )
            return

        names = [p["name"] for p in presets]
        name, ok = QInputDialog.getItem(
            self, "Load Preset", "Apply preset:", names, 0, editable=False
        )
        if not ok:
            return
        chosen = presets[names.index(name)]

        try:
            mask, _meta = preset_manager.load_preset(chosen["path"])
            self._mask_canvas.apply_preset_mask(mask)
        except (FileNotFoundError, ValueError, OSError) as err:
            QMessageBox.warning(self, "Could not load preset", str(err))
            return
        self.statusBar().showMessage(f"Preset '{name}' applied.", 5000)

    def _on_manage_presets(self) -> None:
        """Open a minimal dialog to review and delete presets (all resolutions)."""
        dialog = _ManagePresetsDialog(self)
        dialog.exec()

    # --- Job worker wiring -----------------------------------------------

    def _on_process(self) -> None:
        """Validate the mask, then dispatch to the video or photo pipeline."""
        if self._current_info is None:
            return

        mask = self._mask_canvas.get_mask()
        if mask is None or not mask.any():
            QMessageBox.warning(
                self,
                "Empty mask",
                "Paint the area you want to remove before processing. "
                "Use the Paint tool (B) and brush over the watermark.",
            )
            return

        # Settings are read now (not at init) so path/preset changes take effect
        # without a restart.
        settings = config.load()
        if self._current_info.media_type == "video":
            self._start_video_job(mask, settings)
        else:
            self._start_photo_job(mask, settings)

    def _start_video_job(self, mask, settings: dict) -> None:
        """Validate the video prerequisites and launch a VideoJobWorker."""
        # ffmpeg must be available.
        if not check_ffmpeg():
            QMessageBox.critical(
                self,
                "ffmpeg not found",
                "ffmpeg is required for video processing but was not found on "
                "PATH. Install it with: sudo apt install ffmpeg",
            )
            return

        # ProPainter must be installed.
        propainter_path = str(Path(settings["propainter_path"]).expanduser())
        propainter_python = settings.get("propainter_python", "")
        if not check_installation(propainter_path):
            QMessageBox.critical(
                self,
                "ProPainter not found",
                f"ProPainter was not found at:\n{propainter_path}\n\n"
                "Clone it with:\n"
                "git clone https://github.com/sczhou/ProPainter.git\n\n"
                "Then update the path in Settings if needed.",
            )
            return

        # VRAM preflight — a non-blocking warning (L6); the user decides.
        free_vram = check_vram()
        if free_vram is not None and free_vram < 2560:
            answer = QMessageBox.warning(
                self,
                "Low VRAM",
                f"Only {free_vram} MiB of GPU memory is free "
                f"(recommended: 2560+ MiB).\n\n"
                "Close your browser and other GPU-heavy apps to free VRAM, "
                "or switch to the 'CPU only' preset in Settings.\n\n"
                "Continue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        output_path = self._build_output_path(settings, ".mp4")
        preset_key = settings.get("vram_preset", "4gb_safe")
        vram_preset = config.VRAM_PRESETS.get(
            preset_key, config.VRAM_PRESETS["4gb_safe"]
        )
        feather_px = settings.get("feather_px", 12)

        self._media_noun = "video"
        worker = VideoJobWorker(
            input_path=self._current_info.path,
            mask=mask,
            output_path=output_path,
            engine=ProPainterEngine(),
            propainter_path=propainter_path,
            propainter_python=propainter_python,
            vram_preset=vram_preset,
            feather_px=feather_px,
        )
        self._start_worker(worker)

    def _start_photo_job(self, mask, settings: dict) -> None:
        """Auto-select the photo engine and launch a PhotoJobWorker.

        No ffmpeg / ProPainter / VRAM checks — OpenCV is CPU-only and LaMa
        manages its own GPU. jpg/jpeg inputs are written as PNG so the composite
        isn't degraded by a second lossy round-trip; other formats keep their
        extension.
        """
        engine = select_photo_engine()

        input_ext = Path(self._current_info.path).suffix.lower()
        out_ext = ".png" if input_ext in (".jpg", ".jpeg") else input_ext
        if not out_ext:
            out_ext = ".png"
        output_path = self._build_output_path(settings, out_ext)
        feather_px = settings.get("feather_px", 12)

        self._media_noun = "photo"
        worker = PhotoJobWorker(
            input_path=self._current_info.path,
            mask=mask,
            output_path=output_path,
            engine=engine,
            feather_px=feather_px,
        )
        self._start_worker(worker)  # clears the log, then shows it

        # Hint appended after _start_worker (which clears the log) so it sticks.
        if isinstance(engine, OpenCVInpaintEngine):
            self._log_text.appendPlainText(
                "Using OpenCV inpainting (install PyTorch for better quality "
                "with LaMa)."
            )

    def _build_output_path(self, settings: dict, ext: str) -> str:
        """Thin wrapper over :func:`build_output_path` for the current media."""
        return build_output_path(self._current_info.path, settings, ext)

    def _start_worker(self, worker: VideoJobWorker | PhotoJobWorker) -> None:
        """Connect a configured worker's signals and start it (called by B8)."""
        self._worker = worker
        worker.progress_updated.connect(self._on_progress)
        worker.log_message.connect(self._on_log)
        worker.finished_ok.connect(self._on_finished_ok)
        worker.finished_error.connect(self._on_finished_error)
        # QThread.finished fires on any exit (success/error/cancel) — safety net
        # so the UI never gets stuck in the processing state.
        worker.finished.connect(lambda: self._set_processing(False))
        self._set_processing(True)
        worker.start()

    def _on_progress(self, value: float) -> None:
        self._progress_bar.setValue(int(value * 1000))

    def _on_log(self, message: str) -> None:
        self._log_text.appendPlainText(message)

    def _on_finished_ok(self, output_path: str) -> None:
        self._set_processing(False)
        self._last_result_path = output_path
        self._compare_action.setEnabled(True)
        QMessageBox.information(
            self,
            "Processing complete",
            f"Clean {self._media_noun} saved to:\n{output_path}",
        )

    def _on_compare(self) -> None:
        """Open the before/after comparison for the current source + result."""
        if self._current_info is None or self._last_result_path is None:
            return
        from ui.compare_dialog import CompareDialog  # deferred: avoids cycle

        dlg = CompareDialog(
            source_path=self._current_info.path,
            result_path=self._last_result_path,
            media_type=self._current_info.media_type,
            parent=self,
        )
        dlg.exec()

    def _on_finished_error(self, message: str) -> None:
        self._set_processing(False)
        QMessageBox.critical(self, "Processing failed", message)

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._cancel_btn.setEnabled(False)
            self._cancel_btn.setText("Cancelling...")

    def closeEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        """Release the scrubbing frame reader on window close."""
        if self._frame_extractor is not None:
            self._frame_extractor.close()
            self._frame_extractor = None
        super().closeEvent(event)

    def _set_processing(self, active: bool) -> None:
        """Toggle the window between idle and processing states."""
        if active:
            self._progress_bar.setValue(0)
            self._progress_bar.show()
            self._cancel_btn.setText("Cancel")
            self._cancel_btn.setEnabled(True)
            self._cancel_btn.show()
            self._log_dock.show()
            self._log_text.clear()
            self._process_action.setEnabled(False)
            self._toolbar.setEnabled(False)  # no painting during processing
            self._stack.setEnabled(False)  # no drop/canvas interaction
        else:
            self._progress_bar.hide()
            self._cancel_btn.hide()
            self._toolbar.setEnabled(True)
            self._stack.setEnabled(True)
            self._process_action.setEnabled(self._current_info is not None)
            self._worker = None

    def _update_status(self) -> None:
        """Show the media summary plus the active tool (and brush, when painting)."""
        if self._current_info is None:
            self.statusBar().showMessage("Drop a video or photo to begin.")
            return
        summary = _format_media_info(self._current_info)
        mode = self._mask_canvas.tool_mode
        label = mode.capitalize()
        if mode == TOOL_NAVIGATE:
            self.statusBar().showMessage(f"{summary} | {label}")
        else:
            brush = self._mask_canvas.brush_radius
            self.statusBar().showMessage(f"{summary} | {label} · Brush: {brush}px")

    @staticmethod
    def _build_preview(info: MediaInfo):
        """Return the BGR image to preview for ``info``.

        Photos read directly; videos return their first frame — clear and
        orienting, and far cheaper than the mean frame (which is computed lazily
        only when the user toggles it).

        :raises ValueError: if the media cannot be read.
        """
        if info.media_type == "photo":
            image = cv2.imread(info.path)
            if image is None:
                raise ValueError(
                    f"Cannot read '{info.path}' — the file is missing or "
                    "corrupt."
                )
            return image
        return _read_first_frame(info.path)


def build_output_path(input_path: str, settings: dict, ext: str) -> str:
    """Build the output path in ``output_dir`` from a name template; never overwrite.

    The base name comes from ``output_template`` (default ``{stem}_clean``),
    which supports ``{stem}`` (input filename without extension), ``{date}``
    (YYYY-MM-DD), and ``{time}`` (HHMMSS). Creates the output directory if
    needed and adds a numeric suffix (``_2``, ``_3``, …) on collision. Shared by
    single-file processing and the batch queue (D12) so both name outputs
    identically. An unknown template variable falls back to ``{stem}_clean``.
    """
    output_dir = Path(settings["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem
    template = settings.get("output_template", "{stem}_clean")
    now = datetime.now()
    try:
        name = template.format(
            stem=stem,
            date=now.strftime("%Y-%m-%d"),
            time=now.strftime("%H%M%S"),
        )
    except (KeyError, IndexError, ValueError):
        name = f"{stem}_clean"  # bad template → safe default
    candidate = output_dir / f"{name}{ext}"
    if not os.path.exists(candidate):
        return str(candidate)
    n = 2
    while True:
        candidate = output_dir / f"{name}_{n}{ext}"
        if not os.path.exists(candidate):
            return str(candidate)
        n += 1


class _ManagePresetsDialog(QDialog):
    """Minimal housekeeping dialog: list every preset and delete selected ones.

    Shows all resolutions (unlike Load Preset, which filters to the current
    media) so the user can prune stale presets. Not a main workflow element.
    """

    def __init__(self, parent: QMainWindow | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manage Presets")
        self.setMinimumSize(360, 280)

        layout = QVBoxLayout(self)
        self._list = QListWidget()
        layout.addWidget(self._list)

        buttons = QHBoxLayout()
        self._delete_btn = QPushButton("Delete")
        self._delete_btn.clicked.connect(self._on_delete)
        buttons.addWidget(self._delete_btn)
        buttons.addStretch(1)
        close_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_box.rejected.connect(self.reject)
        buttons.addWidget(close_box)
        layout.addLayout(buttons)

        self._reload()

    def _reload(self) -> None:
        """Repopulate the list from disk, preserving each preset's JSON path."""
        self._list.clear()
        for preset in preset_manager.list_presets():
            label = f"{preset['name']}  ({preset['width']}×{preset['height']})"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, preset["path"])
            self._list.addItem(item)
        self._delete_btn.setEnabled(self._list.count() > 0)

    def _on_delete(self) -> None:
        item = self._list.currentItem()
        if item is None:
            return
        name = item.text()
        answer = QMessageBox.question(
            self,
            "Delete preset",
            f"Delete preset '{name}'? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            preset_manager.delete_preset(item.data(Qt.ItemDataRole.UserRole))
        except OSError as err:
            QMessageBox.warning(self, "Could not delete preset", str(err))
            return
        self._reload()


def _read_first_frame(video_path: str):
    """Return the first decodable BGR frame of ``video_path``.

    :raises ValueError: if no frame can be read.
    """
    cap = cv2.VideoCapture(video_path)
    try:
        ret, frame = cap.read()
    finally:
        cap.release()
    if not ret or frame is None:
        raise ValueError(
            f"Cannot read frames from '{video_path}' — the video may be "
            "corrupt or use an unsupported codec."
        )
    return frame


def _format_media_info(info: MediaInfo) -> str:
    """Build a one-line summary, e.g.
    ``"video · 1080×1920 · 29.97 fps · 847 frames · 28.3s"`` or
    ``"photo · 3840×2160"``.
    """
    parts = [info.media_type, f"{info.width}×{info.height}"]
    if info.media_type == "video":
        if info.fps is not None:
            parts.append(f"{info.fps:.2f} fps")
        if info.frame_count is not None:
            parts.append(f"{info.frame_count} frames")
        if info.duration_sec is not None:
            parts.append(f"{info.duration_sec:.1f}s")
    return " · ".join(parts)
