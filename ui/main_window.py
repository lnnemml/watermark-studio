"""Main application window for Watermark Studio.

This is the only Qt-importing layer per project convention. As of step A3 the
central widget is a QStackedWidget with two pages: the DropZone (shown when no
media is loaded) and the PreviewCanvas (shown once a file is dropped and its
preview — the image itself, or a video's mean frame — has been computed).
"""

from __future__ import annotations

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMainWindow, QMessageBox, QStackedWidget

from core.mean_frame import compute_mean_frame
from core.media_probe import MediaInfo, probe
from ui.drop_zone import DropZone
from ui.mask_canvas import MaskCanvas

_PAGE_DROP = 0
_PAGE_PREVIEW = 1


class MainWindow(QMainWindow):
    """Top-level window: drop target → preview canvas, with a status readout."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Watermark Studio")
        self.setMinimumSize(900, 600)

        self._current_info: MediaInfo | None = None

        self._drop_zone = DropZone()
        self._drop_zone.file_dropped.connect(self._on_file_dropped)

        self._mask_canvas = MaskCanvas()
        self._mask_canvas.brush_size_changed.connect(self._on_brush_size_changed)

        self._stack = QStackedWidget()
        self._stack.addWidget(self._drop_zone)  # index 0
        self._stack.addWidget(self._mask_canvas)  # index 1
        self.setCentralWidget(self._stack)

        self.statusBar().showMessage("Drop a video or photo to begin.")

    def _on_file_dropped(self, path: str) -> None:
        """Probe the file, build its preview, and show the canvas."""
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
        self._mask_canvas.set_media(image)
        self._stack.setCurrentIndex(_PAGE_PREVIEW)
        self._update_status()

    def _on_brush_size_changed(self, size: int) -> None:
        self._update_status()

    def _update_status(self) -> None:
        """Show the media summary plus the brush hint in the status bar."""
        if self._current_info is None:
            self.statusBar().showMessage("Drop a video or photo to begin.")
            return
        summary = _format_media_info(self._current_info)
        brush = self._mask_canvas.brush_radius
        self.statusBar().showMessage(
            f"{summary} | Brush: {brush}px  LMB=paint RMB=erase"
        )

    @staticmethod
    def _build_preview(info: MediaInfo):
        """Return the BGR image to preview for ``info`` (photo or mean frame).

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
        return compute_mean_frame(info.path)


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
