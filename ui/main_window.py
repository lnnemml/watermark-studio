"""Main application window for Watermark Studio.

This is the only Qt-importing layer per project convention. At step A2 the
window hosts a :class:`~ui.drop_zone.DropZone` as its central widget and shows
probed metadata in the status bar. A3 will replace the central layout with the
preview/mask canvas.
"""

from __future__ import annotations

from PySide6.QtWidgets import QMainWindow, QMessageBox

from core.media_probe import MediaInfo, probe
from ui.drop_zone import DropZone


class MainWindow(QMainWindow):
    """Top-level window: drop target plus a status-bar metadata readout."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Watermark Studio")
        self.setMinimumSize(900, 600)

        self._drop_zone = DropZone()
        self._drop_zone.file_dropped.connect(self._on_file_dropped)
        self.setCentralWidget(self._drop_zone)

        self.statusBar().showMessage("Drop a video or photo to begin.")

    def _on_file_dropped(self, path: str) -> None:
        """Probe the dropped file and show its metadata, or warn on failure."""
        try:
            info = probe(path)
        except ValueError as err:
            QMessageBox.warning(self, "Cannot open file", str(err))
            return
        self.statusBar().showMessage(_format_media_info(info))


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
