"""DropZone — the initial view shown when no media is loaded.

Accepts a video/photo via drag-and-drop or a file dialog and emits
:attr:`DropZone.file_dropped` with the absolute path of an accepted file.
Extension filtering here mirrors ``core.media_probe`` so obviously-wrong drops
are rejected before probing; the probe remains the authority on readability.
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# Accepted extensions (case-insensitive), kept in sync with core.media_probe.
_SUPPORTED_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".webm", ".png", ".jpg", ".jpeg", ".webp"}
)
_DIALOG_FILTER = "Media files (*.mp4 *.mov *.webm *.png *.jpg *.jpeg *.webp)"

_STYLE_IDLE = """
QWidget#DropZone {
    border: 2px dashed #888;
    border-radius: 12px;
    background: #2b2b2b;
}
"""
_STYLE_ACTIVE = """
QWidget#DropZone {
    border: 2px dashed #4a90d9;
    border-radius: 12px;
    background: #313a45;
}
"""


class DropZone(QWidget):
    """A drop target with an "Open File" fallback button."""

    file_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setStyleSheet(_STYLE_IDLE)

        self._prompt = QLabel("Drop video or photo here")
        self._prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._hint = QLabel("mp4 · mov · webm · png · jpg · webp")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setStyleSheet("color: #888;")

        self._open_button = QPushButton("Open File")
        self._open_button.clicked.connect(self._open_file_dialog)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(12)
        layout.addWidget(self._prompt)
        layout.addWidget(self._hint)
        layout.addWidget(self._open_button, alignment=Qt.AlignmentFlag.AlignCenter)

    # --- Drag & drop -----------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._first_supported_path(event) is not None:
            event.acceptProposedAction()
            self.setStyleSheet(_STYLE_ACTIVE)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        self.setStyleSheet(_STYLE_IDLE)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setStyleSheet(_STYLE_IDLE)
        path = self._first_supported_path(event)
        if path is None:
            self._prompt.setText("Unsupported file — drop a video or photo")
            event.ignore()
            return
        event.acceptProposedAction()
        self._prompt.setText("Drop video or photo here")
        self.file_dropped.emit(path)

    # --- File dialog -----------------------------------------------------

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open media file", "", _DIALOG_FILTER
        )
        if path:
            self.file_dropped.emit(os.path.abspath(path))

    # --- Helpers ---------------------------------------------------------

    @staticmethod
    def _first_supported_path(event) -> str | None:  # noqa: ANN001 - Qt event
        """Return the first local file with a supported extension, or None."""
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
