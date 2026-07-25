"""CompareDialog — before/after comparison window (D13).

Wraps :class:`~ui.compare_widget.CompareWidget` in a dialog. Photos show just
the split slider with the two images. Videos add a timeline slider to pick which
frame to compare, backed by two :class:`~core.frame_extractor.FrameExtractor`s
(one per file) created and released by this dialog — deliberately independent of
the main window's extractor to avoid lifecycle coupling.

Scrubbing is debounced (80ms) so dragging the timeline does not decode a frame
per pixel of travel.
"""

from __future__ import annotations

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.frame_extractor import FrameExtractor
from ui.compare_widget import CompareWidget

_SCRUB_DEBOUNCE_MS = 80


class CompareDialog(QDialog):
    """Before/after comparison dialog (split slider, optional video timeline)."""

    def __init__(
        self,
        source_path: str,
        result_path: str,
        media_type: str,  # "video" | "photo"
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare — Before / After")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)

        self._source_path = source_path
        self._result_path = result_path
        self._media_type = media_type
        self._src_extractor: FrameExtractor | None = None
        self._res_extractor: FrameExtractor | None = None

        self._compare = CompareWidget()

        layout = QVBoxLayout(self)
        layout.addWidget(self._compare, stretch=1)

        # Timeline row (video only).
        self._timeline_widget = QWidget()
        tl_layout = QHBoxLayout(self._timeline_widget)
        tl_layout.setContentsMargins(8, 2, 8, 2)
        self._timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self._timeline_slider.valueChanged.connect(self._on_slider_changed)
        self._timeline_label = QLabel("Frame 0 / 0")
        tl_layout.addWidget(self._timeline_slider, stretch=1)
        tl_layout.addWidget(self._timeline_label)
        self._timeline_widget.hide()
        layout.addWidget(self._timeline_widget)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Debounce timer for scrubbing.
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(_SCRUB_DEBOUNCE_MS)
        self._scrub_timer.timeout.connect(self._on_scrub_timeout)

        self._resize_to_screen()
        if media_type == "video":
            self._init_video()
        else:
            self._init_photo()

    # --- Sizing ----------------------------------------------------------

    def _resize_to_screen(self) -> None:
        """Start at 80% of the screen, capped at 1200×700."""
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None:
            width = min(1200, int(avail.width() * 0.8))
            height = min(700, int(avail.height() * 0.8))
        else:
            width, height = 1200, 700
        self.resize(width, height)

    # --- Photo mode ------------------------------------------------------

    def _init_photo(self) -> None:
        before = cv2.imread(self._source_path)
        after = cv2.imread(self._result_path)
        if before is None or after is None:
            QMessageBox.warning(
                self,
                "Cannot load images",
                "One of the images could not be read for comparison.",
            )
            return
        self._compare.set_images(before, after)

    # --- Video mode ------------------------------------------------------

    def _init_video(self) -> None:
        try:
            self._src_extractor = FrameExtractor(self._source_path)
            self._res_extractor = FrameExtractor(self._result_path)
        except ValueError as err:
            self._close_extractors()
            QMessageBox.warning(self, "Cannot open video", str(err))
            return

        total = self._src_extractor.frame_count
        self._timeline_slider.setRange(0, max(0, total - 1))
        self._timeline_slider.setValue(0)
        self._timeline_widget.show()
        self._update_frame(0)  # initial display

    def _on_slider_changed(self, value: int) -> None:
        self._update_label(value)
        self._scrub_timer.start()

    def _on_scrub_timeout(self) -> None:
        self._update_frame(self._timeline_slider.value())

    def _update_frame(self, index: int) -> None:
        if self._src_extractor is None or self._res_extractor is None:
            return
        try:
            before = self._src_extractor.get_frame(index)
            after = self._res_extractor.get_frame(index)
        except ValueError:
            return  # transient read failure — keep the last good frame
        self._compare.set_images(before, after)
        self._update_label(index)

    def _update_label(self, index: int) -> None:
        if self._src_extractor is None:
            return
        total = self._src_extractor.frame_count
        fps = self._src_extractor.fps
        seconds = index / fps if fps and fps > 0 else 0.0
        self._timeline_label.setText(
            f"Frame {index} / {total}  ·  {seconds:.1f}s"
        )

    # --- Cleanup ---------------------------------------------------------

    def _close_extractors(self) -> None:
        if self._src_extractor is not None:
            self._src_extractor.close()
            self._src_extractor = None
        if self._res_extractor is not None:
            self._res_extractor.close()
            self._res_extractor = None

    def closeEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        self._close_extractors()
        super().closeEvent(event)

    def reject(self) -> None:
        self._close_extractors()
        super().reject()
