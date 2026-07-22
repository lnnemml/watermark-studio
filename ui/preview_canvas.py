"""PreviewCanvas — a zoom/pan image viewer built on QGraphicsView.

Displays a single BGR numpy image (a photo, or a video's mean frame). Structured
so A4 can add a second QGraphicsPixmapItem (the mask overlay) on top of the
image item without reworking this class.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

_MIN_SCALE = 0.1
_MAX_SCALE = 10.0
_ZOOM_STEP = 1.25


class PreviewCanvas(QGraphicsView):
    """Image viewer with cursor-centered wheel zoom and middle-drag pan."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._image_item = QGraphicsPixmapItem()
        self._scene.addItem(self._image_item)

        # Underlying BGR image; A4's MaskCanvas reads its dimensions.
        self._source_image: np.ndarray | None = None

        # Middle-button panning state.
        self._panning = False
        self._pan_last: QPoint | None = None

        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

    # --- Public API ------------------------------------------------------

    def set_image(self, image: np.ndarray) -> None:
        """Display ``image`` (BGR numpy array) and fit it to the viewport."""
        self._source_image = image
        pixmap = self._pixmap_from_bgr(image)
        self._image_item.setPixmap(pixmap)
        self._scene.setSceneRect(self._image_item.boundingRect())
        self.fit_to_view()

    def fit_to_view(self) -> None:
        """Reset zoom so the whole image fits the viewport."""
        if self._image_item.pixmap().isNull():
            return
        self.fitInView(
            self._image_item, Qt.AspectRatioMode.KeepAspectRatio
        )

    # --- Image conversion ------------------------------------------------

    @staticmethod
    def _pixmap_from_bgr(image: np.ndarray) -> QPixmap:
        """Convert a BGR (or grayscale) numpy array to a QPixmap."""
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        bytes_per_line = 3 * width
        qimage = QImage(
            rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888
        )
        # .copy() detaches the QImage from the numpy buffer it was built on.
        return QPixmap.fromImage(qimage.copy())

    # --- Zoom ------------------------------------------------------------

    def wheelEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._source_image is None:
            return
        factor = _ZOOM_STEP if event.angleDelta().y() > 0 else 1 / _ZOOM_STEP
        self._zoom_by(factor)

    def _zoom_by(self, factor: float) -> None:
        current = self.transform().m11()
        target = current * factor
        if target < _MIN_SCALE:
            factor = _MIN_SCALE / current
        elif target > _MAX_SCALE:
            factor = _MAX_SCALE / current
        self.scale(factor, factor)

    # --- Reset zoom ------------------------------------------------------

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: ANN001 - Qt event
        self.fit_to_view()

    def keyPressEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if (
            event.key() == Qt.Key.Key_0
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            self.fit_to_view()
            return
        super().keyPressEvent(event)

    # --- Pan (middle mouse button) --------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._panning and self._pan_last is not None:
            pos = event.position().toPoint()
            delta = pos - self._pan_last
            self._pan_last = pos
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - delta.x())
            v_bar.setValue(v_bar.value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if event.button() == Qt.MouseButton.MiddleButton and self._panning:
            self._panning = False
            self._pan_last = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)
