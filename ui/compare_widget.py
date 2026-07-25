"""CompareWidget — before/after split-slider image comparison (D13).

Paints two images in the same fitted rect: the "after" image full-width, then
the "before" image clipped to the left of a draggable vertical divider. Dragging
the divider reveals more of either side. Both images are scaled to fit the
widget while keeping aspect ratio, centered. This is the QA view that replaces
opening the result in an external player.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from ui.preview_canvas import PreviewCanvas

_GRAB_PX = 8  # how close (px) the cursor must be to the divider to grab it
_HANDLE_R = 8  # radius of the center grip circle


class CompareWidget(QWidget):
    """Before/after split-slider image comparison."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._before: QPixmap | None = None
        self._after: QPixmap | None = None
        self._split: float = 0.5  # 0.0 = all after, 1.0 = all before
        self._dragging: bool = False

        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)

    # --- Public API ------------------------------------------------------

    def set_images(self, before: np.ndarray, after: np.ndarray) -> None:
        """Set the before/after BGR images. Triggers a repaint."""
        self._before = PreviewCanvas._pixmap_from_bgr(before)
        self._after = PreviewCanvas._pixmap_from_bgr(after)
        self.update()

    # --- Geometry helpers ------------------------------------------------

    def _target_rect(self) -> QRect:
        """Rect the images are drawn in: fitted to the widget, centered."""
        pm = self._after or self._before
        if pm is None or pm.width() == 0 or pm.height() == 0:
            return QRect(0, 0, self.width(), self.height())
        scale = min(self.width() / pm.width(), self.height() / pm.height())
        tw = max(1, int(pm.width() * scale))
        th = max(1, int(pm.height() * scale))
        x = (self.width() - tw) // 2
        y = (self.height() - th) // 2
        return QRect(x, y, tw, th)

    def _divider_x(self, rect: QRect) -> int:
        return rect.left() + int(rect.width() * self._split)

    # --- Painting --------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        if self._before is None or self._after is None:
            return

        rect = self._target_rect()
        # After image full-width.
        painter.drawPixmap(rect, self._after)

        # Before image, clipped to the left of the divider.
        split_x = self._divider_x(rect)
        painter.save()
        painter.setClipRect(
            QRect(rect.left(), rect.top(), split_x - rect.left(), rect.height())
        )
        painter.drawPixmap(rect, self._before)
        painter.restore()

        # Divider line + center grip.
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.drawLine(split_x, rect.top(), split_x, rect.bottom())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 200))
        painter.drawEllipse(QPoint(split_x, rect.center().y()), _HANDLE_R, _HANDLE_R)

        # Corner labels on their respective sides.
        self._draw_label(painter, "Before", rect.left() + 8, rect.top() + 8, left=True)
        self._draw_label(painter, "After", rect.right() - 8, rect.top() + 8, left=False)

    def _draw_label(
        self, painter: QPainter, text: str, x: int, y: int, left: bool
    ) -> None:
        """Draw ``text`` with a translucent backing plate for legibility."""
        metrics = painter.fontMetrics()
        tw = metrics.horizontalAdvance(text)
        th = metrics.height()
        pad = 4
        if left:
            plate = QRect(x, y, tw + 2 * pad, th + 2 * pad)
        else:
            plate = QRect(x - tw - 2 * pad, y, tw + 2 * pad, th + 2 * pad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 140))
        painter.drawRoundedRect(plate, 3, 3)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(
            plate.adjusted(pad, pad, -pad, -pad),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            text,
        )

    # --- Mouse interaction -----------------------------------------------

    def _near_divider(self, x: int, rect: QRect) -> bool:
        return abs(x - self._divider_x(rect)) <= _GRAB_PX

    def mousePressEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._before is None or self._after is None:
            return
        rect = self._target_rect()
        if event.button() == Qt.MouseButton.LeftButton and self._near_divider(
            int(event.position().x()), rect
        ):
            self._dragging = True
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._before is None or self._after is None:
            return
        rect = self._target_rect()
        x = int(event.position().x())
        if self._dragging:
            if rect.width() > 0:
                self._split = min(
                    1.0, max(0.0, (x - rect.left()) / rect.width())
                )
                self.update()
            event.accept()
            return
        # Hover feedback.
        self.setCursor(
            Qt.CursorShape.SplitHCursor
            if self._near_divider(x, rect)
            else Qt.CursorShape.ArrowCursor
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
