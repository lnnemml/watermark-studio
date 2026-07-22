"""MaskCanvas — brush painting layered on top of PreviewCanvas.

Extends the image viewer with a translucent red mask overlay, left/right-button
paint/erase, a zoom-aware brush cursor, and undo/redo. All mask mutations are
delegated to a Qt-free :class:`~core.mask_model.MaskModel`; this module only
translates Qt events into model calls and renders the result.

Learnings honored: L9 (derive paint state from live ``event.buttons()``, not
stored booleans), L10 (line-connected stroke segments, handled by the model),
L11 (every brush hotkey has alternatives, plus Ctrl+wheel).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPixmapItem,
    QWidget,
)

from core.mask_model import MaskModel
from ui.preview_canvas import PreviewCanvas

_DEFAULT_RADIUS = 12
_MIN_RADIUS = 1
_MAX_RADIUS = 60
_RADIUS_STEP = 2

_OVERLAY_Z = 1.0
_BRUSH_Z = 2.0
_MASK_ALPHA = 140


class MaskCanvas(PreviewCanvas):
    """Paintable mask canvas: LMB paints, RMB erases, middle-drag still pans."""

    brush_size_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._model: MaskModel | None = None
        self._brush_radius = _DEFAULT_RADIUS

        # Active-stroke state.
        self._painting = False
        self._paint_value = 255
        self._prev_paint_pos: tuple[int, int] | None = None
        self._last_scene_pos = QPointF(0, 0)

        # Translucent red mask overlay, above the image item.
        self._overlay_item = QGraphicsPixmapItem()
        self._overlay_item.setZValue(_OVERLAY_Z)
        self._scene.addItem(self._overlay_item)

        # Brush outline cursor (geometry in image/scene coords → zooms with it,
        # cosmetic pen keeps the outline 1px on screen).
        pen = QPen(QColor(255, 255, 0))
        pen.setCosmetic(True)
        pen.setWidth(1)
        self._brush_cursor = QGraphicsEllipseItem()
        self._brush_cursor.setPen(pen)
        self._brush_cursor.setBrush(Qt.BrushStyle.NoBrush)
        self._brush_cursor.setZValue(_BRUSH_Z)
        self._brush_cursor.setVisible(False)
        self._scene.addItem(self._brush_cursor)

    # --- Public API ------------------------------------------------------

    @property
    def brush_radius(self) -> int:
        """Current brush radius in image pixels."""
        return self._brush_radius

    def set_media(self, image: np.ndarray) -> None:
        """Load ``image`` for masking: fresh model, empty overlay, shown cursor."""
        height, width = image.shape[:2]
        self._model = MaskModel(width, height)
        super().set_image(image)
        self._last_scene_pos = QPointF(width / 2, height / 2)
        self._refresh_overlay()
        self._update_brush_cursor(self._last_scene_pos)
        self._brush_cursor.setVisible(True)

    def get_mask(self) -> np.ndarray | None:
        """Return the current mask, or None if no media is loaded."""
        return None if self._model is None else self._model.get_mask()

    # --- Rendering -------------------------------------------------------

    def _refresh_overlay(self) -> None:
        if self._model is None:
            return
        mask = self._model.get_mask()
        height, width = mask.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        painted = mask > 0
        rgba[painted] = (255, 0, 0, _MASK_ALPHA)  # R, G, B, A
        rgba = np.ascontiguousarray(rgba)
        qimage = QImage(
            rgba.data, width, height, 4 * width, QImage.Format.Format_RGBA8888
        )
        self._overlay_item.setPixmap(QPixmap.fromImage(qimage.copy()))

    def _update_brush_cursor(self, scene_pos: QPointF) -> None:
        self._last_scene_pos = scene_pos
        r = self._brush_radius
        self._brush_cursor.setRect(
            QRectF(scene_pos.x() - r, scene_pos.y() - r, 2 * r, 2 * r)
        )

    # --- Brush size ------------------------------------------------------

    def _set_brush_radius(self, radius: int) -> None:
        radius = max(_MIN_RADIUS, min(_MAX_RADIUS, radius))
        if radius == self._brush_radius:
            return
        self._brush_radius = radius
        self._update_brush_cursor(self._last_scene_pos)
        self.brush_size_changed.emit(radius)

    # --- Painting --------------------------------------------------------

    def _scene_to_image(self, scene_pos: QPointF) -> tuple[int, int]:
        return int(scene_pos.x()), int(scene_pos.y())

    def _paint_to(self, scene_pos: QPointF) -> None:
        if self._model is None:
            return
        point = self._scene_to_image(scene_pos)
        self._model.apply_stroke(
            self._prev_paint_pos, point, self._brush_radius, self._paint_value
        )
        self._prev_paint_pos = point
        self._refresh_overlay()

    def _start_stroke(self, scene_pos: QPointF, value: int) -> None:
        assert self._model is not None
        self._model.begin_stroke()
        self._painting = True
        self._paint_value = value
        self._prev_paint_pos = None
        self._paint_to(scene_pos)

    def _end_stroke(self) -> None:
        self._painting = False
        self._prev_paint_pos = None

    def mousePressEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._model is not None and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            scene_pos = self.mapToScene(event.position().toPoint())
            value = 255 if event.button() == Qt.MouseButton.LeftButton else 0
            self._start_stroke(scene_pos, value)
            event.accept()
            return
        # Middle button (and anything else) falls through to pan/zoom base.
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        scene_pos = self.mapToScene(event.position().toPoint())
        self._update_brush_cursor(scene_pos)

        if self._painting:
            # L9: trust live button state — if the button was released without a
            # release event reaching us, end the stroke instead of ghost-painting.
            wanted = (
                Qt.MouseButton.LeftButton
                if self._paint_value == 255
                else Qt.MouseButton.RightButton
            )
            if event.buttons() & wanted:
                self._paint_to(scene_pos)
            else:
                self._end_stroke()
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if self._painting and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            self._end_stroke()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # --- Wheel: Ctrl adjusts brush, otherwise zoom (base) ----------------

    def wheelEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = _RADIUS_STEP if event.angleDelta().y() > 0 else -_RADIUS_STEP
            self._set_brush_radius(self._brush_radius + delta)
            event.accept()
            return
        super().wheelEvent(event)

    # --- Keyboard --------------------------------------------------------

    def keyPressEvent(self, event) -> None:  # noqa: ANN001 - Qt event type
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        # Undo / redo (check redo combos before plain Ctrl+Z).
        if ctrl and (key == Qt.Key.Key_Y or (shift and key == Qt.Key.Key_Z)):
            if self._model is not None and self._model.redo():
                self._refresh_overlay()
            event.accept()
            return
        if ctrl and key == Qt.Key.Key_Z:
            if self._model is not None and self._model.undo():
                self._refresh_overlay()
            event.accept()
            return

        # Brush size — every binding has alternatives (L11).
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_BracketRight):
            self._set_brush_radius(self._brush_radius + _RADIUS_STEP)
            event.accept()
            return
        if key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore, Qt.Key.Key_BracketLeft):
            self._set_brush_radius(self._brush_radius - _RADIUS_STEP)
            event.accept()
            return

        super().keyPressEvent(event)
