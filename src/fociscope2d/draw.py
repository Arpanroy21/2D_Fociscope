"""The window for drawing cell boundaries on a phase image and nucleus boundaries on a DAPI image."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from fociscope2d.outlines import Outline

HELP = ("<b>Draw around each {thing} you want counted.</b><br>"
        "Either hold the mouse button and trace around the {thing}, then let go;<br>"
        "or click point by point and finish by clicking the first point again (or press Return).<br>"
        "Backspace takes back the last point or outline. Only what you draw is used.")

_CLOSE_PX = 10      # clicking this near the first point closes the cell (screen pixels)
_TRACE_PX = 60      # a press-drag-release longer than this is a whole traced cell
_STEP_PX = 3        # spacing of traced points


def _scaled(plane: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(plane, (0.5, 99.5))
    return np.clip((plane.astype(np.float32) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)


class DrawCanvas(QWidget):
    """Shows the image and collects boundaries, stored in image pixel coordinates."""

    changed = Signal()

    def __init__(self, phase: np.ndarray, dapi: np.ndarray | None, outlines: list[Outline]) -> None:
        super().__init__()
        self.shape = phase.shape
        grey = np.repeat(_scaled(phase)[..., None], 3, axis=2)
        tinted = grey.copy()
        if dapi is not None:
            blue = _scaled(dapi).astype(np.float32) / 255
            tinted = (grey * (1 - 0.6 * blue[..., None])).astype(np.uint8)
            tinted[..., 2] = np.clip(tinted[..., 2] + 200 * blue, 0, 255).astype(np.uint8)
        self._images = [self._qimage(grey), self._qimage(tinted)]
        self.show_nuclei = dapi is not None
        self.outlines: list[Outline] = [list(o) for o in outlines]
        self.current: Outline = []
        self._pressed = False
        self._stroke = 0.0
        self._fresh = False
        self.setMinimumSize(600, 440)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)

    @staticmethod
    def _qimage(rgb: np.ndarray) -> QImage:
        h, w = rgb.shape[:2]
        return QImage(np.ascontiguousarray(rgb).data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    # ---- coordinates
    def _frame(self) -> tuple[float, float, float]:
        """(scale, left, top) of the image as drawn in the widget."""
        h, w = self.shape
        scale = min(self.width() / w, self.height() / h)
        return scale, (self.width() - w * scale) / 2, (self.height() - h * scale) / 2

    def to_screen(self, x: float, y: float) -> QPointF:
        s, left, top = self._frame()
        return QPointF(left + x * s, top + y * s)

    def to_image(self, pos: QPointF) -> tuple[float, float]:
        s, left, top = self._frame()
        h, w = self.shape
        return (min(max((pos.x() - left) / s, 0.0), w - 1.0), min(max((pos.y() - top) / s, 0.0), h - 1.0))

    def _distance(self, point: tuple[float, float], pos: QPointF) -> float:
        d = self.to_screen(*point) - pos
        return (d.x() ** 2 + d.y() ** 2) ** 0.5

    # ---- editing
    def finish(self) -> bool:
        """Close the boundary being drawn, if it has enough points."""
        if len(self.current) < 3:
            return False
        self.outlines.append(self.current)
        self.current = []
        self._changed()
        return True

    def undo(self) -> None:
        if self.current:
            self.current.pop()
        elif self.outlines:
            self.outlines.pop()
        self._changed()

    def clear(self) -> None:
        self.outlines, self.current = [], []
        self._changed()

    def _changed(self) -> None:
        self.update()
        self.changed.emit()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        pos = event.position()
        if len(self.current) >= 3 and self._distance(self.current[0], pos) <= _CLOSE_PX:
            self.finish()
            return
        self._fresh = not self.current
        self._pressed, self._stroke = True, 0.0
        self.current.append(self.to_image(pos))
        self._changed()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._pressed or not self.current:
            return
        step = self._distance(self.current[-1], event.position())
        if step >= _STEP_PX:
            self._stroke += step
            self.current.append(self.to_image(event.position()))
            self._changed()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if not self._pressed:
            return
        self._pressed = False
        if self._fresh and self._stroke >= _TRACE_PX:
            self.finish()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish()
        elif event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            self.undo()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        s, left, top = self._frame()
        h, w = self.shape
        painter.drawImage(QRectF(left, top, w * s, h * s), self._images[int(self.show_nuclei)])
        painter.setPen(QPen(QColor("#ffd400"), 2))
        for i, outline in enumerate(self.outlines, 1):
            points = [self.to_screen(*p) for p in outline]
            painter.drawPolygon(QPolygonF(points))
            cx, cy = np.mean(np.array(outline), axis=0)
            painter.drawText(self.to_screen(cx, cy), str(i))
        if self.current:
            points = [self.to_screen(*p) for p in self.current]
            painter.setPen(QPen(QColor("#00e5ff"), 2))
            painter.drawPolyline(QPolygonF(points))
            painter.drawEllipse(points[0], _CLOSE_PX / 2, _CLOSE_PX / 2)
        painter.end()


class DrawDialog(QDialog):
    """Draw the cells or the nuclei of one image. ``outlines`` holds the result after Save."""

    def __init__(self, parent: QWidget | None, name: str, phase: np.ndarray, dapi: np.ndarray | None,
                 outlines: list[Outline], kind: str = "cells", heading: str = "", skippable: bool = False,
                 shown: str = "phase") -> None:
        super().__init__(parent)
        thing = "cell" if kind == "cells" else "nucleus"
        self.kind = kind
        self.skipped = False
        self.setWindowTitle(f"Draw {thing} boundaries: {name}")
        self.resize(1200, 900)
        layout = QVBoxLayout(self)
        if heading:
            title = QLabel(heading)
            title.setStyleSheet("font-size: 16px; font-weight: bold; color: #1a5fb4;")
            layout.addWidget(title)
        layout.addWidget(QLabel(HELP.format(thing=thing) + f"<br><i>Showing the {shown} channel only.</i>"))
        self.canvas = DrawCanvas(phase, dapi, outlines)
        layout.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        nuclei = QCheckBox("Show nuclei in blue")
        nuclei.setChecked(self.canvas.show_nuclei)
        nuclei.setVisible(dapi is not None)
        nuclei.toggled.connect(self._toggle_nuclei)
        self.count_label = QLabel()
        row.addWidget(nuclei)
        row.addWidget(self.count_label)
        row.addStretch()
        self.buttons = {}
        actions = [("Undo", self.canvas.undo), ("Clear all", self.canvas.clear)]
        if skippable:
            actions.append(("Skip this image", self._skip))
        actions += [("Stop drawing" if skippable else "Cancel", self.reject), ("Save boundaries", self.accept)]
        for text, slot in actions:
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(slot)
            row.addWidget(button)
            self.buttons[text] = button
        layout.addLayout(row)
        self.canvas.changed.connect(self._refresh)
        self._refresh()
        self.canvas.setFocus()

    def _skip(self) -> None:
        self.skipped = True
        self.reject()

    @property
    def outlines(self) -> list[Outline]:
        return self.canvas.outlines

    def _toggle_nuclei(self, on: bool) -> None:
        self.canvas.show_nuclei = on
        self.canvas.update()

    def _refresh(self) -> None:
        n = len(self.canvas.outlines)
        words = ("cell", "cells") if self.kind == "cells" else ("nucleus", "nuclei")
        self.count_label.setText(f"{n} {words[n != 1]} drawn")
        self.buttons["Save boundaries"].setEnabled(n > 0 or len(self.canvas.current) >= 3)

    def accept(self) -> None:
        self.canvas.finish()  # a boundary left open is closed rather than lost
        if self.canvas.outlines:
            super().accept()
