"""Frozen-screen area selection: one fullscreen window per monitor showing the captured image.

Mouse drag selects a rectangle (logical desktop coordinates), Esc cancels, a click without dragging
selects the whole monitor.  HiDPI: the screenshot has physical pixels; the pixmap gets
devicePixelRatio = shot.scale so it is drawn 1:1 on a Retina/scaled screen.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from ..grabber import MonitorShot
from .results import pil_to_qimage


class SelectionWindow(QWidget):
    selected = Signal(object, object)  # (MonitorShot, (x, y, w, h) logical desktop rect)
    cancelled = Signal()

    def __init__(self, shot: MonitorShot):
        super().__init__(None)
        self.shot = shot
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        x, y, w, h = shot.geometry
        self.setGeometry(QRect(int(x), int(y), int(w), int(h)))
        pm = QPixmap.fromImage(pil_to_qimage(shot.image))
        pm.setDevicePixelRatio(shot.scale)
        self.pixmap = pm
        self.origin: QPoint | None = None
        self.current: QPoint | None = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            return
        super().keyPressEvent(ev)

    def show_on_screen(self) -> None:
        x, y, w, h = self.shot.geometry
        scr = QGuiApplication.screenAt(QPoint(int(x + w / 2), int(y + h / 2)))
        if scr is not None and self.windowHandle() is not None:
            self.windowHandle().setScreen(scr)
        self.showFullScreen()
        self.activateWindow()
        self.raise_()

    def selection_rect(self) -> QRect | None:
        if self.origin is None or self.current is None:
            return None
        return QRect(self.origin, self.current).normalized()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.drawPixmap(0, 0, self.pixmap)
        p.fillRect(self.rect(), QColor(0, 0, 0, 90))
        r = self.selection_rect()
        if r is not None and r.width() > 1 and r.height() > 1:
            src = QRect(int(r.x() * self.shot.scale), int(r.y() * self.shot.scale),
                        int(r.width() * self.shot.scale), int(r.height() * self.shot.scale))
            p.drawPixmap(r, self.pixmap, src)
            p.setPen(QPen(QColor("#33aaff"), 2))
            p.drawRect(r)
        p.setPen(QColor("white"))
        p.drawText(self.rect().adjusted(12, 12, -12, -12), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter,
                   "Виділіть область мишею · клік — весь екран · Esc — скасувати")
        p.end()

    def mousePressEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self.origin = ev.position().toPoint()
            self.current = self.origin
            self.update()
        elif ev.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        if self.origin is not None:
            self.current = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        if ev.button() != Qt.MouseButton.LeftButton or self.origin is None:
            return
        self.current = ev.position().toPoint()
        r = self.selection_rect()
        gx, gy, gw, gh = self.shot.geometry
        if r is None or r.width() < 8 or r.height() < 8:
            rect = (gx, gy, gw, gh)  # click = whole monitor
        else:
            rect = (gx + r.x(), gy + r.y(), float(r.width()), float(r.height()))
        self.origin = self.current = None
        self.selected.emit(self.shot, rect)


class SelectionSession(QWidget):
    """Owns one SelectionWindow per monitor; emits once."""

    selected = Signal(object, object)
    cancelled = Signal()

    def __init__(self, shots: list[MonitorShot]):
        super().__init__(None)
        self.windows = [SelectionWindow(s) for s in shots]
        self._done = False
        for w in self.windows:
            w.selected.connect(self._on_selected)
            w.cancelled.connect(self._on_cancel)

    def start(self) -> None:
        for w in self.windows:
            w.show_on_screen()

    def _finish(self) -> None:
        self._done = True
        for w in self.windows:
            w.close()
            w.deleteLater()

    def _on_selected(self, shot, rect) -> None:
        if self._done:
            return
        self._finish()
        self.selected.emit(shot, rect)

    def _on_cancel(self) -> None:
        if self._done:
            return
        self._finish()
        self.cancelled.emit()
