"""Showing recognition results: one card per photo, frames + arrows, greedy layout.

Two presentation modes:
  "windows"  (X11, macOS): each card is its own frameless always-on-top window; frames and arrows are
             drawn by a click-through transparent window per screen (Qt.WindowTransparentForInput).
  "overlay"  (Wayland fallback): absolute window positioning is not possible, so one fullscreen window
             shows the frozen screenshot with the frames, arrows and cards inside it.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from ..catalog import Catalog
from ..pipeline import Finding
from .cards import Card, FramesLayer, paint_frames
from .layout import Rect, color_for, layout_cards


def pil_to_qimage(img) -> QImage:
    img = img.convert("RGB")
    data = img.tobytes("raw", "RGB")
    qi = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
    return qi.copy()


class OverlayWindow(QWidget):
    """Fullscreen window: frozen screenshot + frames + arrows; cards are children (Wayland)."""

    def __init__(self, geometry: QRect, background: QPixmap | None, session: ResultSession):
        super().__init__(None)
        self.session = session
        self.background = background
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setGeometry(geometry)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.key() == Qt.Key.Key_Escape:
            self.session.close_all()
            return
        super().keyPressEvent(ev)

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        if self.background is not None and not self.background.isNull():
            p.drawPixmap(self.rect(), self.background)
            p.fillRect(self.rect(), Qt.GlobalColor.transparent)
        off = QPointF(self.geometry().topLeft())
        items = []
        for box, card, color in self.session.frame_items():
            items.append((box.translated(-off), card.translated(-off) if card is not None else None, color))
        paint_frames(p, items)
        p.end()


class ResultSession(QObject):
    """All cards/frames produced by one capture. `finished` is emitted when everything is closed."""

    finished = Signal()

    def __init__(
        self,
        findings: list[Finding],
        catalog: Catalog,
        mode: str = "windows",
        training: bool = False,
        reveal_seconds: int = 0,
        card_width: int = 340,
        screen_rect: Rect | None = None,
        background=None,  # PIL image of the screen (overlay mode)
    ):
        super().__init__()
        self.findings = findings
        self.catalog = catalog
        self.mode = mode
        self.cards: list[Card] = []
        self.layers: list[QWidget] = []
        self.overlay: OverlayWindow | None = None
        self._closed = False
        if screen_rect is None:
            screen_rect = self._screen_for(findings[0].box if findings else (0, 0, 1, 1))
        self.screen_rect = screen_rect
        parent = None
        if mode == "overlay":
            bg = QPixmap.fromImage(pil_to_qimage(background)) if background is not None else None
            self.overlay = OverlayWindow(QRect(*map(int, screen_rect)), bg, self)
            parent = self.overlay
        for i, f in enumerate(findings):
            card = Card(f.recognition, catalog, color_for(i), training, reveal_seconds, card_width,
                        top_level=(mode == "windows"), parent=parent)
            card.closed.connect(self._card_closed)
            card.moved.connect(lambda *_: self.update_frames())
            card.escape.connect(self.close_all)
            self.cards.append(card)
        self.place_cards()
        if mode == "windows":
            for scr in QGuiApplication.screens():
                g = scr.geometry()
                if any(QRect(*map(int, f.box)).intersects(g) for f in findings):
                    layer = FramesLayer(g, self.frame_items)
                    self.layers.append(layer)

    @staticmethod
    def _screen_for(box: Rect) -> Rect:
        center = QPointF(box[0] + box[2] / 2, box[1] + box[3] / 2).toPoint()
        scr = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
        g = scr.availableGeometry()
        return (g.x(), g.y(), g.width(), g.height())

    # ------------------------------------------------------------------ geometry
    def card_rect(self, card: Card) -> QRectF:
        """Card geometry in logical desktop coordinates."""
        if self.mode == "overlay" and self.overlay is not None:
            g = card.geometry()
            o = self.overlay.geometry().topLeft()
            return QRectF(g.translated(o))
        return QRectF(card.frameGeometry())

    def frame_items(self) -> list[tuple[QRectF, QRectF | None, str]]:
        out = []
        for f, card in zip(self.findings, self.cards, strict=True):
            if not card.isVisible() and not (self.mode == "overlay" and not card.isHidden()):
                continue
            out.append((QRectF(*f.box), self.card_rect(card), card.color))
        return out

    def place_cards(self) -> list[Rect]:
        for c in self.cards:
            c.adjustSize()
        sizes = [(c.width(), c.sizeHint().height()) for c in self.cards]
        rects = layout_cards([f.box for f in self.findings], sizes, self.screen_rect)
        for c, r in zip(self.cards, rects, strict=True):
            x, y = int(r[0]), int(r[1])
            if self.mode == "overlay" and self.overlay is not None:
                o = self.overlay.geometry().topLeft()
                c.move(x - o.x(), y - o.y())
            else:
                c.move(x, y)
        return rects

    # ------------------------------------------------------------------ lifecycle
    def show(self) -> None:
        if self.overlay is not None:
            self.overlay.showFullScreen() if self._wayland_fullscreen() else self.overlay.show()
            for c in self.cards:
                c.show()
            self.overlay.activateWindow()
            self.overlay.setFocus()
        else:
            for layer in self.layers:
                layer.show()
            for c in self.cards:
                c.show()
                c.raise_()
            if self.cards:
                self.cards[0].activateWindow()
        self.update_frames()

    @staticmethod
    def _wayland_fullscreen() -> bool:
        return QGuiApplication.platformName().startswith("wayland")

    def update_frames(self) -> None:
        for layer in self.layers:
            layer.update()
        if self.overlay is not None:
            self.overlay.update()

    def _card_closed(self, card: Card) -> None:
        self.update_frames()
        if all(c.isHidden() for c in self.cards):
            self.close_all()

    def close_all(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self.cards:
            c.close()
            c.deleteLater()
        for layer in self.layers:
            layer.close()
            layer.deleteLater()
        if self.overlay is not None:
            self.overlay.close()
            self.overlay.deleteLater()
        self.finished.emit()

    @property
    def is_open(self) -> bool:
        return not self._closed
