"""Result card (compact / expanded / training) and the frames-and-arrows layer."""

from __future__ import annotations

import html
import sys
from collections.abc import Callable

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..catalog import Catalog
from ..recognizer import Prediction, Recognition
from . import strings as S
from .layout import anchor_points

GREEN, YELLOW, GREY = "#2e9d4b", "#d4a017", "#8a8a8a"


def prob_color(prob: float, confident: bool, high: float = 0.85) -> str:
    if not confident:
        return GREY
    return GREEN if prob >= high else YELLOW


def fmt_prob(p: float) -> str:
    return f"{100 * p:.0f}%"


SUMMARY_CHARS = 110


def subtitle(e) -> str:
    """'Макро · H&E · № 120, 121 у списку' (HTML)."""
    parts = [S.KIND_NAMES.get(e.kind, e.kind)]
    if e.stain:
        parts.append(html.escape(e.stain))
    if e.exam:
        parts.append(S.EXAM_NUMBERS.format(nums=", ".join(map(str, e.exam))))
    return " · ".join(parts)


def _paras(text: str) -> str:
    return "".join(f"<p style='margin:0 0 5px 0'>{html.escape(t)}</p>" for t in text.split("\n") if t.strip())


def details_html(e) -> str:
    """Full text for the expanded card: description, workbook explanations, sources."""
    out = [_paras(e.description)] if e.description else []
    notes = [n for n in e.workbook_notes if n.strip() and n.strip() not in e.description]
    if notes:
        out.append(f"<p style='margin:8px 0 3px 0; color:#6a2b8a'><b>{S.WORKBOOK_NOTES}</b></p>")
        out += [_paras(n) for n in notes]
    src = []
    if e.source_pages:
        src.append(S.ATLAS_PAGES.format(pages=", ".join(map(str, e.source_pages))))
    src += e.sources
    if src:
        out.append("<p style='margin:8px 0 0 0; color:#888; font-size:11px'>" + html.escape("; ".join(src)) + "</p>")
    return "".join(out) or "<i>—</i>"


class Card(QFrame):
    """One recognised photo. Click toggles details; drag moves; × closes this card."""

    closed = Signal(object)
    moved = Signal(object)
    escape = Signal()

    def __init__(
        self,
        recognition: Recognition,
        catalog: Catalog,
        color: str,
        training: bool = False,
        reveal_seconds: int = 0,
        width: int = 340,
        top_level: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.recognition = recognition
        self.catalog = catalog
        self.color = color
        self.training = training
        self.revealed = not training
        self.expanded = False
        self.shown_index = 0  # which of the top-3 predictions is displayed
        self._press: QPointF | None = None
        self._dragging = False
        self.setObjectName("card")
        if top_level:
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
            # Qt.Tool windows hide when the app is inactive on macOS
            flags |= Qt.WindowType.Window if sys.platform == "darwin" else Qt.WindowType.Tool
            self.setWindowFlags(flags)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setFixedWidth(width)
        self.setStyleSheet(
            f"""
            QFrame#card {{ background: #ffffff; border: 3px solid {color}; border-radius: 10px; }}
            QLabel {{ color: #1d1d1d; }}
            QLabel#title {{ font-weight: 600; font-size: 14px; }}
            QLabel#prob {{ font-weight: 700; font-size: 14px; padding: 1px 6px; border-radius: 6px; color: white; }}
            QLabel#meta {{ color: #6a2b8a; font-size: 12px; }}
            QLabel#summary {{ color: #333; font-size: 12px; }}
            QLabel#sub {{ color: #555; font-size: 12px; }}
            QLabel#hint {{ color: #777; font-size: 11px; }}
            QPushButton#close {{ border: none; font-size: 16px; color: #666; padding: 0 4px; }}
            QPushButton#close:hover {{ color: #c00; }}
            QPushButton#alt {{ text-align: left; border: 1px solid #ddd; border-radius: 5px; padding: 3px 6px; background: #fafafa; }}
            QPushButton#alt:hover {{ background: #eef4ff; }}
            QTextBrowser {{ border: 1px solid #e6e6e6; border-radius: 6px; background: #fcfcfc; font-size: 12px; }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 8, 8)
        root.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.dot = QLabel("●")
        self.dot.setStyleSheet(f"color: {color}; font-size: 16px;")
        self.title = QLabel()
        self.title.setObjectName("title")
        self.title.setWordWrap(True)
        self.title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.prob = QLabel()
        self.prob.setObjectName("prob")
        self.close_btn = QPushButton("×")
        self.close_btn.setObjectName("close")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self._close_clicked)
        head.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignTop)
        head.addWidget(self.title, 1)
        head.addWidget(self.prob, 0, Qt.AlignmentFlag.AlignTop)
        head.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(head)
        # compact info: kind · stain · exam numbers, then the start of the description
        self.sub = QLabel()
        self.sub.setObjectName("sub")
        self.sub.setWordWrap(True)
        self.summary = QLabel()
        self.summary.setObjectName("summary")
        self.summary.setWordWrap(True)
        root.addWidget(self.sub)
        root.addWidget(self.summary)

        # training: thumbnail + reveal button first
        self.train_box = QWidget()
        tl = QVBoxLayout(self.train_box)
        tl.setContentsMargins(0, 0, 0, 0)
        self.train_thumb = QLabel()
        self.train_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reveal_btn = QPushButton(S.SHOW_ANSWER)
        self.reveal_btn.clicked.connect(self.reveal)
        tl.addWidget(self.train_thumb)
        tl.addWidget(self.reveal_btn)
        root.addWidget(self.train_box)

        # details (expanded)
        self.details = QWidget()
        dl = QVBoxLayout(self.details)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(5)
        self.meta = QLabel()
        self.meta.setObjectName("meta")
        self.meta.setWordWrap(True)
        self.thumb = QLabel()
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.desc = QTextBrowser()
        self.desc.setOpenExternalLinks(False)
        self.desc.setMinimumHeight(90)
        self.desc.setMaximumHeight(320)
        self.alt_label = QLabel(S.ALTERNATIVES)
        self.alt_label.setObjectName("hint")
        self.alt_box = QVBoxLayout()
        self.alt_box.setSpacing(3)
        dl.addWidget(self.meta)
        dl.addWidget(self.thumb)
        dl.addWidget(self.desc)
        dl.addWidget(self.alt_label)
        dl.addLayout(self.alt_box)
        root.addWidget(self.details)
        self.hint = QLabel()
        self.hint.setObjectName("hint")
        root.addWidget(self.hint)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._timer: QTimer | None = None
        if training and reveal_seconds > 0:
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self.reveal)
            self._timer.start(reveal_seconds * 1000)
        self.refresh()

    # ------------------------------------------------------------------ content
    @property
    def prediction(self) -> Prediction | None:
        top = self.recognition.top
        return top[self.shown_index] if top else None

    def title_text(self) -> str:
        p = self.prediction
        if p is None:
            return S.NOT_SURE
        if self.shown_index == 0 and not self.recognition.confident:
            return f"{S.NOT_SURE}: {p.title}?"
        return p.title

    def refresh(self) -> None:
        p = self.prediction
        confident = self.recognition.confident and self.shown_index == 0
        show_answer = self.revealed
        self.train_box.setVisible(not show_answer)
        self.title.setVisible(True)
        self.prob.setVisible(show_answer and p is not None)
        if not show_answer:
            self.title.setText("?")
            self._set_thumb(self.train_thumb, p.ref_image if p else "", 300, 180)
        else:
            self.title.setText(self.title_text())
            if p is not None:
                c = prob_color(p.probability, confident)
                self.prob.setText(fmt_prob(p.probability))
                self.prob.setStyleSheet(f"background: {c};")
                self.prob.setToolTip(S.EXACT if p.exact_match else "")
        self.details.setVisible(show_answer and self.expanded and p is not None)
        e = self.catalog.get(p.id) if (show_answer and p is not None) else None
        self.sub.setVisible(e is not None)
        self.summary.setVisible(e is not None and not self.expanded and bool(self._summary_text(e)))
        if e is not None:
            self.sub.setText(subtitle(e))
            self.summary.setText(html.escape(self._summary_text(e)))
        self.hint.setVisible(show_answer and not self.expanded and (self.summary.isHidden() or bool(p and p.exact_match)))
        self.setToolTip("клік — деталі" if show_answer and not self.expanded else "")
        self.hint.setText("клік — деталі" + (" · ✓ " + S.EXACT if p and p.exact_match else ""))
        if show_answer and self.expanded and p is not None:
            self._fill_details(p)
        self.adjustSize()
        self.moved.emit(self)

    @staticmethod
    def _summary_text(e) -> str:
        text = " ".join((e.description or "\n".join(e.workbook_notes)).split())
        return text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS].rsplit(" ", 1)[0] + "…"

    def _fill_details(self, p: Prediction) -> None:
        e = self.catalog.get(p.id)
        meta = []
        aliases = [a for a in e.aliases if a != e.title]
        if aliases:
            meta.append("<i>" + html.escape(" · ".join(aliases)[:200]) + "</i>")
        if e.also_named:
            meta.append(f"<span style='color:#555'>{S.ALSO_NAMED}: " + html.escape(" · ".join(e.also_named)) + "</span>")
        if e.section:
            meta.append(f"<span style='color:#777'>{S.SECTION}: {html.escape(e.section)}</span>")
        self.meta.setText("<br>".join(meta))
        self.meta.setVisible(bool(meta))
        self._set_thumb(self.thumb, p.ref_image, 300, 160)
        self.desc.setHtml(details_html(e))
        while self.alt_box.count():
            w = self.alt_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        for i, alt in enumerate(self.recognition.top):
            if i == self.shown_index:
                continue
            b = QPushButton(f"{alt.title}  —  {fmt_prob(alt.probability)}")
            b.setObjectName("alt")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=i: self.show_prediction(k))
            self.alt_box.addWidget(b)
        self.alt_label.setVisible(len(self.recognition.top) > 1)

    @staticmethod
    def _set_thumb(label: QLabel, path: str, w: int, h: int) -> None:
        pm = QPixmap(path) if path else QPixmap()
        if pm.isNull():
            label.clear()
            label.setVisible(False)
            return
        label.setPixmap(pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        label.setVisible(True)

    # ------------------------------------------------------------------ actions
    def reveal(self) -> None:
        if self._timer:
            self._timer.stop()
        self.revealed = True
        self.refresh()

    def toggle(self) -> None:
        if not self.revealed:
            return
        self.expanded = not self.expanded
        self.refresh()

    def show_prediction(self, k: int) -> None:
        self.shown_index = k
        self.expanded = True
        self.refresh()

    def _close_clicked(self) -> None:
        self.hide()
        self.closed.emit(self)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.key() == Qt.Key.Key_Escape:
            self.escape.emit()
            return
        super().keyPressEvent(ev)

    # ------------------------------------------------------------------ drag / click
    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._press = ev.globalPosition()
            self._origin = self.pos()
            self._dragging = False
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._press is not None:
            d = ev.globalPosition() - self._press
            if not self._dragging and (abs(d.x()) + abs(d.y())) > 5:
                self._dragging = True
            if self._dragging:
                self.move(self._origin + QPoint(int(d.x()), int(d.y())))
                self.moved.emit(self)
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self._press is not None:
            if not self._dragging:
                self.toggle()
            self._press = None
            self._dragging = False
        super().mouseReleaseEvent(ev)


def paint_frames(
    p: QPainter,
    items: list[tuple[QRectF, QRectF | None, str]],
) -> None:
    """Draw coloured frames around photos and arrows from each card to its frame."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for box, card, color in items:
        c = QColor(color)
        pen = QPen(c, 3)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)
        if card is None:
            continue
        a, b = anchor_points(
            (card.x(), card.y(), card.width(), card.height()), (box.x(), box.y(), box.width(), box.height())
        )
        pa, pb = QPointF(*a), QPointF(*b)
        p.setPen(QPen(c, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(pa, pb)
        # arrow head at the frame
        v = pb - pa
        n = (v.x() ** 2 + v.y() ** 2) ** 0.5
        if n > 1:
            ux, uy = v.x() / n, v.y() / n
            size = 11
            left = QPointF(pb.x() - size * ux + size * 0.5 * uy, pb.y() - size * uy - size * 0.5 * ux)
            right = QPointF(pb.x() - size * ux - size * 0.5 * uy, pb.y() - size * uy + size * 0.5 * ux)
            path = QPainterPath(pb)
            path.lineTo(left)
            path.lineTo(right)
            path.closeSubpath()
            p.setBrush(c)
            p.drawPath(path)
            p.setBrush(Qt.BrushStyle.NoBrush)


class FramesLayer(QWidget):
    """Transparent, click-through top-level window over one screen: frames + arrows (X11/macOS)."""

    def __init__(self, geometry: QRect, provider: Callable[[], list[tuple[QRectF, QRectF | None, str]]]):
        super().__init__(None)
        self.provider = provider
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | (Qt.WindowType.Window if sys.platform == "darwin" else Qt.WindowType.Tool)
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setGeometry(geometry)

    def paintEvent(self, ev) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        off = QPointF(self.geometry().topLeft())
        items = []
        for box, card, color in self.provider():
            items.append((box.translated(-off), card.translated(-off) if card is not None else None, color))
        paint_frames(p, items)
        p.end()
