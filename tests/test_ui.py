"""UI tests (pytest-qt, QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QRectF, Qt

from atlas import synth
from atlas.grabber import MonitorShot, ScreenGrabber
from atlas.recognizer import Prediction, Recognition
from atlas.ui.cards import Card
from atlas.ui.layout import anchor_points, intersects
from atlas.ui.results import ResultSession

pytestmark = pytest.mark.gui


def _recognition(catalog, confident=True, probs=(0.91, 0.05, 0.02), kind="micro"):
    es = [e for e in catalog.of_kind(kind) if e.stain][:3]
    top = [Prediction(e.id, e.title, e.kind, p, exact_match=(i == 0), score=0.8,
                      ref_image=str(catalog.image_path(e.images[0]))) for i, (e, p) in enumerate(zip(es, probs, strict=True))]
    return Recognition(top, confident)


def test_card_compact_and_expanded(qtbot, catalog):
    rec = _recognition(catalog)
    card = Card(rec, catalog, "#e6194b", top_level=False)
    qtbot.addWidget(card)
    card.show()
    assert card.title.text() == rec.top[0].title
    assert card.prob.text() == "91%" and card.prob.isVisible()
    assert not card.details.isVisible()
    e = catalog.get(rec.top[0].id)
    # compact card already says what kind of specimen it is, the stain and the start of the description
    assert card.sub.isVisible() and "Мікро" in card.sub.text() and e.stain in card.sub.text()
    assert card.summary.isVisible() and e.description.split()[0] in card.summary.text()
    qtbot.mouseClick(card, Qt.MouseButton.LeftButton, pos=QPoint(20, 20))
    assert card.expanded and card.details.isVisible() and not card.summary.isVisible()
    assert e.description[:30] in card.desc.toPlainText()
    assert "Атлас, с." in card.desc.toPlainText()
    assert not card.thumb.pixmap().isNull()
    # alternatives are clickable and switch the shown entry
    alts = [card.alt_box.itemAt(i).widget() for i in range(card.alt_box.count())]
    assert len(alts) == 2 and rec.top[1].title in alts[0].text()
    alts[0].click()
    assert card.title.text() == rec.top[1].title


def test_card_shows_exam_numbers_and_workbook_notes(qtbot, catalog):
    from dataclasses import replace

    from atlas.catalog import Catalog

    e = next(e for e in catalog.of_kind("micro") if e.stain)
    e2 = replace(e, exam=[12, 13], section="Хвороби серця", workbook_notes=["1. Зона некрозу"],
                 sources=["РЗ «3.3», с. 5"])
    cat = Catalog([e2 if x.id == e.id else x for x in catalog.entries], catalog.root)
    rec = Recognition([Prediction(e.id, e.title, e.kind, 0.9, score=0.8)], True)
    card = Card(rec, cat, "#e6194b", top_level=False)
    qtbot.addWidget(card)
    card.show()
    assert "№ 12, 13 у списку" in card.sub.text()
    card.toggle()
    text = card.desc.toPlainText()
    assert "Зона некрозу" in text and "РЗ «3.3», с. 5" in text and "Хвороби серця" in card.meta.text()


def test_card_not_sure(qtbot, catalog):
    card = Card(_recognition(catalog, confident=False, probs=(0.31, 0.2, 0.1)), catalog, "#3cb44b", top_level=False)
    qtbot.addWidget(card)
    card.show()
    assert card.title.text().startswith("Не впевнений")
    assert "8a8a8a" in card.prob.styleSheet()


def test_training_mode_hides_answer(qtbot, catalog):
    rec = _recognition(catalog)
    card = Card(rec, catalog, "#4363d8", training=True, top_level=False)
    qtbot.addWidget(card)
    card.show()
    assert card.title.text() == "?"
    assert not card.prob.isVisible() and not card.details.isVisible()
    assert not card.sub.isVisible() and not card.summary.isVisible()  # no hints before the answer
    assert card.train_thumb.isVisible() and card.reveal_btn.isVisible()
    qtbot.mouseClick(card.reveal_btn, Qt.MouseButton.LeftButton)
    assert card.title.text() == rec.top[0].title and card.prob.isVisible()


def test_training_timer_reveals(qtbot, catalog):
    card = Card(_recognition(catalog), catalog, "#4363d8", training=True, reveal_seconds=1, top_level=False)
    qtbot.addWidget(card)
    card.show()
    qtbot.waitUntil(lambda: card.revealed, timeout=3000)


@pytest.mark.parametrize("mode", ["windows", "overlay"])
def test_escape_closes_everything(qtbot, catalog, mode):
    from atlas.pipeline import Finding

    findings = [Finding((50, 50, 200, 150), _recognition(catalog), (0, 0, 1, 1)),
                Finding((400, 300, 200, 150), _recognition(catalog), (0, 0, 1, 1))]
    bg = Image.new("RGB", (800, 600), "white")
    sess = ResultSession(findings, catalog, mode=mode, screen_rect=(0, 0, 800, 600), background=bg)
    sess.show()
    target = sess.overlay if mode == "overlay" else sess.cards[0]
    with qtbot.waitSignal(sess.finished, timeout=2000):
        qtbot.keyClick(target, Qt.Key.Key_Escape)
    assert not sess.is_open


def test_close_one_card(qtbot, catalog):
    from atlas.pipeline import Finding

    findings = [Finding((50, 50, 200, 150), _recognition(catalog), (0, 0, 1, 1)),
                Finding((400, 300, 200, 150), _recognition(catalog), (0, 0, 1, 1))]
    sess = ResultSession(findings, catalog, mode="windows", screen_rect=(0, 0, 800, 600))
    sess.show()
    qtbot.mouseClick(sess.cards[0].close_btn, Qt.MouseButton.LeftButton)
    assert sess.is_open and sess.cards[0].isHidden() and sess.cards[1].isVisible()
    assert len(sess.frame_items()) == 1
    with qtbot.waitSignal(sess.finished, timeout=2000):
        qtbot.mouseClick(sess.cards[1].close_btn, Qt.MouseButton.LeftButton)


def test_frames_layer_is_click_through(qtbot, catalog):
    from atlas.pipeline import Finding

    sess = ResultSession([Finding((50, 50, 200, 150), _recognition(catalog), (0, 0, 1, 1))], catalog,
                         mode="windows", screen_rect=(0, 0, 800, 600))
    sess.show()
    assert sess.layers, "frames layer created"
    layer = sess.layers[0]
    assert layer.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert layer.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    sess.close_all()


def test_card_drag_moves_and_arrow_follows(qtbot, catalog):
    from atlas.pipeline import Finding

    sess = ResultSession([Finding((50, 50, 200, 150), _recognition(catalog), (0, 0, 1, 1))], catalog,
                         mode="overlay", screen_rect=(0, 0, 800, 600), background=Image.new("RGB", (800, 600)))
    sess.show()
    card = sess.cards[0]
    before = sess.frame_items()[0][1]
    qtbot.mousePress(card, Qt.MouseButton.LeftButton, pos=QPoint(30, 10))
    qtbot.mouseMove(card, QPoint(90, 70))
    qtbot.mouseRelease(card, Qt.MouseButton.LeftButton, pos=QPoint(90, 70))
    after = sess.frame_items()[0][1]
    assert (after.x(), after.y()) != (before.x(), before.y())
    assert not card.expanded, "a drag is not a click"
    sess.close_all()


# --------------------------------------------------------------------------- end-to-end with a mocked grabber
class FakeGrabber(ScreenGrabber):
    name = "fake"

    def __init__(self, shots):
        self.shots = shots

    def grab(self, interactive=False):
        return self.shots


@pytest.fixture(scope="module")
def recognizer(catalog):
    from atlas.recognizer import Recognizer

    return Recognizer.from_config(catalog)


def _screen_with(catalog, entries, seed=0, size=(1600, 1200)):
    rng = np.random.default_rng(seed)
    photos = [Image.open(catalog.image_path(e.images[0])).convert("RGB") for e in entries]
    return synth.fake_screenshot(rng, photos, size=size, labels=[e.id for e in entries], min_w=300, max_w=420,
                                 grid_p=0.0, captions_p=0.5)


def _controller(catalog, recognizer, shots, overlay):
    from atlas.app import Controller
    from atlas.config import platform_defaults

    ctl = Controller(catalog, lambda: recognizer, FakeGrabber(shots), platform_defaults(), overlay_mode=overlay)
    ctl.recognizer = recognizer
    return ctl


@pytest.mark.parametrize("overlay", [False, True], ids=["windows", "wayland-overlay"])
def test_e2e_select_region_names_photo(qtbot, catalog, recognizer, overlay):
    entry = catalog.find("Тигрове серце", "macro")[0]
    shot_img = _screen_with(catalog, [entry], seed=3)
    # HiDPI: the screenshot has 2x physical pixels for an 800x600 logical screen
    shot = MonitorShot(shot_img.image, (0.0, 0.0, 800.0, 600.0), 2.0, "offscreen")
    ctl = _controller(catalog, recognizer, [shot], overlay)
    ctl.start_select()
    assert ctl.selection is not None
    win = ctl.selection.windows[0]
    x0, y0, x1, y1 = shot_img.boxes[0]
    # drag a sloppy rectangle around the photo, in logical coordinates
    a = QPoint(int(x0 / 2) - 10, int(y0 / 2) - 10)
    b = QPoint(int(x1 / 2) + 12, int(y1 / 2) + 25)
    qtbot.mousePress(win, Qt.MouseButton.LeftButton, pos=a)
    qtbot.mouseMove(win, b)
    qtbot.mouseRelease(win, Qt.MouseButton.LeftButton, pos=b)
    qtbot.waitUntil(lambda: bool(ctl.sessions), timeout=30000)
    sess = ctl.sessions[0]
    assert len(sess.cards) == 1
    card = sess.cards[0]
    assert card.recognition.top[0].id == entry.id
    assert entry.title in card.title.text()
    assert card.prob.text().endswith("%")
    # the frame is around the photo in logical coordinates
    fbox = sess.findings[0].box
    assert abs(fbox[0] - x0 / 2) < 8 and abs(fbox[1] - y0 / 2) < 8
    ctl.close_results()


def test_e2e_multiple_photos_fullscreen(qtbot, catalog, recognizer):
    entries = [catalog.find(t, k)[0] for t, k in [("Тигрове серце", "macro"), ("Лейкоплакія язика", "micro"),
                                                   ("Гідронефроз", "macro"), ("Лімфома Беркіта", "micro")]]
    # 1280x800 logical (2x HiDPI): the smallest common laptop screen; cards show 3 lines of info
    scr = _screen_with(catalog, entries, seed=11, size=(2560, 1600))
    assert len(scr.boxes) == 4
    shot = MonitorShot(scr.image, (0.0, 0.0, 1280.0, 800.0), 2.0, "offscreen")
    ctl = _controller(catalog, recognizer, [shot], overlay=True)
    ctl.start_fullscreen()
    qtbot.waitUntil(lambda: bool(ctl.sessions), timeout=60000)
    sess = ctl.sessions[0]
    assert len(sess.cards) == len(scr.boxes)
    items = sess.frame_items()
    photo_boxes = [f.box for f in sess.findings]
    gt_logical = [(b[0] / 2, b[1] / 2, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2) for b in scr.boxes]
    named = 0
    for (box, card_rect, color), f, card in zip(items, sess.findings, sess.cards, strict=True):
        # each card is attached to its own frame: the arrow ends on the frame
        a, b = anchor_points((card_rect.x(), card_rect.y(), card_rect.width(), card_rect.height()),
                             (box.x(), box.y(), box.width(), box.height()))
        assert QRectF(box).adjusted(-1, -1, 1, 1).contains(*b)
        assert card.color == color
        assert card.prob.text().endswith("%")
        # which ground-truth photo is this frame?
        j = int(np.argmax([_iou(f.box, g) for g in gt_logical]))
        assert _iou(f.box, gt_logical[j]) > 0.5
        named += card.recognition.top[0].id == scr.labels[j]
    assert named >= 3
    rects = [(r.x(), r.y(), r.width(), r.height()) for _, r, _ in items]
    for i, r in enumerate(rects):
        for j, q in enumerate(rects):
            if i != j:
                assert not intersects(r, q), "cards overlap each other"
        for pb in photo_boxes:
            assert not intersects(r, pb), "card covers a photo"
    assert len({c.color for c in sess.cards}) == len(sess.cards)
    ctl.close_results()


def _iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def test_quiz_window(qtbot, catalog, tmp_path):
    import random

    from atlas.trainer import Quiz, QuizStats
    from atlas.ui.quiz import QuizWindow

    quiz = Quiz(catalog, QuizStats(tmp_path / "q.sqlite"), "micro", rng=random.Random(0))
    w = QuizWindow(quiz)
    qtbot.addWidget(w)
    w.show()
    assert len(w.option_buttons) == 4 and not w.image.pixmap().isNull()
    right = w.question.options.index(w.question.entry)
    assert w.choose(w.question.entry, w.option_buttons[right]) is True
    assert "Правильно" in w.feedback.text()
    w.next()
    wrong = next(i for i, o in enumerate(w.question.options) if o.id != w.question.entry.id)
    assert w.choose(w.question.options[wrong], w.option_buttons[wrong]) is False
    assert quiz.stats.totals() == (2, 1)
