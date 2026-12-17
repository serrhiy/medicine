from __future__ import annotations

import random

import numpy as np
import pytest

from atlas.catalog import Catalog, Entry
from atlas.trainer import Quiz, QuizStats, weight
from atlas.ui.layout import anchor_points, inside, intersects, layout_cards


@pytest.mark.parametrize("seed", range(25))
def test_layout_no_overlaps_inside_screen(seed):
    rng = np.random.default_rng(seed)
    screen = (0.0, 0.0, 1920.0, 1080.0)
    boxes = []
    while len(boxes) < rng.integers(1, 6):
        w, h = rng.uniform(150, 450), rng.uniform(120, 350)
        b = (rng.uniform(0, 1920 - w), rng.uniform(0, 1080 - h), w, h)
        if not any(intersects(b, o, 10) for o in boxes):
            boxes.append(b)
    sizes = [(340.0, 90.0)] * len(boxes)
    cards = layout_cards(boxes, sizes, screen)
    for i, c in enumerate(cards):
        assert inside(c, screen)
        for j, d in enumerate(cards):
            if i != j:
                assert not intersects(c, d), (i, j)
        assert not intersects(c, boxes[i]), "card covers its own photo"
    # with reasonable free space no card covers any photo
    free = 1920 * 1080 - sum(b[2] * b[3] for b in boxes)
    if free > 3 * 340 * 90 * len(boxes):
        for c in cards:
            assert not any(intersects(c, b) for b in boxes)


def test_layout_prefers_right_of_photo():
    cards = layout_cards([(100.0, 100.0, 300.0, 200.0)], [(340.0, 90.0)], (0.0, 0.0, 1920.0, 1080.0))
    assert cards[0][0] >= 400 and abs(cards[0][1] - 100) < 1


def test_layout_photo_at_right_edge_goes_left():
    cards = layout_cards([(1600.0, 100.0, 300.0, 200.0)], [(340.0, 90.0)], (0.0, 0.0, 1920.0, 1080.0))
    assert cards[0][0] + 340 <= 1600


def test_anchor_points_on_edges():
    a, b = anchor_points((500.0, 100.0, 200.0, 80.0), (100.0, 100.0, 300.0, 200.0))
    assert a[0] == 500.0 and b[0] == 400.0


def _cat(n=8):
    es = [Entry(f"micro_{i:03d}", "micro", f"T{i}", images=[f"images/x{i}.png"], description="d") for i in range(n)]
    return Catalog(es)


def test_quiz_weights_prefer_mistakes():
    assert weight(0, 3, True) > weight(3, 0, True)
    assert weight(0, 0, False) > weight(5, 0, True)
    stats = QuizStats(":memory:")
    quiz = Quiz(_cat(), stats, "micro", rng=random.Random(0))
    for _ in range(5):
        stats.record("micro_001", "micro_002", "micro")  # always wrong
    for i in range(8):
        if i != 1:
            for _ in range(3):
                stats.record(f"micro_{i:03d}", f"micro_{i:03d}", "micro")
    picks = [quiz.next_question().entry.id for _ in range(300)]
    assert picks.count("micro_001") > 300 / 8 * 2  # shown much more often than uniform


def test_quiz_question_and_answer():
    stats = QuizStats(":memory:")
    quiz = Quiz(_cat(), stats, "micro", rng=random.Random(1))
    q = quiz.next_question()
    assert len(q.options) == 4 and q.entry in q.options
    assert len({o.id for o in q.options}) == 4
    assert quiz.answer(q, q.entry) is True
    wrong = next(o for o in q.options if o.id != q.entry.id)
    assert quiz.answer(q, wrong) is False
    assert stats.totals() == (2, 1)
    assert stats.most_missed()[0][0] == q.entry.id
