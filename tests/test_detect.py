from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from atlas import synth
from atlas.detect import detect, iou, match_boxes, synthetic_screens


def test_text_only_screen_has_no_photos():
    im = Image.new("RGB", (1200, 800), "white")
    d = ImageDraw.Draw(im)
    f = synth.font(16)
    for k in range(30):
        d.text((40, 20 + k * 25), f"Гіпертрофія міокарда лівого шлуночка — питання тесту № {k}", fill="black", font=f)
    d.rectangle((900, 100, 1100, 140), outline="gray")
    assert detect(im) == []


def test_two_touching_photos_are_split(catalog):
    a = Image.open(catalog.image_path(catalog.entries[0].images[0])).convert("RGB").resize((300, 220))
    b = Image.open(catalog.image_path(catalog.find("Лейкоплакія язика", "micro")[0].images[0])).convert("RGB").resize((300, 220))
    im = Image.new("RGB", (1000, 600), (245, 245, 245))
    im.paste(a, (100, 150))
    im.paste(b, (400, 150))  # touching, no gap
    boxes = detect(im)
    gt = [(100, 150, 400, 370), (400, 150, 700, 370)]
    assert len(match_boxes(boxes, gt, 0.7)) == 2, boxes


def test_detection_quality_regression(catalog):
    """Synthetic screenshots with 1-6 photos: precision/recall at IoU>=0.5 must stay high."""
    shots = synthetic_screens(catalog, 40, seed=99)
    tp = fp = fn = 0
    for s in shots:
        p = detect(s.image)
        m = match_boxes(p, s.boxes)
        tp += len(m)
        fp += len(p) - len(m)
        fn += len(s.boxes) - len(m)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    assert precision >= 0.88 and recall >= 0.85, (precision, recall)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (10, 10, 20, 20)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_detect_scales_coordinates_back(catalog):
    big = Image.new("RGB", (3840, 2160), (250, 250, 250))
    ph = Image.open(catalog.image_path(catalog.entries[3].images[0])).convert("RGB").resize((800, 600))
    big.paste(ph, (1000, 700))
    boxes = detect(big)
    assert len(boxes) == 1 and iou(boxes[0], (1000, 700, 1800, 1300)) > 0.9


def test_noisy_background_gradient_not_photo():
    # smooth UI gradient (as on macOS toolbars) must not be detected
    g = np.tile(np.linspace(200, 240, 1200, dtype=np.float32), (800, 1))
    im = Image.fromarray(np.stack([g, g, g], -1).astype(np.uint8))
    assert detect(im) == []
