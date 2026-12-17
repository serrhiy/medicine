"""Capture -> (selection) -> detection -> batched recognition, without any Qt dependency."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from PIL import Image

from .detect import detect
from .grabber import MonitorShot, image_to_logical, logical_to_image
from .recognizer import Recognition, Recognizer

log = logging.getLogger("atlas.pipeline")

PixBox = tuple[int, int, int, int]
Rect = tuple[float, float, float, float]


@dataclass
class Finding:
    box: Rect  # logical desktop coordinates
    recognition: Recognition
    pixel_box: PixBox  # in the monitor image


def regions_in_selection(crop: Image.Image) -> list[PixBox]:
    """Photos inside a user selection. No photo found -> the whole selection is the query."""
    w, h = crop.size
    boxes = detect(crop)
    if not boxes:
        return [(0, 0, w, h)]
    return boxes


def analyze(
    shot: MonitorShot,
    recognizer: Recognizer,
    mode: str = "both",
    rect: Rect | None = None,
    detect_all: bool = False,
) -> list[Finding]:
    """rect=None: the whole monitor.  detect_all=True: only detected photos are recognised
    (full-screen mode); otherwise the selection itself is used when nothing is detected."""
    if rect is None:
        px = (0, 0, *shot.image.size)
    else:
        px = logical_to_image(shot, rect)
    if px[2] - px[0] < 8 or px[3] - px[1] < 8:
        return []
    crop = shot.image.crop(px)
    boxes = detect(crop) if detect_all else regions_in_selection(crop)
    if not boxes:
        return []
    recs = recognizer.recognize_batch([crop.crop(b) for b in boxes], mode)
    out = []
    for b, r in zip(boxes, recs, strict=True):
        out.append(Finding(image_to_logical(shot, b, offset=px[:2]), r,
                           (b[0] + px[0], b[1] + px[1], b[2] + px[0], b[3] + px[1])))
    log.info("analyze: %d photo(s): %s", len(out), [(f.recognition.top[0].title if f.recognition.top else None) for f in out])
    return out
