"""Synthetic test data: 'same photo, different display' augmentations and fake screenshots.

Used by atlas.eval (recognition / detection metrics) and by the tests.
"""

from __future__ import annotations

import glob
import io
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)

WORDS = ["печінка", "нирка", "серце", "легені", "тканина", "клітини", "некроз", "запалення", "судини", "строма", "епітелій", "ядро", "цитоплазма", "препарат", "забарвлення", "збільшення", "макропрепарат", "мікропрепарат", "тест", "питання", "відповідь", "варіант", "слайд", "liver", "kidney", "heart", "lung", "tissue", "cells", "necrosis", "inflammation", "slide", "question", "answer", "stain", "lecture", "Next", "Back", "Menu", "File", "Edit", "View", "Zoom", "100%", "Page", "Пошук", "Налаштування", "Зберегти"]


@lru_cache(maxsize=8)
def _font_path() -> str | None:
    for pat in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/**/DejaVuSans.ttf",
        "/usr/share/fonts/**/NotoSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    return None


def font(size: int) -> ImageFont.ImageFont:
    p = _font_path()
    if p:
        return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


# ----------------------------------------------------------------------------- display augmentation
@dataclass
class AugParams:
    scale: tuple[float, float] = (0.3, 2.0)
    crop: tuple[float, float] = (0.60, 0.95)  # fraction of the area kept
    jpeg: tuple[int, int] = (30, 80)
    rotate: float = 5.0
    perspective: float = 0.04
    brightness: tuple[float, float] = (0.75, 1.25)
    contrast: tuple[float, float] = (0.75, 1.3)
    gamma: tuple[float, float] = (0.75, 1.35)
    saturation: tuple[float, float] = (0.7, 1.3)
    channel_gain: float = 0.08  # per-channel colour cast (monitors/projectors)
    blur_p: float = 0.2
    min_side: int = 64


def _perspective_coeffs(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> list[float]:
    a = []
    for (x, y), (u, v) in zip(dst, src, strict=True):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array(src, dtype=np.float64).reshape(8)
    return np.linalg.solve(np.array(a, dtype=np.float64), b).tolist()


def display_augment(img: Image.Image, rng: np.random.Generator, p: AugParams | None = None) -> Image.Image:
    """The same photo shown differently: crop, rescale, small rotation/perspective, colour, JPEG."""
    p = p or AugParams()
    img = img.convert("RGB")
    w, h = img.size
    # crop 60-95% of the area at a random position
    frac = math.sqrt(rng.uniform(*p.crop))
    cw, ch = max(8, int(w * frac * rng.uniform(0.92, 1.08))), max(8, int(h * frac * rng.uniform(0.92, 1.08)))
    cw, ch = min(cw, w), min(ch, h)
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    # scale
    s = rng.uniform(*p.scale)
    nw, nh = max(p.min_side, int(cw * s)), max(p.min_side, int(ch * s))
    img = img.resize((nw, nh), Image.Resampling.BICUBIC if s > 1 else Image.Resampling.LANCZOS)
    # small rotation (filled with a neutral background, as a screen would show)
    fill = tuple(int(v) for v in rng.integers(200, 256, 3)) if rng.random() < 0.5 else (0, 0, 0)
    if p.rotate:
        img = img.rotate(rng.uniform(-p.rotate, p.rotate), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
    # mild perspective
    if p.perspective and rng.random() < 0.6:
        W, H = img.size
        d = p.perspective
        src = [(0, 0), (W, 0), (W, H), (0, H)]
        dst = [(x + rng.uniform(-d, d) * W, y + rng.uniform(-d, d) * H) for x, y in src]
        img = img.transform((W, H), Image.Transform.PERSPECTIVE, _perspective_coeffs(src, dst),
                            Image.Resampling.BICUBIC, fillcolor=fill)
    # photometric
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(*p.brightness))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(*p.contrast))
    img = ImageEnhance.Color(img).enhance(rng.uniform(*p.saturation))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = arr ** rng.uniform(*p.gamma)
    arr = arr * (1 + rng.uniform(-p.channel_gain, p.channel_gain, 3))[None, None, :]
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    if rng.random() < p.blur_p:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return jpeg(img, int(rng.integers(p.jpeg[0], p.jpeg[1] + 1)))


def jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ----------------------------------------------------------------------------- fake screenshots
@dataclass
class Screenshot:
    image: Image.Image
    boxes: list[Box] = field(default_factory=list)  # photo boxes in screenshot pixels
    labels: list[object] = field(default_factory=list)  # caller-provided label per box


def _rand_text(rng: np.random.Generator, n: int) -> str:
    return " ".join(rng.choice(WORDS, n))


def _overlaps(b: Box, others: list[Box], pad: int = 0) -> bool:
    for o in others:
        if b[0] < o[2] + pad and o[0] < b[2] + pad and b[1] < o[3] + pad and o[1] < b[3] + pad:
            return True
    return False


def _draw_ui(draw: ImageDraw.ImageDraw, rng: np.random.Generator, W: int, H: int, dark: bool) -> list[Box]:
    """Toolbar, sidebar, buttons, scrollbar. Returns boxes that photos must avoid."""
    taken: list[Box] = []
    bar_c = tuple(int(v) for v in (rng.integers(30, 70, 3) if dark else rng.integers(215, 245, 3)))
    th = int(rng.integers(28, 64))
    draw.rectangle((0, 0, W, th), fill=bar_c)
    taken.append((0, 0, W, th))
    x = 10
    f = font(int(rng.integers(12, 17)))
    txt_c = (230, 230, 230) if dark else (40, 40, 40)
    for _ in range(int(rng.integers(3, 9))):
        label = str(rng.choice(WORDS))
        bw = int(draw.textlength(label, font=f)) + 16
        if x + bw > W - 10:
            break
        draw.rounded_rectangle((x, 6, x + bw, th - 6), radius=5, outline=txt_c, width=1)
        draw.text((x + 8, (th - 16) // 2), label, fill=txt_c, font=f)
        x += bw + int(rng.integers(4, 14))
    if rng.random() < 0.5:
        sw = int(rng.integers(140, 280))
        side_c = tuple(int(v) for v in (rng.integers(40, 80, 3) if dark else rng.integers(225, 250, 3)))
        draw.rectangle((0, th, sw, H), fill=side_c)
        for k in range(int(rng.integers(5, 18))):
            draw.text((14, th + 14 + k * 26), _rand_text(rng, 2), fill=txt_c, font=f)
        taken.append((0, th, sw, H))
    # scrollbar
    draw.rectangle((W - 12, th, W, H), fill=(200, 200, 200) if not dark else (60, 60, 60))
    draw.rectangle((W - 11, th + 40, W - 1, th + 160), fill=(150, 150, 150))
    taken.append((W - 12, th, W, H))
    return taken


def fake_screenshot(
    rng: np.random.Generator,
    photos: list[Image.Image],
    size: tuple[int, int] = (1600, 1000),
    labels: list[object] | None = None,
    min_w: int = 140,
    max_w: int = 560,
    grid_p: float = 0.35,
    captions_p: float = 0.5,
    text_blocks: tuple[int, int] = (1, 5),
) -> Screenshot:
    """Compose a fake screenshot (UI chrome, text, captions) with the given photos placed on it."""
    W, H = size
    dark = rng.random() < 0.3
    bg = tuple(int(v) for v in (rng.integers(15, 50, 3) if dark else rng.integers(235, 256, 3)))
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)
    if rng.random() < 0.3:  # slide-like coloured content area
        c = tuple(int(v) for v in rng.integers(180, 256, 3))
        draw.rectangle((int(W * 0.1), int(H * 0.08), int(W * 0.95), int(H * 0.97)), fill=c)
    taken = _draw_ui(draw, rng, W, H, dark)
    content = (max(b[2] for b in taken if b[3] == H and b[0] == 0) if any(b[0] == 0 and b[3] == H for b in taken) else 0,
               max(b[3] for b in taken if b[1] == 0), W - 12, H)
    cx0, cy0, cx1, cy1 = content
    txt_c = (225, 225, 225) if dark else (30, 30, 30)
    shot = Screenshot(canvas)
    labels = labels if labels is not None else list(range(len(photos)))

    sizes = []
    for ph in photos:
        w = int(rng.uniform(min_w, max_w))
        ar = ph.height / ph.width
        h = int(w * ar)
        if h > 0.8 * (cy1 - cy0):
            h = int(0.8 * (cy1 - cy0))
            w = int(h / ar)
        sizes.append((max(40, w), max(40, h)))

    use_grid = len(photos) >= 2 and rng.random() < grid_p
    placed: list[Box] = []
    if use_grid:
        gap = int(rng.choice([0, 0, 2, 4, 8, 16]))
        cell_h = int(rng.uniform(150, 300))
        x = cx0 + int(rng.integers(10, 60))
        y = cy0 + int(rng.integers(10, 60))
        for (w, h) in sizes:
            w = int(w * cell_h / h)
            h = cell_h
            if x + w > cx1 - 10:
                x = cx0 + 20
                y += cell_h + gap + (24 if captions_p > 0 else 0)
            b = (x, y, x + w, y + h)
            if b[3] > cy1 - 5 or b[2] > cx1:
                placed.append(None)  # type: ignore[arg-type]
                continue
            placed.append(b)
            x += w + gap
    else:
        for (w, h) in sizes:
            for _ in range(200):
                if cx1 - cx0 - w - 20 <= 0 or cy1 - cy0 - h - 30 <= 0:
                    w, h = int(w * 0.8), int(h * 0.8)
                    continue
                x = int(rng.integers(cx0 + 10, cx1 - w - 10))
                y = int(rng.integers(cy0 + 10, cy1 - h - 30))
                b = (x, y, x + w, y + h)
                if not _overlaps(b, [p for p in placed if p], pad=int(rng.choice([2, 6, 20, 40]))):
                    placed.append(b)
                    break
                w, h = int(w * 0.95), int(h * 0.95)
            else:
                placed.append(None)  # type: ignore[arg-type]

    for ph, b, lab in zip(photos, placed, labels, strict=True):
        if b is None:
            continue
        canvas.paste(ph.convert("RGB").resize((b[2] - b[0], b[3] - b[1]), Image.Resampling.LANCZOS), b[:2])
        shot.boxes.append(b)
        shot.labels.append(lab)
        if rng.random() < captions_p:
            f = font(int(rng.integers(12, 18)))
            draw.text((b[0], b[3] + 4), _rand_text(rng, int(rng.integers(2, 6))), fill=txt_c, font=f)
        if use_grid and rng.random() < 0.4:  # panel letter
            f = font(22)
            draw.rectangle((b[0] + 4, b[1] + 4, b[0] + 28, b[1] + 30), fill=(255, 255, 255))
            draw.text((b[0] + 8, b[1] + 4), "ABCDEF"[len(shot.boxes) - 1], fill=(0, 0, 0), font=f)

    # text blocks in free space
    occupied = [b for b in placed if b] + taken
    for _ in range(int(rng.integers(*text_blocks)) if text_blocks[1] > text_blocks[0] else 0):
        f = font(int(rng.integers(13, 22)))
        lines = int(rng.integers(1, 7))
        bw, bh = int(rng.uniform(200, 600)), lines * (f.size + 6)
        for _ in range(30):
            if cx1 - bw - 10 <= cx0 + 10 or cy1 - bh - 10 <= cy0 + 10:
                break
            x = int(rng.integers(cx0 + 10, cx1 - bw - 10))
            y = int(rng.integers(cy0 + 10, cy1 - bh - 10))
            tb = (x, y, x + bw, y + bh)
            if not _overlaps(tb, occupied, pad=8):
                for k in range(lines):
                    draw.text((x, y + k * (f.size + 6)), _rand_text(rng, int(rng.integers(3, 9))), fill=txt_c, font=f)
                occupied.append(tb)
                break
    return shot


def sloppy_selection(box: Box, size: tuple[int, int], rng: np.random.Generator, margin: tuple[float, float] = (-0.03, 0.15)) -> Box:
    """A user-drawn selection around a photo: a bit larger (or slightly smaller) than the photo."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    m = [rng.uniform(*margin) for _ in range(4)]
    b = (int(x0 - m[0] * w), int(y0 - m[1] * h), int(x1 + m[2] * w), int(y1 + m[3] * h))
    return (max(0, b[0]), max(0, b[1]), min(size[0], b[2]), min(size[1], b[3]))


def screen_query(img: Image.Image, rng: np.random.Generator, p: AugParams | None = None) -> Image.Image:
    """Full 'same photo on screen' pipeline: display augmentation, pasted into a fake screenshot with UI
    and text, then cut out by a sloppy user selection."""
    aug = display_augment(img, rng, p)
    if rng.random() < 0.5:
        return aug
    # limit the size so it fits on the fake screen
    W, H = 1400, 900
    s = min(1.0, 0.7 * W / aug.width, 0.7 * H / aug.height)
    if s < 1:
        aug = aug.resize((max(32, int(aug.width * s)), max(32, int(aug.height * s))))
    shot = fake_screenshot(rng, [aug], size=(W, H), min_w=aug.width, max_w=aug.width + 1, grid_p=0.0)
    if not shot.boxes:
        return aug
    sel = sloppy_selection(shot.boxes[0], shot.image.size, rng)
    return jpeg(shot.image.crop(sel), int(rng.integers(60, 95)))
