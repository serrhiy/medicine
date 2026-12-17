"""Greedy placement of result cards next to their photos (pure geometry, no Qt).

Cards must not overlap each other nor any detected photo, must stay inside the screen, and should be
as close as possible to their own photo.  Coordinates are logical pixels (x, y, w, h).
"""

from __future__ import annotations

from collections.abc import Sequence

Rect = tuple[float, float, float, float]

PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#9a6324", "#808000", "#000075",
]


def color_for(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def intersects(a: Rect, b: Rect, margin: float = 0.0) -> bool:
    return (
        a[0] < b[0] + b[2] + margin
        and b[0] < a[0] + a[2] + margin
        and a[1] < b[1] + b[3] + margin
        and b[1] < a[1] + a[3] + margin
    )


def inside(a: Rect, bounds: Rect) -> bool:
    return a[0] >= bounds[0] and a[1] >= bounds[1] and a[0] + a[2] <= bounds[0] + bounds[2] and a[1] + a[3] <= bounds[1] + bounds[3]


def center(r: Rect) -> tuple[float, float]:
    return r[0] + r[2] / 2, r[1] + r[3] / 2


def _dist(a: Rect, b: Rect) -> float:
    """Gap between two rectangles (0 when touching/overlapping)."""
    dx = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]), 0)
    dy = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]), 0)
    return (dx * dx + dy * dy) ** 0.5


def _candidates(box: Rect, size: tuple[float, float], bounds: Rect, gap: float, step: float) -> list[Rect]:
    w, h = size
    x, y, bw, bh = box
    near = [
        (x + bw + gap, y),  # right, top-aligned
        (x - w - gap, y),  # left
        (x, y + bh + gap),  # below
        (x, y - h - gap),  # above
        (x + bw + gap, y + bh - h),  # right, bottom-aligned
        (x - w - gap, y + bh - h),
        (x + bw - w, y + bh + gap),
        (x + bw - w, y - h - gap),
    ]
    out = [(cx, cy, w, h) for cx, cy in near]
    # grid scan of the whole screen as a fallback, nearest first
    bx0, by0, bw_, bh_ = bounds
    grid = []
    gx = bx0
    while gx + w <= bx0 + bw_:
        gy = by0
        while gy + h <= by0 + bh_:
            grid.append((gx, gy, w, h))
            gy += step
        gx += step
    grid.sort(key=lambda r: _dist(r, box))
    return out + grid


def _clamp(r: Rect, bounds: Rect) -> Rect:
    x = min(max(r[0], bounds[0]), bounds[0] + bounds[2] - r[2])
    y = min(max(r[1], bounds[1]), bounds[1] + bounds[3] - r[3])
    return (x, y, r[2], r[3])


def layout_cards(
    boxes: Sequence[Rect],
    sizes: Sequence[tuple[float, float]],
    bounds: Rect,
    gap: float = 12.0,
    step: float = 24.0,
    margin: float = 4.0,
) -> list[Rect]:
    """Place one card per box. Larger photos are served first (they are harder to place around)."""
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] * boxes[i][3]))
    placed: dict[int, Rect] = {}
    for i in order:
        size = sizes[i]
        obstacles = list(boxes) + list(placed.values())
        choice = None
        for cand in _candidates(boxes[i], size, bounds, gap, step):
            if not inside(cand, bounds):
                continue
            if any(intersects(cand, o, margin) for o in obstacles):
                continue
            choice = cand
            break
        if choice is None:
            # no free space at all: avoid other cards at least, overlap photos other than its own
            for cand in _candidates(boxes[i], size, bounds, gap, step):
                c = _clamp(cand, bounds)
                if not any(intersects(c, o, margin) for o in placed.values()) and not intersects(c, boxes[i]):
                    choice = c
                    break
        if choice is None:  # crowded screen: the spot that hides the least of the other cards
            def overlap(r: Rect) -> float:
                return sum(max(0.0, min(r[0] + r[2], o[0] + o[2]) - max(r[0], o[0]))
                           * max(0.0, min(r[1] + r[3], o[1] + o[3]) - max(r[1], o[1])) for o in placed.values())
            cands = [_clamp(c, bounds) for c in _candidates(boxes[i], size, bounds, gap, step)]
            cands = [c for c in cands if not intersects(c, boxes[i])] or cands
            choice = min(cands, key=overlap) if cands else _clamp((boxes[i][0] + boxes[i][2] + gap, boxes[i][1], *size), bounds)
        placed[i] = choice
    return [placed[i] for i in range(len(boxes))]


def anchor_points(card: Rect, box: Rect) -> tuple[tuple[float, float], tuple[float, float]]:
    """Line from the card edge to the photo frame edge (closest points on both rectangles)."""
    cx, cy = center(card)
    bx, by = center(box)

    def clip_to(r: Rect, px: float, py: float) -> tuple[float, float]:
        return min(max(px, r[0]), r[0] + r[2]), min(max(py, r[1]), r[1] + r[3])

    a = clip_to(card, bx, by)
    b = clip_to(box, cx, cy)
    return a, b
