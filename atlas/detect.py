"""Find photographs on a screenshot (classical OpenCV, no learned model).

Idea: everything a GUI draws itself (backgrounds, panels, buttons) is perfectly flat, while photos
(organs, histology) always have texture / sensor + JPEG noise.  So:
  1. mark "busy" pixels (local max-min > a small tolerance), at a reduced resolution;
  2. close small gaps, take connected components and their bounding boxes;
  3. split boxes that contain several photos touching each other along straight full-length seams;
  4. reject text blocks (dominant background colour, few colours, low saturation, horizontal strokes)
     and tiny / non-rectangular blobs; merge overlapping boxes (NMS).
Coordinates are returned in the pixels of the input screenshot.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("atlas.detect")

Box = tuple[int, int, int, int]


@dataclass
class DetectParams:
    work_side: int = 1000  # analysis resolution (longest side)
    flat_tol: int = 2  # max-min in a 3x3 window <= this = GUI-flat
    close_px: int = 3  # morphological closing (at work resolution)
    min_side_px: int = 48  # minimal photo side in screenshot pixels
    min_area_frac: float = 0.002  # of the screenshot area
    min_fill: float = 0.55  # busy-pixel fill of the box
    max_dominant: float = 0.6  # share of the most frequent colour (text blocks are mostly background)
    min_colors: int = 20  # distinct quantised colours (H&E sections have a narrow palette: ~40-60)
    seam_ratio: float = 3.0  # a split seam must be this much stronger than the median column/row
    nms_iou: float = 0.3


def _busy_mask(arr: np.ndarray, tol: int) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    mx = cv2.dilate(arr, k)
    mn = cv2.erode(arr, k)
    rng = (mx.astype(np.int16) - mn.astype(np.int16)).max(axis=2)
    return (rng > tol).astype(np.uint8)


def _text_like(patch: np.ndarray, p: DetectParams) -> tuple[bool, dict]:
    """Heuristics on an RGB patch: is it text/UI rather than a photo?"""
    q = (patch // 16).astype(np.int32)
    codes = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    vals, counts = np.unique(codes, return_counts=True)
    dominant = counts.max() / codes.size
    n_colors = int((counts > codes.size * 0.0005).sum())
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    sat = float(hsv[..., 1].mean())
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # text: strong horizontal stroke structure -> many short high-contrast runs, mostly two tones
    hist = np.bincount(gray.ravel() // 32, minlength=8) / gray.size
    two_tone = float(np.sort(hist)[-2:].sum())
    feats = {"dominant": float(dominant), "colors": n_colors, "sat": sat, "two_tone": two_tone}
    is_text = dominant > p.max_dominant or n_colors < p.min_colors or (sat < 18 and two_tone > 0.85 and dominant > 0.3)
    return is_text, feats


def _split_box(busy: np.ndarray, gray: np.ndarray, box: Box, p: DetectParams, depth: int = 0) -> list[Box]:
    """Recursively split a box along full-length seams (gaps or strong straight edges)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    min_side = 24
    if depth > 4 or (w < 2 * min_side and h < 2 * min_side):
        return [box]
    sub = busy[y0:y1, x0:x1].astype(np.float32)
    g = gray[y0:y1, x0:x1].astype(np.float32)
    best = None
    for axis in (0, 1):  # 0: vertical seam (split x), 1: horizontal seam (split y)
        length = w if axis == 0 else h
        if length < 2 * min_side:
            continue
        # (a) gap: a column/row with almost no busy pixels
        occ = sub.mean(axis=axis)  # per column (axis=0) / per row
        # (b) straight edge: strong gradient consistent along the whole seam
        if axis == 0:
            grad = np.abs(np.diff(g, axis=1))
            prof = np.percentile(grad, 20, axis=0)  # strong along >= 80% of the seam
        else:
            grad = np.abs(np.diff(g, axis=0))
            prof = np.percentile(grad, 20, axis=1)
        lo, hi = min_side, length - min_side
        if hi <= lo:
            continue
        gap_idx = lo + int(np.argmin(occ[lo:hi]))
        if occ[gap_idx] < 0.08:
            cand = (0.0, axis, gap_idx)
            if best is None or cand[0] < best[0]:
                best = cand
            continue
        seg = prof[lo - 1 : hi - 1]
        if seg.size == 0:
            continue
        j = int(np.argmax(seg))
        med = float(np.median(prof)) + 2.0
        strength = float(seg[j]) / med
        if strength > p.seam_ratio and seg[j] > 12:
            cand = (1.0 / strength, axis, lo + j)
            if best is None or cand[0] < best[0]:
                best = cand
    if best is None:
        return [box]
    _, axis, pos = best
    if axis == 0:
        a, b = (x0, y0, x0 + pos, y1), (x0 + pos + 1, y0, x1, y1)
    else:
        a, b = (x0, y0, x1, y0 + pos), (x0, y0 + pos + 1, x1, y1)
    out = []
    for bb in (a, b):
        bb = _tighten(busy, bb)
        if bb is not None:
            out += _split_box(busy, gray, bb, p, depth + 1)
    return out


def _trim_sparse_edges(busy: np.ndarray, box: Box, rel: float = 0.6) -> Box | None:
    """Cut off rows/columns at the edges whose busy fill is far below the body of the box
    (captions under a photo, a line of UI text glued to it)."""
    x0, y0, x1, y1 = box
    sub = busy[y0:y1, x0:x1].astype(np.float32)
    if sub.size == 0:
        return None
    rows = sub.mean(axis=1)
    cols = sub.mean(axis=0)
    body_r = float(np.median(rows))
    body_c = float(np.median(cols))
    r = np.nonzero(rows >= rel * body_r)[0]
    c = np.nonzero(cols >= rel * body_c)[0]
    if not len(r) or not len(c):
        return None
    # keep the longest contiguous run (a caption is separated from the photo by sparse rows)
    def longest(idx: np.ndarray) -> tuple[int, int]:
        splits = np.nonzero(np.diff(idx) > 2)[0]
        starts = np.concatenate([[0], splits + 1])
        ends = np.concatenate([splits, [len(idx) - 1]])
        k = int(np.argmax(idx[ends] - idx[starts]))
        return int(idx[starts[k]]), int(idx[ends[k]])

    ra, rb = longest(r)
    ca, cb = longest(c)
    return (x0 + ca, y0 + ra, x0 + cb + 1, y0 + rb + 1)


def _tighten(busy: np.ndarray, box: Box) -> Box | None:
    x0, y0, x1, y1 = box
    sub = busy[y0:y1, x0:x1]
    cols = np.nonzero(sub.mean(axis=0) > 0.05)[0]
    rows = np.nonzero(sub.mean(axis=1) > 0.05)[0]
    if not len(cols) or not len(rows):
        return None
    return (x0 + int(cols[0]), y0 + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + int(rows[-1]) + 1)


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _nms(boxes: list[Box], scores: list[float], thr: float) -> list[Box]:
    order = np.argsort(-np.asarray(scores))
    keep: list[Box] = []
    for i in order:
        b = boxes[i]
        if all(iou(b, k) < thr for k in keep):
            # drop boxes mostly contained in an already kept one
            if any(_contained(b, k) > 0.85 for k in keep):
                continue
            keep.append(b)
    return keep


def _contained(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def photo_fraction(image: Image.Image) -> float:
    """Share of non-flat pixels: ~1 for photos, low for flat graphics / logos."""
    im = image.convert("RGB")
    im.thumbnail((400, 400))
    return float(_busy_mask(np.asarray(im), DetectParams().flat_tol).mean())


def detect(image: Image.Image | np.ndarray, params: DetectParams | None = None) -> list[Box]:
    """Return boxes (x0, y0, x1, y1) of photographs, in input pixel coordinates, reading order."""
    p = params or DetectParams()
    arr = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image
    H, W = arr.shape[:2]
    s = min(1.0, p.work_side / max(W, H))
    small = cv2.resize(arr, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else arr
    h, w = small.shape[:2]
    busy = _busy_mask(small, p.flat_tol)
    if p.close_px > 0:
        busy_c = cv2.morphologyEx(busy, cv2.MORPH_CLOSE, np.ones((p.close_px, p.close_px), np.uint8))
    else:
        busy_c = busy
    # remove thin text strokes: opening with a larger kernel keeps only solid busy areas
    solid = cv2.morphologyEx(busy_c, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=4)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    min_side = p.min_side_px * s
    min_area = p.min_area_frac * w * h
    cands: list[Box] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < min_side or bh < min_side or bw * bh < min_area:
            continue
        cands += _split_box(solid, gray, (x, y, x + bw, y + bh), p)
    boxes, scores = [], []
    for b0 in cands:
        b = _trim_sparse_edges(busy, b0)
        if b is None:
            continue
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        if bw < min_side or bh < min_side or bw * bh < min_area:
            continue
        fill = float(busy[y0:y1, x0:x1].mean())
        if fill < p.min_fill:
            continue
        is_text, feats = _text_like(small[y0:y1, x0:x1], p)
        if is_text:
            continue
        boxes.append(b)
        scores.append(bw * bh * fill)
    keep = _nms(boxes, scores, p.nms_iou)
    out = [(int(round(b[0] / s)), int(round(b[1] / s)), min(W, int(round(b[2] / s))), min(H, int(round(b[3] / s)))) for b in keep]
    out.sort(key=lambda b: (b[1] // 40, b[0]))
    return out


# ----------------------------------------------------------------------------- evaluation
def match_boxes(pred: list[Box], gt: list[Box], thr: float = 0.5) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by IoU; returns (pred_idx, gt_idx) pairs."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j))
    return out


def synthetic_screens(catalog, n: int, seed: int, negatives: list[Image.Image] | None = None):
    """Fake screenshots with 1-6 photos (atlas photos, shown differently, plus non-catalog photos)."""
    from . import synth
    from .recognizer import load_rgb, reference_set

    rng = np.random.default_rng(seed)
    refs = reference_set(catalog, use_extra=False)
    negatives = negatives or []
    out = []
    mild = synth.AugParams(scale=(1.0, 1.0), crop=(0.85, 1.0), rotate=0.0, perspective=0.0)
    for _ in range(n):
        k = int(rng.integers(1, 7))
        photos, labels = [], []
        for _ in range(k):
            if negatives and rng.random() < 0.2:
                photos.append(negatives[int(rng.integers(len(negatives)))])
                labels.append(None)
            else:
                i = int(rng.integers(len(refs.paths)))
                photos.append(synth.display_augment(load_rgb(refs.paths[i], 900), rng, mild))
                labels.append(refs.entry_ids[i])
        W, H = (int(rng.choice([1280, 1600, 1920])), int(rng.choice([800, 1000, 1080])))
        shot = synth.fake_screenshot(rng, photos, size=(W, H), labels=labels, min_w=120, max_w=520)
        out.append(shot)
    return out


def evaluate_detection(catalog, config=None, n: int = 120, seed: int = 5) -> dict:
    """Detection precision/recall @IoU>=0.5 and end-to-end 'found and correctly named' rate."""
    from .eval import negative_images
    from .recognizer import Recognizer

    negs = [im for im, _ in negative_images()]
    shots = synthetic_screens(catalog, n, seed, negs)
    tp = fp = fn = 0
    det_ms = []
    e2e_total = e2e_ok = e2e_ok_conf = 0
    rec = Recognizer.from_config(catalog, config) if config is not None else None
    rec_ms = []
    for shot in shots:
        t = time.perf_counter()
        pred = detect(shot.image)
        det_ms.append((time.perf_counter() - t) * 1000)
        m = match_boxes(pred, shot.boxes)
        tp += len(m)
        fp += len(pred) - len(m)
        fn += len(shot.boxes) - len(m)
        if rec is not None and pred:
            t = time.perf_counter()
            res = rec.recognize_batch([shot.image.crop(b) for b in pred], "both")
            rec_ms.append((time.perf_counter() - t) * 1000)
            got = {j: res[i] for i, j in m}
            for j, lab in enumerate(shot.labels):
                if lab is None:
                    continue
                e2e_total += 1
                r = got.get(j)
                if r and r.top and r.top[0].id == lab:
                    e2e_ok += 1
                    if r.confident:
                        e2e_ok_conf += 1
        elif rec is not None:
            e2e_total += sum(1 for lab in shot.labels if lab is not None)
    prec = tp / max(1, tp + fp)
    rec_ = tp / max(1, tp + fn)
    out = {
        "screens": len(shots),
        "photos": tp + fn,
        "precision": prec,
        "recall": rec_,
        "f1": 2 * prec * rec_ / max(1e-9, prec + rec_),
        "detect_ms_p50": float(np.percentile(det_ms, 50)),
        "detect_ms_p95": float(np.percentile(det_ms, 95)),
    }
    if rec is not None:
        out["e2e_found_and_named"] = e2e_ok / max(1, e2e_total)
        out["e2e_found_named_confident"] = e2e_ok_conf / max(1, e2e_total)
        out["e2e_catalog_photos"] = e2e_total
        if rec_ms:
            out["recognize_screen_ms_p50"] = float(np.percentile(rec_ms, 50))
            out["recognize_screen_ms_p95"] = float(np.percentile(rec_ms, 95))
    return out
