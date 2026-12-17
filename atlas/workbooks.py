"""Extract labelled specimen images from the workbooks ("Робочі зошити") and the exam list of specimens.

Workbook pages are tables: the specimen name is a text line right above an image (inside its column),
numbered explanations are the lines right below it.  Images without a name above them (the student is
meant to fill it in) and drawings/diagrams that match nothing in the exam list are not used.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf

from .ingest import norm_ws

log = logging.getLogger("atlas.workbooks")

MIN_IMG_PT = 90  # images smaller than this (in PDF points) are icons
SKIP_LINE_RE = re.compile(r"^(Завдання|Таб\.|Таблиця|Рис\.|Розділ|Студент|Змістовий|Тема|Дата)", re.I)


# ----------------------------------------------------------------------------- exam list
@dataclass
class ListItem:
    n: int
    title: str  # as printed, with the stain parenthetical removed
    section: str
    stain: str = ""
    numbers: list[int] = field(default_factory=list)  # all list numbers with the same title


STAIN_IN_LIST_RE = re.compile(r"\((?:забарвлення|зафарбування)\s*:?\s*((?:[^()]|\([^()]*\))*)\)", re.I)


def parse_exam_list(pdf: Path) -> list[ListItem]:
    doc = pymupdf.open(pdf)
    lines: list[tuple[str, bool]] = []
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for ln in b["lines"]:
                t = norm_ws("".join(s["text"] for s in ln["spans"]))
                if t:
                    bold = all(s["flags"] & 16 for s in ln["spans"] if s["text"].strip())
                    lines.append((t, bold))
    items: list[ListItem] = []
    section = ""
    cur: ListItem | None = None
    started = False
    for t, bold in lines:
        m = re.match(r"^(\d{1,3})\.\s*(.*)$", t)
        if m and started:
            cur = ListItem(int(m.group(1)), m.group(2), section)
            items.append(cur)
        elif bold:
            if t.startswith("Перелік"):
                continue
            if started or t == "Загальна патоморфологія":
                started = True
                section = t
                cur = None
        elif cur is not None and started:
            cur.title = norm_ws(cur.title + " " + t)
    for it in items:
        m = STAIN_IN_LIST_RE.search(it.title)
        if m:
            it.stain = norm_ws(m.group(1))
            it.title = norm_ws(STAIN_IN_LIST_RE.sub("", it.title))
    return items


def unique_items(items: list[ListItem]) -> list[ListItem]:
    """Merge repeated titles (the list repeats specimens that exist as several slides)."""
    out: dict[str, ListItem] = {}
    for it in items:
        k = norm_key(it.title)
        if k in out:
            out[k].numbers.append(it.n)
            if it.stain and not out[k].stain:
                out[k].stain = it.stain
        else:
            out[k] = ListItem(it.n, it.title, it.section, it.stain, [it.n])
    return list(out.values())


# ----------------------------------------------------------------------------- matching of names
ABBREV = {
    r"\bім\b": "інфаркт міокарда",
    r"\bгм\b": "головного мозку",
    r"\bдбкл\b": "дифузна в-великоклітинна лімфома",
}
STOP = {"при", "з", "із", "зі", "в", "у", "та", "і", "й", "на", "до", "від", "по", "за", "що", "або", "лівого", "правого"}


_HOMO = str.maketrans("aceiopxykmtbh", "асеіорхукмтвн")


def norm_key(s: str) -> str:
    s = re.sub(r"\b(CD|S|p|р)\s+(\d+)", r"\1\2", s)  # "CD 45" -> "CD45"
    s = s.lower().replace("’", "'").replace("`", "'")
    s = re.sub(r"(\w)- (\w)", r"\1\2", s)  # "ендо- кардит"
    s = s.translate(_HOMO)  # Latin look-alikes in Cyrillic words ("шлункa", "p53")
    s = re.sub(r"[«»\"“”]", "", s)
    s = re.sub(r"\(.*?\)", " ", s)
    for pat, rep in ABBREV.items():
        s = re.sub(pat, rep, s)
    s = re.sub(r"[^\w' -]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_ENDINGS = re.compile(r"(ами|ями|ого|ому|ими|іми|ою|ею|ий|ій|ая|яя|ої|ий|ів|их|іх|ах|ях|ам|ям|ом|ем|у|ю|а|я|і|и|е|о|ь)$")


def _stem(w: str) -> str:
    """Crude Ukrainian stemmer: drop a case ending, keep at most 6 letters ('шлунку' ~ 'шлунка')."""
    if len(w) > 4:
        w = _ENDINGS.sub("", w)
    return w[:6]


def tokens(s: str) -> set[str]:
    return {_stem(w) for w in norm_key(s).replace("-", " ").split() if w not in STOP and len(w) > 1}


def similarity(a: str, b: str) -> float:
    """Name similarity in [0, 1]: token overlap (stems) blended with character similarity."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    overlap = inter / min(len(ta), len(tb))
    jacc = inter / len(ta | tb)
    chars = SequenceMatcher(None, norm_key(a), norm_key(b)).ratio()
    score = 0.45 * overlap + 0.25 * jacc + 0.30 * chars
    if inter == min(len(ta), len(tb)) >= 2 and abs(len(ta) - len(tb)) <= 2:
        score = max(score, 0.86)  # one name contains all words of the other ("Хвороба Педжета [молочної залози]")
    return score


def best_match(name: str, candidates: list[str]) -> tuple[int, float]:
    best, best_s = -1, 0.0
    for i, c in enumerate(candidates):
        s = similarity(name, c)
        if s > best_s:
            best, best_s = i, s
    return best, best_s


# ----------------------------------------------------------------------------- workbook images
@dataclass
class WorkbookImage:
    pdf: str
    page: int  # 1-based
    xref: int
    bbox: tuple[float, float, float, float]
    title: str
    notes: str  # numbered explanations below the image
    width: int = 0
    height: int = 0
    row_label: str = ""  # first-column text of the table row (when there is no title above)
    heading: str = ""  # nearest "Таб. N ..." heading above the image
    column: float = 0.5  # horizontal centre of the image, 0..1 of the page width


def _lines(page: pymupdf.Page) -> list[tuple[tuple[float, float, float, float], str]]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            t = norm_ws("".join(s["text"] for s in ln["spans"]))
            if t and not re.fullmatch(r"[_\s.]+", t):
                out.append((tuple(ln["bbox"]), t))
    return out


def _x_inside(line_box, img_box, frac: float = 0.6) -> bool:
    lx0, _, lx1, _ = line_box
    ix0, _, ix1, _ = img_box
    w = max(lx1 - lx0, 1)
    return (min(lx1, ix1) - max(lx0, ix0)) / w >= frac


_ITEM_START = re.compile(r"^(\d{1,2}\s*[.)–-]|[А-ЯA-Z]\s*[.–-]\s|[А-ЯA-Z]\d?\s*–|Опис|Позначит|Вкажіть|Охарактеризуйте)")


def _join_note_lines(lines: list[str]) -> str:
    """Keep one explanation per line: wrapped lines are joined, numbered items start a new line."""
    out: list[str] = []
    for t in lines:
        parts = re.split(r"\s(?=\d{1,2}\s*[–.-]\s)", t)  # "1 – кардіоміоцити 2 – капіляри" on one line
        for part in parts:
            if out and not _ITEM_START.match(part) and not out[-1].endswith((":", ".")):
                out[-1] = norm_ws(out[-1] + " " + part)
            else:
                out.append(part)
    return "\n".join(out)


def extract_page(page: pymupdf.Page, pdf_name: str) -> list[WorkbookImage]:
    imgs = []
    seen = set()
    for info in page.get_image_info(xrefs=True):
        x0, y0, x1, y1 = info["bbox"]
        if info["xref"] <= 0 or x1 - x0 < MIN_IMG_PT or y1 - y0 < MIN_IMG_PT or info["xref"] in seen:
            continue
        seen.add(info["xref"])
        imgs.append((info["xref"], (x0, y0, x1, y1), info.get("width", 0), info.get("height", 0)))
    if not imgs:
        return []
    lines = _lines(page)
    tops = sorted(b[1] for _, b, _, _ in imgs)
    titles: dict[int, list] = {}
    for xref, box, _, _ in imgs:
        x0, y0, x1, y1 = box
        # title: contiguous lines just above the image, inside its column
        above = sorted([(lb, t) for lb, t in lines if y0 - 45 <= lb[3] <= y0 + 4 and _x_inside(lb, box)],
                       key=lambda z: -z[0][3])
        chosen: list = []
        edge = y0 + 4
        for lb, t in above:
            if edge - lb[3] > 6 and chosen:
                break
            if SKIP_LINE_RE.match(t) or re.match(r"^\d+\.\s", t):
                break
            chosen.insert(0, (lb, t))
            edge = lb[1]
        titles[xref] = chosen
    # caption directly under an image (gap < 5 pt, at most two lines)
    below_cap: dict[int, list] = {}
    for xref, box, _, _ in imgs:
        x0, y0, x1, y1 = box
        cap = sorted([(lb, t) for lb, t in lines if y1 - 2 <= lb[1] <= y1 + 5 and _x_inside(lb, box)],
                     key=lambda z: z[0][1])[:1]
        if cap:
            nxt2 = [(lb, t) for lb, t in lines if 0 < lb[1] - cap[0][0][3] < 3 and _x_inside(lb, box)]
            cap += nxt2[:1]
        below_cap[xref] = cap
    below_boxes = {lb for c in below_cap.values() for lb, _ in c}
    title_box_set = {lb for ch in titles.values() for lb, _ in ch}
    bottom_y = max(b[3] for _, b, _, _ in imgs)
    bottom = [x for x, b, _, _ in imgs if bottom_y - b[3] < 6]
    bottom_captioned = all(below_cap[x] and not re.match(r"^\d+\s*[.–-]", below_cap[x][0][1])
                           and below_cap[x][0][0] not in title_box_set for x in bottom)
    if bottom_captioned and any(lb in below_boxes for ch in titles.values() for lb, _ in ch):
        # the "title" of one image is the caption under another one -> this page puts captions below images
        titles = {x: [c for c in below_cap[x] if not re.match(r"^\d+\s*[.–-]", c[1])] for x in titles}
    title_boxes = {lb for ch in titles.values() for lb, _ in ch}
    out = []
    for xref, box, w, h in imgs:
        x0, y0, x1, y1 = box
        title_lines = [t for _, t in titles[xref]]
        row_label = ""
        if not title_lines:
            # table rows: the label is in the first column of the same row ("12-24 години")
            left = sorted([(lb, t) for lb, t in lines if lb[2] <= x0 + 2 and lb[0] < 90 and y0 - 8 <= lb[1] <= y0 + 30],
                          key=lambda z: z[0][1])
            if left:
                first = left[0]
                row_label = " ".join(t for lb, t in left if lb[0] - first[0][0] < 15 and lb[1] - first[0][1] < 30)
        # notes: lines below the image (in its column) until the next image, without other images' titles
        nxt = min([t for t in tops if t > y1 + 5] + [page.rect.height])
        below = sorted([(lb, t) for lb, t in lines if y1 - 3 <= lb[1] and lb[3] <= nxt + 2
                        and lb not in title_boxes and _x_inside(lb, box, 0.5)],
                       key=lambda z: (z[0][1], z[0][0]))
        notes = _join_note_lines([t for _, t in below])
        heading = next((t for lb, t in sorted(lines, key=lambda z: z[0][1]) if lb[3] <= y0 and t.startswith("Таб")), "")
        out.append(WorkbookImage(pdf_name, page.number + 1, xref, tuple(round(v, 1) for v in box),
                                 norm_ws(" ".join(title_lines)).strip(" :–-"), notes, w, h,
                                 row_label=norm_ws(row_label), heading=heading,
                                 column=(x0 + x1) / 2 / page.rect.width))
    return out


PREP_RE = re.compile(r"^(?:(М[іi]кропрепарат|М[аa]кропрепарат|Електронограма)\s*(?:№\s*\d+)?\.?)\s*", re.I)
PREP_SEARCH_RE = re.compile(r"(М[іi]кропрепарат|М[аa]кропрепарат|Електронограма)\s*(№\s*\d+)?", re.I)
WB_STAIN_RE = re.compile(r"\s*\(?\b(?:Забарвлення|Зафарбування|Заб\.)\s*:?\s*(.*)$", re.I)


def parse_title(raw: str) -> tuple[str, str, str]:
    """'Мікропрепарат № 7 Ліпоїдоз аорти. Забарвлення: судан III' -> ('micro', 'Ліпоїдоз аорти', 'судан III')."""
    kind = ""
    t = raw.strip()
    m = PREP_SEARCH_RE.search(t)
    if m and m.start() <= 15:  # "Морфологія Макропрепарат № 1. ..." but not a question mentioning a slide
        t = t[m.start():]
    m = PREP_RE.match(t)
    if m:
        w = m.group(1).lower().replace("i", "і").replace("a", "а")
        kind = "micro" if w.startswith("мік") or w.startswith("елек") else "macro"
        t = t[m.end():]
    stain = ""
    m = WB_STAIN_RE.search(t)
    if m:
        stain = m.group(1).strip(" .)")
        t = t[: m.start()]
    m = re.search(r"[.:]?\s*\(?\s*Імуногістохімічн\w*\s+(?:дослідження|реакція)?\s*:?\s*(.*)$", t)
    if m:
        stain = norm_ws("ІГХ " + m.group(1)).strip(" .)")
        t = t[: m.start()]
    t = re.sub(r"(\w)- (\w)", r"\1\2", t)
    return kind, t.strip(" .:–-"), stain


def extract_workbooks(folder: Path) -> list[WorkbookImage]:
    out = []
    for pdf in sorted(folder.glob("*.pdf")):
        doc = pymupdf.open(pdf)
        for page in doc:
            out += extract_page(page, pdf.name)
    return out
