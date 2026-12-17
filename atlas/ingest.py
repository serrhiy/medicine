"""Extract the specimen catalog from the two PDF atlases.

Usage:  python -m atlas.ingest data/raw/macro.pdf data/raw/micro.pdf [-o data/catalog]

Layout model (verified on both atlases): every page is a 2-column table drawn with thin filled
rectangles.  Left cell = photo(s) (+ for micro a stain caption above the photo), right cell = bold title
followed by the description.  A table row whose right cell does not start with a bold title continues
the previous entry (also across pages).  Row boundaries come from the drawn horizontal cell borders;
if a page has no borders we fall back to the "title-to-next-title" vertical ranges.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from . import paths
from .catalog import Catalog, Entry, normalize_title

log = logging.getLogger("atlas.ingest")

MIN_IMAGE_PX = 80  # smaller images are treated as decorative
TITLE_MIN_SIZE = 17.5  # bold body titles are 18.5pt; bold 16pt sub-headings are part of descriptions
NOISE_MAX_SIZE = 5.0  # stray 2.4pt glyphs etc.
PARA_GAP = 8.0  # vertical gap (pt) between lines that starts a new paragraph

STAIN_RE = re.compile(
    r"(\bг\s*і\s*[еe]\b|гематоксилін|еозин|судан|перлс|конго|толуїдин|\bpas\b|pas-|\bшик\b|ігх|"
    r"імуногісто|фарбув|забарвл|зафарб|трихром|массон|ван-гізон|пікрофуксин|luxol|орсеїн|вейгерт|"
    r"берлінськ|гімза|ціля|нітрозосин|тетразолій|срібл|gfap|hbsag|вартін|альціан|мукокармін|реакція\s+перлс)",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
INSTRUCTION_RE = re.compile(r"^\s*Інструкція для опису", re.IGNORECASE)
# word fragments that are never standalone words: "внутрішньомозков" + "ий"
BROKEN_SUFFIX_RE = re.compile(r"^(ий|ій|ого|ому)\b")


# --------------------------------------------------------------------------- text primitives
@dataclass
class Span:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold: bool
    italic: bool

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Line:
    spans: list[Span]

    @property
    def y0(self) -> float:
        return min(s.y0 for s in self.spans)

    @property
    def y1(self) -> float:
        return max(s.y1 for s in self.spans)

    @property
    def text(self) -> str:
        return join_spans(self.spans)


@dataclass
class ImagePlacement:
    xref: int
    page: int  # 0-based
    bbox: tuple[float, float, float, float]
    width: int
    height: int

    @property
    def xc(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def yc(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2


@dataclass
class Row:
    page: int
    y0: float
    y1: float
    left: list[Line] = field(default_factory=list)
    right: list[Line] = field(default_factory=list)
    images: list[ImagePlacement] = field(default_factory=list)


@dataclass
class Draft:
    """An entry under construction."""

    kind: str
    title_spans: list[Span] = field(default_factory=list)
    body_lines: list[list[Span]] = field(default_factory=list)  # list of visual lines (spans)
    body_breaks: list[bool] = field(default_factory=list)  # paragraph break before line i
    captions: list[str] = field(default_factory=list)
    images: list[ImagePlacement] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    split_from_previous: bool = False  # found by plain_title_row: id "<previous id>b" keeps later ids stable


def norm_ws(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("­", "").replace(" ", " ").replace(" ", " ").replace("\t", " ")
    s = re.sub(r"[ ]+", " ", s)
    s = re.sub(r" +([,.;:!?)\]»])", r"\1", s)
    s = re.sub(r"([(\[«]) +", r"\1", s)
    return s.strip()


def join_spans(spans: list[Span]) -> str:
    out = ""
    prev: Span | None = None
    for s in spans:
        t = s.text
        if prev is not None and out and not out.endswith(" ") and not t.startswith(" "):
            gap = s.x0 - prev.x1
            if gap > 0.12 * s.size:
                out += " "
        out += t
        prev = s
    return out


def join_lines(lines: list[str], breaks: list[bool] | None = None) -> str:
    """Join visual lines into text: re-attach hyphenated words, keep paragraph breaks as \\n."""
    out = ""
    for i, raw in enumerate(lines):
        t = norm_ws(raw)
        if not t:
            continue
        if not out:
            out = t
            continue
        if breaks and breaks[i]:
            out = out.rstrip() + "\n" + t
            continue
        prev = out.rstrip()
        if re.search(r"\w[-‐]$", prev) and t[:1].isalpha():
            out = prev + t  # "жовтувато-" + "коричневий", "Ашоффа-" + "Талалаєва"
        elif re.search(r"\w$", prev) and BROKEN_SUFFIX_RE.match(t):
            out = prev + t  # "внутрішньомозков" + "ий"
        else:
            out = prev + " " + t
    out = "\n".join(norm_ws(p) for p in out.split("\n"))
    return re.sub(r"\n{2,}", "\n", out).strip()


def group_lines(spans: list[Span]) -> list[Line]:
    """Group spans into visual lines by vertical-centre proximity, sorted left-to-right."""
    lines: list[list[Span]] = []
    for s in sorted(spans, key=lambda s: (s.yc, s.x0)):
        for ln in lines:
            ref = ln[0]
            if abs(ref.yc - s.yc) < 0.45 * max(ref.size, s.size):
                ln.append(s)
                break
        else:
            lines.append([s])
    result = [Line(sorted(ln, key=lambda s: s.x0)) for ln in lines]
    result.sort(key=lambda ln: ln.y0)
    return result


# --------------------------------------------------------------------------- page analysis
def page_spans(page: pymupdf.Page) -> list[Span]:
    spans = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            for s in ln["spans"]:
                if not s["text"].strip() or s["size"] < NOISE_MAX_SIZE:
                    continue
                f = s["font"]
                bold = bool(s["flags"] & 16) or "Bold" in f or "Black" in f or "Heavy" in f
                italic = bool(s["flags"] & 2) or "Italic" in f or "Oblique" in f
                x0, y0, x1, y1 = s["bbox"]
                spans.append(Span(s["text"], x0, y0, x1, y1, s["size"], bold, italic))
    return spans


def table_geometry(page: pymupdf.Page) -> tuple[float, list[float]]:
    """Return (column split x, sorted horizontal row borders) from the drawn table cells."""
    hs: list[float] = []
    vs: list[float] = []
    for g in page.get_drawings():
        for it in g["items"]:
            if it[0] == "re":
                r = it[1]
                if r.height < 2 and r.width > 50:
                    hs.append((r.y0 + r.y1) / 2)
                elif r.width < 2 and r.height > 20:
                    vs.append((r.x0 + r.x1) / 2)
            elif it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 1 and abs(a.x - b.x) > 50:
                    hs.append(a.y)
                elif abs(a.x - b.x) < 1 and abs(a.y - b.y) > 20:
                    vs.append(a.x)
    split = page.rect.width / 2
    if vs:
        xs = sorted({round(v) for v in vs})
        inner = [x for x in xs if page.rect.width * 0.3 < x < page.rect.width * 0.7]
        if inner:
            split = Counter(round(v) for v in vs if round(v) in inner).most_common(1)[0][0]
    borders: list[float] = []
    for y in sorted(hs):
        if not borders or y - borders[-1] > 3:
            borders.append(y)
    return float(split), borders


def page_images(page: pymupdf.Page, pno: int) -> list[ImagePlacement]:
    out = []
    for inf in page.get_image_info(xrefs=True):
        if not inf.get("xref"):
            continue
        out.append(ImagePlacement(inf["xref"], pno, tuple(inf["bbox"]), inf["width"], inf["height"]))
    return out


def build_rows(page: pymupdf.Page, pno: int, cut_y: float | None) -> tuple[list[Row], list[ImagePlacement]]:
    """Split a page into table rows; return rows and images that fell outside every row."""
    split, borders = table_geometry(page)
    spans = [s for s in page_spans(page) if cut_y is None or s.y0 < cut_y]
    images = [im for im in page_images(page, pno) if cut_y is None or im.bbox[1] < cut_y]
    # the last (or first) row of a page sometimes has no drawn border: close the table at the page edges
    borders = [0.0, *[b for b in borders if 3 < b < page.rect.height - 3], page.rect.height]
    rows = [Row(pno, a, b) for a, b in zip(borders, borders[1:], strict=False) if b - a > 4]
    orphans: list[ImagePlacement] = []

    def row_of(y: float) -> Row | None:
        for r in rows:
            if r.y0 - 2 <= y <= r.y1 + 2:
                return r
        return None

    left: dict[int, list[Span]] = defaultdict(list)
    right: dict[int, list[Span]] = defaultdict(list)
    for s in spans:
        r = row_of(s.yc)
        if r is None:
            continue
        (left if s.xc < split else right)[id(r)].append(s)
    for r in rows:
        r.left = group_lines(left[id(r)])
        r.right = group_lines(right[id(r)])
    for im in images:
        r = row_of(im.yc)
        if r is None:
            orphans.append(im)
        else:
            r.images.append(im)
    return [r for r in rows if r.left or r.right or r.images], orphans


# --------------------------------------------------------------------------- entry assembly
def split_title(lines: list[Line]) -> tuple[list[Span], list[list[Span]]]:
    """Leading bold spans (reading order) form the title; the rest is body (as line span lists)."""
    title: list[Span] = []
    body: list[list[Span]] = []
    in_title = True
    for ln in lines:
        rest: list[Span] = []
        for s in ln.spans:
            if in_title and s.bold and s.size >= TITLE_MIN_SIZE:
                title.append(s)
            else:
                in_title = False if s.text.strip() else in_title
                rest.append(s)
        if rest:
            body.append(rest)
    return title, body


def row_starts_entry(row: Row) -> bool:
    if not row.right:
        return False
    first = next((s for s in row.right[0].spans if s.text.strip()), None)
    return bool(first and first.bold and first.size >= TITLE_MIN_SIZE)


def plain_title_row(row: Row) -> bool:
    """A row with its own photo whose text starts with a short stand-alone heading printed in regular
    weight (macro p. 71 «Висип при кору»): a new entry, not a continuation of the previous one."""
    if not row.images or len(row.right) < 2:
        return False
    t = norm_ws(row.right[0].text)
    return (3 <= len(t) <= 60 and t[:1].isupper() and not re.search(r"[.,;:!?]$", t)
            and len(t.split()) <= 7 and row.right[0].spans[0].size >= TITLE_MIN_SIZE - 1)


def parens(s: str) -> list[tuple[int, int]]:
    """Top-level balanced parenthesis groups as (start, end) indices (end exclusive)."""
    out, depth, start = [], 0, -1
    for i, ch in enumerate(s):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
            if depth == 0:
                out.append((start, i + 1))
    return out


def clean_title(raw: str) -> tuple[str, list[str], list[str]]:
    """Return (title, aliases, stains).  Stain parentheticals are removed from the title; the title
    otherwise stays exactly as printed.  Aliases = parenthetical synonyms + short form."""
    t = norm_ws(raw).rstrip(" .:;,")
    stains: list[str] = []
    aliases: list[str] = []
    for a, b in reversed(parens(t)):
        inner = t[a + 1 : b - 1].strip()
        if STAIN_RE.search(inner):
            stains.insert(0, inner)
            t = (t[:a] + t[b:]).strip()
    t = norm_ws(t).rstrip(" .:;,")
    groups = parens(t)
    for a, b in groups:
        aliases.append(norm_ws(t[a + 1 : b - 1]))
    if groups:
        short = t
        for a, b in reversed(groups):
            short = short[:a] + short[b:]
        short = re.sub(r" +-(?=\w)", "-", norm_ws(short)).rstrip(" .:;,")
        if short and short != t:
            aliases.append(short)
    if ":" in t:
        head = t.split(":", 1)[0].strip()
        if head and head not in aliases:
            aliases.append(head)
    return t, [a for a in aliases if a], stains


def classify_caption(text: str) -> tuple[str | None, str | None]:
    """Left-cell caption -> (stain, note)."""
    t = norm_ws(text)
    if not re.search(r"\w", t):
        return None, None
    if t.startswith("(") and t.endswith(")") and len(parens(t)) == 1:
        t = t[1:-1].strip()
    if URL_RE.search(t):
        return None, t
    if STAIN_RE.search(t):
        return t, None
    return None, t


def captions_of(lines: list[Line]) -> list[str]:
    """Group left-cell lines into caption blocks by vertical proximity."""
    blocks: list[list[Line]] = []
    for ln in lines:
        if blocks and ln.y0 - blocks[-1][-1].y1 < PARA_GAP:
            blocks[-1].append(ln)
        else:
            blocks.append([ln])
    return [join_lines([ln.text for ln in b]) for b in blocks]


@dataclass
class IngestIssue:
    kind: str  # category for review.html
    message: str
    page: int | None = None
    entry_id: str | None = None


@dataclass
class IngestResult:
    entries: list[Entry]
    issues: list[IngestIssue]
    image_stats: dict[str, int]
    image_meta: dict[str, dict] = field(default_factory=dict)  # rel path -> {pdf, page, xref, bbox, w, h}


def parse_pdf(pdf_path: Path, kind: str, images_dir: Path, start_index: int = 1) -> IngestResult:
    doc = pymupdf.open(pdf_path)
    issues: list[IngestIssue] = []
    drafts: list[Draft] = []
    orphan_images: list[ImagePlacement] = []
    seen_xref: dict[int, tuple[int, bool]] = {}  # xref -> (draft index, in left column)
    instruction_reached = False

    for pno in range(doc.page_count):
        if instruction_reached:
            break
        page = doc[pno]
        cut_y = None
        for s in page_spans(page):
            if INSTRUCTION_RE.match(s.text) or INSTRUCTION_RE.match(join_spans([s])):
                cut_y = s.y0
                instruction_reached = True
                break
        if cut_y is None:
            # instruction header may be split across spans: look at grouped lines
            for ln in group_lines(page_spans(page)):
                if INSTRUCTION_RE.match(ln.text):
                    cut_y, instruction_reached = ln.y0, True
                    break
        split, _ = table_geometry(page)
        rows, orphans = build_rows(page, pno, cut_y)
        orphan_images.extend(orphans)
        for row in rows:
            bold_title = row_starts_entry(row)
            # a plain-weight heading counts only after an entry that already has its description
            plain = not bold_title and plain_title_row(row) and bool(drafts) and bool(drafts[-1].body_lines)
            if bold_title or plain:
                if plain:
                    title, body = list(row.right[0].spans), [ln.spans for ln in row.right[1:]]
                else:
                    title, body = split_title(row.right)
                d = Draft(kind, title_spans=title, pages=[pno + 1], split_from_previous=plain)
                drafts.append(d)
                body_lines = body
            else:
                if not drafts:
                    for im in row.images:
                        orphan_images.append(im)
                    if row.right or row.left:
                        issues.append(IngestIssue("text-before-first-entry", "text before first title", pno + 1))
                    continue
                d = drafts[-1]
                if pno + 1 not in d.pages:
                    d.pages.append(pno + 1)
                body_lines = [ln.spans for ln in row.right]
                # bold title-like text somewhere inside a continuation row -> report
                for ln in row.right[1:]:
                    if ln.spans[0].bold and ln.spans[0].size >= TITLE_MIN_SIZE:
                        issues.append(
                            IngestIssue("bold-inside-row", f"bold text inside continuation: {ln.text[:60]!r}", pno + 1)
                        )
                        break
            # paragraph breaks: a vertical gap, an italic sub-heading after regular text, or a new row
            # that starts a new sentence.  A row continuing on the next page mid-sentence is glued.
            prev_y1 = None
            first = True
            for spans_ln in body_lines:
                y0 = min(s.y0 for s in spans_ln)
                brk = prev_y1 is not None and y0 - prev_y1 > PARA_GAP
                if d.body_lines:
                    prev_ln = d.body_lines[-1]
                    if spans_ln[0].italic and not prev_ln[-1].italic:
                        brk = True
                    if first:
                        prev_txt = norm_ws(join_spans(prev_ln))
                        cur_txt = norm_ws(join_spans(spans_ln))
                        brk = bool(re.search(r"[.!?:)]$", prev_txt)) and cur_txt[:1].isupper()
                else:
                    brk = False
                d.body_lines.append(spans_ln)
                d.body_breaks.append(brk)
                prev_y1 = max(s.y1 for s in spans_ln)
                first = False
            d.captions.extend(captions_of(row.left))
            for im in row.images:
                in_left = im.xc < split
                if im.xref in seen_xref:
                    prev_idx, prev_left = seen_xref[im.xref]
                    issues.append(
                        IngestIssue(
                            "duplicate-image",
                            f"image xref {im.xref} placed again on p{pno + 1} "
                            f"({'left' if in_left else 'right'} column); first use kept only if it was in the "
                            f"left column",
                            pno + 1,
                        )
                    )
                    if in_left and not prev_left:  # move the image to this (proper) placement
                        drafts[prev_idx].images = [x for x in drafts[prev_idx].images if x.xref != im.xref]
                        d.images.append(im)
                        seen_xref[im.xref] = (len(drafts) - 1, True)
                    continue
                if not in_left:
                    issues.append(
                        IngestIssue("image-right-column", f"image xref {im.xref} is in the text column", pno + 1)
                    )
                seen_xref[im.xref] = (len(drafts) - 1, in_left)
                d.images.append(im)
                if pno + 1 not in d.pages:
                    d.pages.append(pno + 1)

    # ---- finalize drafts -> entries, extract images
    entries: list[Entry] = []
    image_meta: dict[str, dict] = {}
    small = 0
    n = start_index - 1
    for d in drafts:
        if d.split_from_previous:
            eid = f"{kind}_{n:03d}b"
        else:
            n += 1
            eid = f"{kind}_{n:03d}"
        raw_title = join_lines([join_spans([s]) for s in d.title_spans])
        raw_title = norm_ws(join_spans(d.title_spans)) if d.title_spans else raw_title
        title, aliases, stains = clean_title(raw_title)
        texts = [join_spans(sp) for sp in d.body_lines]
        description = join_lines(texts, d.body_breaks)
        # a leading "(synonym)" printed in regular weight right after the bold title is an alias
        m = re.match(r"^\(([^()]{2,80})\)\s*", description)
        if m and not STAIN_RE.search(m.group(1)):
            aliases.insert(0, norm_ws(m.group(1)))
            description = description[m.end() :]
        notes: list[str] = []
        for c in d.captions:
            st, note = classify_caption(c)
            if st:
                stains.append(st)
            if note:
                notes.append(note)
        stain_list: list[str] = []
        for s in stains:
            if normalize_title(s) not in {normalize_title(x) for x in stain_list}:
                stain_list.append(s)
        img_rel: list[str] = []
        for k, im in enumerate(sorted(d.images, key=lambda im: (im.page, im.bbox[1], im.bbox[0])), start=1):
            if min(im.width, im.height) < MIN_IMAGE_PX:
                small += 1
                continue
            rel = f"images/{eid}_{k}.png"
            save_image(doc, im.xref, images_dir.parent / rel)
            img_rel.append(rel)
            image_meta[rel] = {
                "pdf": pdf_path.name,
                "page": im.page + 1,
                "xref": im.xref,
                "bbox": [round(v, 1) for v in im.bbox],
                "width": im.width,
                "height": im.height,
            }
        entries.append(
            Entry(
                id=eid,
                kind=kind,  # type: ignore[arg-type]
                title=title,
                aliases=list(dict.fromkeys(aliases)),
                stain="; ".join(stain_list) if kind == "micro" or stain_list else "",
                description=description,
                images=img_rel,
                source_pages=sorted(set(d.pages)),
                notes=notes,
            )
        )
    for im in orphan_images:
        issues.append(IngestIssue("image-without-entry", f"image xref {im.xref} outside any entry", im.page + 1))
    total_placements = sum(len(doc[p].get_image_info()) for p in range(doc.page_count))
    unique = len({x for p in range(doc.page_count) for x in (i[0] for i in doc[p].get_images(full=True))})
    stats = {
        "placements": total_placements,
        "unique_images": unique,
        "assigned": sum(len(e.images) for e in entries),
        "small_skipped": small,
        "orphans": len(orphan_images),
    }
    return IngestResult(entries, issues, stats, image_meta)


def save_image(doc: pymupdf.Document, xref: int, out: Path) -> None:
    """Save an embedded image at native resolution as RGB PNG (soft masks composited on white)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    pix = pymupdf.Pixmap(doc, xref)
    smask = doc.xref_get_key(xref, "SMask")
    if smask[0] == "xref":
        try:
            mask = pymupdf.Pixmap(doc, int(smask[1].split()[0]))
            if (mask.width, mask.height) == (pix.width, pix.height):
                pix = pymupdf.Pixmap(pix, mask)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("smask failed for xref %s: %s", xref, exc)
    if pix.colorspace is None or pix.colorspace.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if pix.alpha:
        from PIL import Image

        img = Image.frombytes("RGBA" if pix.n == 4 else "LA", (pix.width, pix.height), pix.samples)
        bg = Image.new("RGB", img.size, "white")
        bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
        bg.save(out)
        return
    if pix.n == 1:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    pix.save(out)


# --------------------------------------------------------------------------- QA / review
DESC_MIN, DESC_MAX = 60, 3500
NO_IMAGE_OK: set[str] = set()  # filled by tests via catalog whitelist (see tests/test_ingest.py)


def find_suspicious(entries: list[Entry], issues: list[IngestIssue]) -> list[IngestIssue]:
    out = list(issues)
    for e in entries:
        if not e.images:
            out.append(IngestIssue("entry-without-images", f"{e.id} «{e.title}» has no images", e.source_pages[0], e.id))
        n = len(e.description)
        if n < DESC_MIN:
            out.append(IngestIssue("short-description", f"{e.id} «{e.title}»: {n} chars", e.source_pages[0], e.id))
        if n > DESC_MAX:
            out.append(IngestIssue("long-description", f"{e.id} «{e.title}»: {n} chars", e.source_pages[0], e.id))
        if len(e.title) > 140:
            out.append(IngestIssue("long-title", f"{e.id}: {e.title[:80]}…", e.source_pages[0], e.id))
    by_key: dict[tuple[str, str], list[Entry]] = defaultdict(list)
    for e in entries:
        by_key[(e.kind, normalize_title(e.title))].append(e)
    for (kind, _), es in by_key.items():
        if len(es) > 1:
            out.append(
                IngestIssue(
                    "duplicate-title",
                    f"{kind}: «{es[0].title}» × {len(es)}: " + ", ".join(f"{e.id} (p{e.source_pages[0]})" for e in es),
                )
            )
    return out


def write_review(cat: Catalog, issues: list[IngestIssue], stats: dict[str, dict[str, int]], out: Path) -> None:
    esc = html.escape
    parts = [
        "<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>Atlas review</title><style>",
        "body{font-family:system-ui,sans-serif;margin:20px;color:#222}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px;vertical-align:top}"
        "th{background:#f3f3f3;position:sticky;top:0}img{height:90px;margin:2px;border:1px solid #ccc}"
        ".k{font-size:11px;color:#666}.stain{color:#7a2b9a}.warn{background:#fff6e0}"
        "h2{margin-top:32px}code{background:#f3f3f3;padding:0 3px}",
        "</style></head><body><h1>Atlas catalog review</h1>",
    ]
    parts.append("<p>" + " · ".join(f"<b>{k}</b>: {len(cat.of_kind(k))} entries" for k in ("macro", "micro")) + "</p>")
    parts.append("<p class='k'>" + esc(str(stats)) + "</p>")
    flagged = {i.entry_id for i in issues if i.entry_id}
    parts.append(f"<h2>Suspicious cases ({len(issues)})</h2><table><tr><th>type</th><th>page</th><th>details</th></tr>")
    for i in sorted(issues, key=lambda i: (i.kind, i.page or 0)):
        parts.append(f"<tr><td>{esc(i.kind)}</td><td>{i.page or ''}</td><td>{esc(i.message)}</td></tr>")
    parts.append("</table>")
    for kind in ("macro", "micro"):
        parts.append(
            f"<h2>{kind}</h2><table><tr><th>id</th><th>images</th><th>title / aliases / stain</th>"
            "<th>description (first 200)</th><th>pages</th></tr>"
        )
        for e in cat.of_kind(kind):
            imgs = "".join(f"<a href='{esc(r)}'><img src='{esc(r)}' loading='lazy'></a>" for r in e.images)
            cls = " class='warn'" if e.id in flagged else ""
            al = f"<div class='k'>aliases: {esc(' | '.join(e.aliases))}</div>" if e.aliases else ""
            st = f"<div class='stain'>stain: {esc(e.stain)}</div>" if e.stain else ""
            nt = f"<div class='k'>notes: {esc(' | '.join(e.notes))}</div>" if e.notes else ""
            desc = esc(e.description[:200]) + ("…" if len(e.description) > 200 else "")
            parts.append(
                f"<tr{cls}><td>{e.id}</td><td>{imgs}</td><td><b>{esc(e.title)}</b>{al}{st}{nt}</td>"
                f"<td>{desc}<div class='k'>{len(e.description)} chars</div></td>"
                f"<td>{', '.join(map(str, e.source_pages))}</td></tr>"
            )
        parts.append("</table>")
    parts.append("</body></html>")
    out.write_text("\n".join(parts), encoding="utf-8")


def guess_kind(path: Path) -> str:
    name = path.stem.lower()
    if "micro" in name or "мікро" in name:
        return "micro"
    if "macro" in name or "макро" in name:
        return "macro"
    raise ValueError(f"cannot infer kind from {path.name}; name the file macro*.pdf / micro*.pdf")


def run(pdfs: list[Path], out_dir: Path) -> tuple[Catalog, list[IngestIssue], dict]:
    images_dir = out_dir / "images"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    entries: list[Entry] = []
    issues: list[IngestIssue] = []
    stats: dict[str, dict[str, int]] = {}
    meta: dict[str, dict] = {}
    for pdf in pdfs:
        kind = guess_kind(pdf)
        res = parse_pdf(pdf, kind, images_dir)
        for i in res.issues:
            i.message = f"[{kind}] {i.message}"
        entries.extend(res.entries)
        issues.extend(res.issues)
        stats[kind] = res.image_stats
        meta.update(res.image_meta)
    cat = Catalog(entries, root=out_dir)
    cat.save()
    (out_dir / "ingest_meta.json").write_text(
        json.dumps({"stats": stats, "images": meta}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    issues = find_suspicious(entries, issues)
    write_review(cat, issues, stats, out_dir / "review.html")
    return cat, issues, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="*", type=Path, help="atlas PDFs (default: data/raw/macro.pdf data/raw/micro.pdf)")
    ap.add_argument("-o", "--out", type=Path, default=None, help="output dir (default data/catalog)")
    ap.add_argument("--no-enrich", action="store_true", help="atlases only: skip the exam list and the workbooks")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pdfs = args.pdfs or [paths.raw_dir() / "macro.pdf", paths.raw_dir() / "micro.pdf"]
    out = args.out or paths.catalog_dir()
    cat, issues, stats = run(pdfs, out)
    for kind in ("macro", "micro"):
        es = cat.of_kind(kind)
        if es:
            print(f"{kind}: {len(es)} entries, {sum(len(e.images) for e in es)} images; stats={stats.get(kind)}")
    print(f"suspicious: {len(issues)}")
    for k, c in Counter(i.kind for i in issues).most_common():
        print(f"  {k}: {c}")
    print(f"catalog: {out / 'catalog.json'}\nreview:  {out / 'review.html'}")
    if not args.no_enrich:
        from . import enrich

        raw = paths.raw_dir()
        lst, wb = raw / enrich.LIST_PDF, enrich.unpack_workbooks(raw)
        if lst.exists() or wb:
            st = enrich.run(out, lst, wb, web_refs=raw / enrich.WEB_REFS)
            print(f"exam list + workbooks: {st['exam_items_covered']}/{st['exam_items']} list items have images, "
                  f"{st['new_entries']} new entries; review: {out / 'enrich_review.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
