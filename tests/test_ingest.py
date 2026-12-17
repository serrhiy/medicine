from __future__ import annotations

import json
import re
from collections import Counter

import pymupdf
import pytest
from PIL import Image

from atlas.catalog import normalize_title
from atlas.ingest import MIN_IMAGE_PX, Span, classify_caption, clean_title, group_lines, join_lines

from .conftest import MACRO_PDF, MICRO_PDF, needs_pdfs

# Explicit exceptions, each verified by eye against the PDF.
NO_DESCRIPTION_OK = {
    # macro p.32: the right cell has only the bold title, there is no description in the atlas
    ("macro", "Ураження нирок при злоякісній артеріальній гіпертензії"),
}
NO_IMAGES_OK: set[tuple[str, str]] = set()


# ----------------------------------------------------------------- pure text helpers (no PDF needed)
def test_join_lines_hyphenation_and_spaces():
    assert join_lines(["глинистий,  жовтувато-", "коричневий, може"]) == "глинистий, жовтувато-коричневий, може"
    assert join_lines(["Ашоффа-", "Талалаєва"]) == "Ашоффа-Талалаєва"
    assert join_lines(["внутрішньомозков", "ий крововилив"]) == "внутрішньомозковий крововилив"
    # a dash at the end of a line is not a hyphen
    assert join_lines(["вен –", "з поперечною"]) == "вен – з поперечною"
    # do not "fix" words that are glued in the source
    assert join_lines(["жовтуватокоричневий"]) == "жовтуватокоричневий"
    assert join_lines(["a", "b"], [False, True]) == "a\nb"
    assert join_lines(["слово ,  кома ( дужка )"]) == "слово, кома (дужка)"


def test_group_lines_orders_by_x():
    mk = lambda t, x, y: Span(t, x, y, x + 40, y + 20, 18.5, True, False)  # noqa: E731
    lines = group_lines([mk("серце", 397, 61), mk("Тигрове", 302, 61), mk("далі", 302, 82)])
    assert [ln.text for ln in lines] == ["Тигрове серце", "далі"]


def test_clean_title_moves_stain_out_and_keeps_aliases():
    t, aliases, stains = clean_title("Ліпоїдоз аорти при атеросклерозі (судан ІІІ)")
    assert t == "Ліпоїдоз аорти при атеросклерозі" and stains == ["судан ІІІ"]
    t, aliases, stains = clean_title("Тигрове серце (жирова дистрофія міокарда)")
    assert t == "Тигрове серце (жирова дистрофія міокарда)"
    assert "жирова дистрофія міокарда" in aliases and "Тигрове серце" in aliases and not stains
    t, _, stains = clean_title("Гострий інфаркт міокарда (Г і Е)")
    assert t == "Гострий інфаркт міокарда" and stains == ["Г і Е"]


def test_classify_caption():
    assert classify_caption("Г і Е") == ("Г і Е", None)
    assert classify_caption("Толуїдиновий синій") == ("Толуїдиновий синій", None)
    assert classify_caption("https://quizlet.com/x") == (None, "https://quizlet.com/x")
    assert classify_caption("\\") == (None, None)


# ----------------------------------------------------------------- full ingest
pytestmark_pdf = needs_pdfs


def _one(cat, title, kind):
    found = cat.find(title, kind)
    assert found, f"no {kind} entry starting with {title!r}"
    exact = [e for e in found if normalize_title(e.title) == normalize_title(title)]
    return (exact or found)[0]


@needs_pdfs
def test_counts_and_ids(fresh_catalog):
    cat, _, stats, _ = fresh_catalog
    n = Counter(e.kind for e in cat)
    assert n["macro"] >= 90 and n["micro"] >= 100
    assert len({e.id for e in cat}) == len(cat)


@needs_pdfs
def test_every_entry_has_title_description_images(fresh_catalog):
    cat, *_ = fresh_catalog
    for e in cat:
        assert e.title.strip(), e.id
        if (e.kind, e.title) not in NO_DESCRIPTION_OK:
            assert e.description.strip(), f"{e.id} {e.title!r} has empty description"
        if (e.kind, e.title) not in NO_IMAGES_OK:
            assert e.images, f"{e.id} {e.title!r} has no images"
        assert not re.search(r"  |\s\n|\n\s", e.description), f"{e.id}: un-normalised whitespace"


@needs_pdfs
def test_whitelists_are_not_stale(fresh_catalog):
    cat, *_ = fresh_catalog
    keys = {(e.kind, e.title) for e in cat}
    for k in NO_DESCRIPTION_OK | NO_IMAGES_OK:
        assert k in keys, f"whitelisted entry {k} no longer exists"


@needs_pdfs
@pytest.mark.parametrize("pdf", [MACRO_PDF, MICRO_PDF], ids=["macro", "micro"])
def test_every_embedded_image_in_exactly_one_entry(fresh_catalog, pdf):
    cat, _, _, out = fresh_catalog
    meta = json.loads((out / "ingest_meta.json").read_text())["images"]
    doc = pymupdf.open(pdf)
    expected = set()
    for page in doc:
        for inf in page.get_image_info(xrefs=True):
            if min(inf["width"], inf["height"]) >= MIN_IMAGE_PX:
                expected.add(inf["xref"])
    used = Counter(m["xref"] for m in meta.values() if m["pdf"] == pdf.name)
    assert set(used) == expected, f"missing={expected - set(used)} extra={set(used) - expected}"
    assert all(c == 1 for c in used.values()), [x for x, c in used.items() if c > 1]
    # every catalog image is a real file at the native resolution of the embedded image
    rels = [r for e in cat for r in e.images]
    assert len(rels) == len(set(rels)) == len(meta)
    for rel, m in meta.items():
        if m["pdf"] != pdf.name:
            continue
        with Image.open(out / rel) as im:
            assert im.size == (m["width"], m["height"]), rel
            assert im.mode == "RGB"


KNOWN = [
    # kind, title, page, key phrase, stain
    ("macro", "Тигрове серце", 1, "шкуру тигра", None),
    ("macro", "Стеатоз печінки", 1, "сальний блиск", None),
    ("macro", "«Мускатна» печінка", 8, "мускатного горіха", None),
    ("macro", "Гострий гнійний менінгіт", 44, "зеленовато-жовтого", None),
    ("micro", "Стеатоз печінки", 1, "прозорі пусті вакуолі", "Г і Е"),
    ("micro", "Лейкоплакія язика", 2, "паракератоз", "Г і Е"),
    ("micro", "Мукоїдне набрякання стулки мітрального клапана", 2, "метахромазії", "Толуїдиновий синій"),
    ("micro", "Амілоїдоз нирок", 4, None, "Конго-рот"),
]


@needs_pdfs
@pytest.mark.parametrize("kind,title,page,phrase,stain", KNOWN, ids=[f"{k[0]}:{k[1]}" for k in KNOWN])
def test_known_entries(fresh_catalog, kind, title, page, phrase, stain):
    cat, *_ = fresh_catalog
    e = _one(cat, title, kind)
    assert normalize_title(e.title).startswith(normalize_title(title))
    assert e.source_pages[0] == page
    if phrase:
        assert phrase in e.description
    if stain:
        assert stain in e.stain
        assert stain not in e.title, "stain must not be mixed into the title"


@needs_pdfs
def test_tiger_heart_alias_and_hyphen(fresh_catalog):
    cat, *_ = fresh_catalog
    e = _one(cat, "Тигрове серце", "macro")
    assert "жирова дистрофія міокарда" in e.aliases
    assert "жовтувато-коричневий" in e.description
    assert _one(cat, "Стеатоз печінки", "macro").aliases == ["гусяча печінка"]


@needs_pdfs
def test_continuation_glued_across_pages(fresh_catalog):
    cat, *_ = fresh_catalog
    e = _one(cat, "Вторинний туберкульоз легень", "macro")
    assert e.source_pages == [6, 7]
    p6 = pymupdf.open(MACRO_PDF)[5].get_text()
    p7 = pymupdf.open(MACRO_PDF)[6].get_text()
    assert "щільноватої" in p6 and "антракоз" in p7  # the phrases really are on those pages
    assert "щільноватої консистенції" in e.description  # glued mid-sentence, no paragraph break
    assert "антракоз бронхопульмональних" in e.description
    # long continuation chains: micro ARDS description spans six pages
    ards = _one(cat, "Респіраторний дистрес-синдром", "micro")
    assert len(ards.source_pages) >= 5


@needs_pdfs
def test_image_only_continuation_page(fresh_catalog):
    """macro p.47 has only two photos: they belong to the lobar pneumonia entry on p.46."""
    cat, *_ = fresh_catalog
    e = _one(cat, "Лобарна", "macro")
    assert 47 in e.source_pages and len(e.images) == 3


@needs_pdfs
def test_stains_never_in_titles_and_instructions_excluded(fresh_catalog):
    cat, *_ = fresh_catalog
    for e in cat:
        assert not re.search(r"\(\s*Г\s*і\s*Е", e.title), e.title
        assert "Інструкція для опису" not in e.title + e.description, e.id
    micro_with_stain = [e for e in cat.of_kind("micro") if e.stain]
    assert len(micro_with_stain) >= 25
    assert all(not e.stain for e in cat.of_kind("macro") if e.title != "Гострий субендокардіальний циркулярний інфаркт міокарда при гіпертонічній хворобі")


@needs_pdfs
def test_review_html_written(fresh_catalog):
    cat, issues, _, out = fresh_catalog
    html = (out / "review.html").read_text()
    assert "Suspicious cases" in html and cat.entries[0].title.split()[0] in html
    kinds = {i.kind for i in issues}
    assert "duplicate-image" in kinds  # micro xref 46 (p5 text column / p26) is reported


def test_plain_weight_heading_starts_a_new_entry(catalog):
    # macro p. 71: «Висип при кору» is printed in regular weight under «Саркома Капоші»
    kaposi = next(e for e in catalog.of_kind("macro") if e.title == "Саркома Капоші")
    measles = next(e for e in catalog.of_kind("macro") if e.title == "Висип при кору")
    assert len([i for i in kaposi.images if "/macro_" in i]) == 1
    assert "кору" not in kaposi.description and measles.description.startswith("Період висипань")
    assert measles.id == kaposi.id + "b"  # later ids do not move
