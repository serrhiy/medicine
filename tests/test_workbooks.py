"""Exam list + workbook parsing and name matching (atlas/workbooks.py, atlas/enrich.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.workbooks import best_match, norm_key, parse_title, similarity

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Мікропрепарат № 3 Фіброаденома молочної залози Забарвлення: гематоксилін і еозин",
         ("micro", "Фіброаденома молочної залози", "гематоксилін і еозин")),
        ("Макропрепарат № 6", ("macro", "", "")),
        ("Електронограма. Інтрамуральна стадія набряку легень", ("micro", "Інтрамуральна стадія набряку легень", "")),
        ("MALT-лімфома шлунка (Імуногістохімічне дослідження BCL2)", ("", "MALT-лімфома шлунка", "ІГХ BCL2")),
        ("Мiкропрепарат № 2. Гострий ендо- кардит", ("micro", "Гострий ендокардит", "")),  # Latin "i"
    ],
)
def test_parse_title(raw, expected):
    assert parse_title(raw) == expected


def test_question_mentioning_a_slide_is_not_a_title():
    kind, name, _ = parse_title("Під час дослідження знайдено відкладення пігмента (мікропрепарат № 11). Який пігмент?")
    assert kind == ""


def test_matching_folds_homoglyphs_and_abbreviations():
    assert norm_key("р53") == norm_key("p53")  # Cyrillic vs Latin
    assert similarity("Експресія CD 45 в тканині мигдалика", "Експресія CD45 в тканині мигдалика") == 1.0
    assert similarity("ІМ 3-7 днів", "Інфаркт міокарда 3-7 днів") > 0.85
    assert similarity("Хронічна виразка шлунка", "Хронічна виразка шлунку") > 0.85  # case ending
    assert similarity("Гостра виразка шлунку", "Хронічна виразка шлунка") < 0.85
    assert similarity("Цироз печінки", "Рак печінки") < 0.85
    i, s = best_match("Фіброаденома грудної залози", ["Фіброма", "Фіброаденома грудної залози", "Аденома"])
    assert i == 1 and s == 1.0


@pytest.mark.skipif(not (RAW / "preparates_list.pdf").exists(), reason="data/raw/preparates_list.pdf missing")
def test_exam_list():
    from atlas.workbooks import parse_exam_list, unique_items

    items = parse_exam_list(RAW / "preparates_list.pdf")
    assert [it.n for it in items] == list(range(1, 381))
    assert all(it.title and it.section for it in items)
    uniq = unique_items(items)
    assert len(uniq) == 305
    assert sum(len(u.numbers) for u in uniq) == 380
    assert not any("забарвлення" in it.title.lower() for it in items)  # stain moved out of the title
    assert sum(bool(it.stain) for it in items) >= 15


@pytest.fixture(scope="module")
def workbook_images():
    from atlas.enrich import unpack_workbooks

    folder = unpack_workbooks(RAW) if RAW.exists() else None
    if folder is None:
        pytest.skip("data/raw/med-workshop.zip missing")
    from atlas.workbooks import extract_workbooks

    return extract_workbooks(folder)


def _find(images, pdf_part, page):
    return sorted((im for im in images if pdf_part in im.pdf and im.page == page), key=lambda im: im.bbox[1])


def test_workbook_captions_below_images(workbook_images):
    # "Основні імуногістохімічні маркери": the caption is under each photo, not above it
    titles = [im.title for im in _find(workbook_images, "1.1_Вступ", 11)]
    assert titles == ["Експресія CD 45 в тканині піднебінного мигдалика", "Експресія S 100 у тканині головного мозку"]


def test_workbook_infarct_table_row_labels(workbook_images):
    rows = {im.row_label for im in workbook_images if im.row_label}
    assert {"3-7 днів", "7-10 днів"} <= {r.strip() for r in rows}


def test_workbook_titles_have_slide_numbers(workbook_images):
    named = [im for im in workbook_images if parse_title(im.title)[1]]
    assert len(named) > 300
    micro = [im for im in workbook_images if parse_title(im.title)[0] == "micro"]
    assert len(micro) > 100


def test_own_photos_for_uncovered_list_item(tmp_path, monkeypatch):
    from PIL import Image

    from atlas import enrich, paths
    from atlas.catalog import Catalog
    from atlas.workbooks import ListItem

    extra = tmp_path / "extra"
    (extra / "list_119_micro").mkdir(parents=True)
    Image.new("RGB", (64, 64), "red").save(extra / "list_119_micro" / "a.jpg")
    (extra / "list_999_micro").mkdir()  # not in the list -> ignored
    Image.new("RGB", (64, 64), "red").save(extra / "list_999_micro" / "b.jpg")
    monkeypatch.setattr(paths, "extra_dir", lambda: extra)
    cat_dir = tmp_path / "catalog"
    (cat_dir / "images").mkdir(parents=True)
    cat = Catalog([], cat_dir)
    items = [ListItem(119, "Карніфікація легені", "Хвороби легень", numbers=[119])]
    assert enrich.add_own_list_photos(cat, items, cat_dir) == 1
    (e,) = cat.entries
    assert (e.id, e.kind, e.title, e.exam) == ("micro_l119", "micro", "Карніфікація легені", [119])
    assert (cat_dir / e.images[0]).exists()
