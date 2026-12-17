"""Add the exam list and the workbooks to the catalog built from the two atlases.

    python -m atlas.enrich [--list data/raw/preparates_list.pdf] [--workbooks data/raw/workbooks]

* every exam-list item is linked to the atlas entries with the same specimen (name similarity >= 0.85 or a
  manual decision in atlas/resources/workbook_rules.json) -> entry.exam / entry.section;
* every workbook image whose caption names a specimen becomes one more reference image of that entry;
* list items (and workbook "Мікропрепарат № N <name>" captions) without an atlas entry become new entries
  ("<kind>_w###") whose images and explanations come from the workbooks;
* data/catalog/enrich_review.html shows every decision with thumbnails.

Run automatically at the end of `python -m atlas.ingest` when the list / workbooks are present.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

from . import paths
from .catalog import Catalog, Entry
from .ingest import save_image
from .workbooks import (
    ListItem,
    WorkbookImage,
    best_match,
    extract_workbooks,
    norm_key,
    parse_exam_list,
    parse_title,
    similarity,
    unique_items,
)

log = logging.getLogger("atlas.enrich")

RULES_FILE = Path(__file__).with_name("resources") / "workbook_rules.json"
MATCH = 0.85
LIST_PDF = "preparates_list.pdf"
WEB_REFS = "web_refs"
WEB_SOURCE = "Wikimedia Commons"
WORKBOOKS = "workbooks"
WORKBOOKS_ZIP = "med-workshop.zip"
BLANK_RE = re.compile(r"_{3,}")
NOTE_DROP_RE = re.compile(r"^(Опис|Опишіть|Орган|Розміри|Форма|Стінки|Порожнини|Причини|Мікроскопічно|Наслідки|"
                          r"Патологічний процес|Вкажіть|Позначити на рисунку відповідні елементи:?)\s*:?\s*$", re.I)


def unpack_workbooks(raw: Path) -> Path | None:
    """data/raw/workbooks/*.pdf, unpacked from data/raw/med-workshop.zip if needed (PDFs only)."""
    folder = raw / WORKBOOKS
    z = raw / WORKBOOKS_ZIP
    if z.exists() and not any(folder.glob("*.pdf")):
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                name = Path(info.filename).name
                if name.lower().endswith(".pdf") and not info.is_dir():
                    (folder / name).write_bytes(zf.read(info))
    return folder if any(folder.glob("*.pdf")) else None


def clean_notes(notes: str) -> str:
    out = []
    for line in notes.split("\n"):
        line = BLANK_RE.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip(" .:")
        line = re.sub(r"^(Позначити на рисунку відповідні елементи( і описати морфологічні зміни)?|"
                      r"Вкажіть позначені на рисунку відповідні елементи)\s*:?\s*", "", line, flags=re.I)
        line = re.sub(r"\s*Опис\s*:?\s*$", "", line)
        line = re.sub(r"^(Опис\s*:?\s*)?(Орган|Розміри|Форма|Колір|Стінки|Порожнини|Причини|Наслідки|Консистенція)"
                      r"(\s+(Орган|Розміри|Форма|Колір|Стінки|Порожнини|Причини|Наслідки|Консистенція|Інтима|На інтимі))*\s*$",
                      "", line)
        if len(line) > 2 and not NOTE_DROP_RE.match(line):
            out.append(line)
    return "\n".join(out).strip()


@dataclass
class Decision:
    img: WorkbookImage
    name: str
    kind: str
    stain: str
    target: str = ""  # entry id
    how: str = ""  # "atlas" | "list" | "new-list" | "new-caption" | skip reason
    score: float = 0.0
    file: str = ""


def _rules() -> dict:
    return json.loads(RULES_FILE.read_text()) if RULES_FILE.exists() else {}


def link_list(items: list[ListItem], catalog: Catalog, rules: dict) -> dict[int, list[str]]:
    """exam item (first number) -> atlas entry ids."""
    manual = {int(k): v for k, v in rules.get("list_links", {}).items()}
    titles = [e.title for e in catalog]
    alias_titles = [(e.id, a) for e in catalog for a in e.aliases]
    out: dict[int, list[str]] = {}
    for it in items:
        ids = [e.id for e, t in zip(catalog, titles, strict=True) if similarity(it.title, t) >= MATCH]
        ids += [eid for eid, a in alias_titles if similarity(it.title, a) >= MATCH]
        for n in it.numbers:
            ids += manual.get(n, [])
        out[it.n] = list(dict.fromkeys(ids))
    return out


def guess_kinds(images: list[Path], catalog: Catalog) -> list[str]:
    """macro/micro for images without a 'Мікро/Макропрепарат' caption: 7-NN over the atlas images (DINOv2)."""
    if not images:
        return []
    from .recognizer import EmbeddingIndex, load_rgb

    idx = EmbeddingIndex.build_or_load(catalog, "dinov2_s", extra_root=Path("/nonexistent"))
    from . import encoders

    q = encoders.load("dinov2_s").embed_images([load_rgb(p) for p in images])
    sims = q @ idx.emb.T
    kinds = np.array(idx.refs.kinds)
    out = []
    for row in sims:
        top = kinds[np.argsort(-row)[:7]]
        out.append("micro" if (top == "micro").sum() >= 4 else "macro")
    return out


def run(catalog_dir: Path, list_pdf: Path | None, workbooks: Path | None, guess: bool = True,
        web_refs: Path | None = None) -> dict:
    catalog = Catalog.load(catalog_dir / "catalog.json")
    # start from the atlas-only state: drop what a previous enrich run added
    catalog.entries = [e for e in catalog.entries if "_w" not in e.id and not re.match(r"^(macro|micro)_l\d", e.id)]
    for e in catalog.entries:
        e.images = [i for i in e.images if not Path(i).name.startswith(("wb_", "web_", "own_"))]
        e.exam, e.section, e.workbook_notes, e.also_named = [], "", [], []
        e.sources = [s for s in e.sources if not s.startswith(("РЗ", WEB_SOURCE, "свої фото"))]
    for f in [*(catalog_dir / "images").glob("wb_*.png"), *(catalog_dir / "images").glob("web_*.jpg"),
              *(catalog_dir / "images").glob("own_*")]:
        f.unlink()
    rules = _rules()
    items = unique_items(parse_exam_list(list_pdf)) if list_pdf and list_pdf.exists() else []
    links = link_list(items, catalog, rules)
    by_id = {e.id: e for e in catalog.entries}
    for it in items:
        for eid in links[it.n]:
            e = by_id[eid]
            e.exam = sorted(set(e.exam) | set(it.numbers))
            e.section = e.section or it.section

    decisions: list[Decision] = []
    if workbooks:
        imgs = extract_workbooks(workbooks)
        overrides = {(o["pdf"], o["page"], o["xref"]): o for o in rules.get("image_overrides", [])}
        tables = rules.get("row_label_tables", [])
        for im in imgs:
            ov = next((o for (pdf, page, xref), o in overrides.items()
                       if pdf in im.pdf and page == im.page and xref == im.xref), None)
            if ov and ov.get("skip"):
                continue
            kind, name, stain = parse_title(ov.get("title", im.title) if ov else im.title)
            if ov and ov.get("kind"):
                kind = ov["kind"]
            if not name and im.row_label:
                for t in tables:
                    if t["heading_contains"].lower() in im.heading.lower():
                        name = t["title_prefix"] + im.row_label
                        kind = kind or ("macro" if im.column < t["macro_if_column_below"] else "micro")
            if name:
                aliases = {norm_key(k): v for k, v in rules.get("name_aliases", {}).items()}
                name = aliases.get(norm_key(name), name)
                for prefix, (alias, akind) in rules.get("name_prefix_aliases", {}).items():
                    if norm_key(name).startswith(norm_key(prefix)):
                        name, kind = alias, kind or akind
                decisions.append(Decision(im, name, kind, stain))

    # --- assign targets
    list_titles = [it.title for it in items]
    atlas = list(catalog.entries)
    atlas_titles = [e.title for e in atlas]
    new_entries: dict[tuple[str, str], Entry] = {}
    pending_kind: list[Decision] = []
    cands_of: dict[int, list[str]] = {}
    for i, d in enumerate(decisions):
        ja, sa = best_match(d.name, atlas_titles)
        jl, sl = best_match(d.name, list_titles) if list_titles else (-1, 0.0)
        cands: list[str] = []
        if sa >= MATCH and sa >= sl:
            cands = [e.id for e in atlas if similarity(d.name, e.title) >= MATCH]
            d.how, d.score = "atlas", sa
        elif sl >= MATCH and links.get(items[jl].n):
            cands = links[items[jl].n]
            d.how, d.score = "list", sl
        elif sl >= MATCH:
            d.how, d.score = "new-list", sl
        elif d.kind:  # an explicit "Мікропрепарат № N <name>" caption that is in neither the atlas nor the list
            d.how, d.score = "new-caption", max(sa, sl)
        else:
            d.how, d.score = f"skip (best: «{atlas_titles[ja] if sa >= sl else list_titles[jl]}» {max(sa, sl):.2f})", max(sa, sl)
            continue
        cands_of[i] = cands
        d.target = f"list:{jl}" if d.how == "new-list" else f"caption:{d.name}" if d.how == "new-caption" else "atlas"

    # save the images; macro/micro of images without a "Мікро-/Макропрепарат" caption comes from the image itself
    docs: dict[str, pymupdf.Document] = {}
    kept = [d for d in decisions if d.target]
    for k, d in enumerate(kept):
        if d.img.pdf not in docs:
            docs[d.img.pdf] = pymupdf.open(workbooks / d.img.pdf)  # type: ignore[operator]
        d.file = f"images/wb_{k:04d}.png"
        save_image(docs[d.img.pdf], d.img.xref, catalog_dir / d.file)
    pending_kind = [d for d in kept if not d.kind]
    if pending_kind:
        kinds = guess_kinds([catalog_dir / d.file for d in pending_kind], catalog) if guess else ["micro"] * len(pending_kind)
        for d, kd in zip(pending_kind, kinds, strict=True):
            d.kind = kd
    for i, d in enumerate(decisions):
        if d.target != "atlas":
            continue
        same_kind = [c for c in cands_of[i] if by_id[c].kind == d.kind]
        if same_kind:
            d.target = same_kind[0]
        else:  # e.g. a histology image of a specimen the atlas has only as a gross photo -> new entry of that kind
            d.target = f"entry:{cands_of[i][0]}"
            d.how += "-other-kind"

    counters = {"macro": 0, "micro": 0}
    for d in kept:
        if d.target.startswith(("list:", "caption:", "entry:")):
            key = (d.target, d.kind)
            if key not in new_entries:
                counters[d.kind] += 1
                if d.target.startswith("list:"):
                    it = items[int(d.target[5:])]
                    title, exam, section, stain = it.title, it.numbers, it.section, it.stain
                elif d.target.startswith("entry:"):
                    src_e = by_id[d.target[6:]]
                    title, exam, section, stain = src_e.title, src_e.exam, src_e.section, ""
                else:
                    title, exam, section, stain = d.name, [], "", ""
                new_entries[key] = Entry(f"{d.kind}_w{counters[d.kind]:03d}", d.kind, title, stain=stain or d.stain,
                                         exam=list(exam), section=section)
            e = new_entries[key]
        else:
            e = by_id[d.target]
        d.target = e.id
        e.images.append(d.file)
        notes = clean_notes(d.img.notes)
        if notes and notes not in e.workbook_notes:
            e.workbook_notes.append(notes)
        src = f"РЗ «{Path(d.img.pdf).stem}», с. {d.img.page}"
        if src not in e.sources:
            e.sources.append(src)
        if d.stain and not e.stain:
            e.stain = d.stain
    for e in new_entries.values():
        if not e.description:
            e.description = "\n\n".join(e.workbook_notes)
    catalog.entries += list(new_entries.values())
    n_web = add_web_refs(catalog, items, links, new_entries, web_refs, catalog_dir, counters)
    n_own = add_own_list_photos(catalog, items, catalog_dir)
    n_dup = merge_duplicates(catalog, catalog_dir) if guess else 0
    # exam items that name the same specimen as another item ("ІМ 3-7 днів. Тигроїдне серце" = "ІМ 3-7 днів")
    num_to_item = {n: it for it in items for n in it.numbers}
    for a, b in rules.get("list_same", {}).items():
        ia = num_to_item.get(int(a))
        if not ia:
            continue
        for e in catalog.entries:
            if b in e.exam:
                e.exam = sorted(set(e.exam) | set(ia.numbers))
                links.setdefault(ia.n, []).append(e.id)
    catalog.save(catalog_dir / "catalog.json")

    covered = {n for e in catalog.entries if e.images for n in e.exam}
    uncovered = [it for it in items if not any(n in covered for n in it.numbers)]
    stats = {
        "exam_items": len(items),
        "exam_items_covered": len(items) - len(uncovered),
        "workbook_images_named": len(decisions),
        "workbook_images_used": len(kept),
        "added_to_atlas_entries": sum(1 for d in kept if d.how in ("atlas", "list")),
        "new_entries": sum(1 for e in catalog.entries if "_w" in e.id),
        "web_images": n_web,
        "duplicate_images_merged": n_dup,
        "own_photos": n_own,
        "uncovered": [f"{it.numbers} {it.title}" for it in uncovered],
    }
    (catalog_dir / "enrich_meta.json").write_text(json.dumps(
        {"stats": stats, "decisions": [{"pdf": d.img.pdf, "page": d.img.page, "xref": d.img.xref, "caption": d.img.title,
                                        "name": d.name, "kind": d.kind, "how": d.how, "score": round(d.score, 3),
                                        "target": d.target, "file": d.file} for d in decisions]},
        ensure_ascii=False, indent=1))
    write_review(catalog_dir, catalog, decisions, stats)
    log.info("enrich: %s", {k: v for k, v in stats.items() if k != "uncovered"})
    return stats


OWN_DIR_RE = re.compile(r"^list_(\d+)_(macro|micro)$")


def add_own_list_photos(catalog: Catalog, items: list, catalog_dir: Path) -> int:
    """Your own photos for an exam-list item that has no image anywhere: data/extra/list_<N>_<macro|micro>/*.jpg
    (N = number in the list).  They become a new entry with the list title."""
    from .catalog import IMAGE_EXTS

    root = paths.extra_dir()
    if not root.is_dir():
        return 0
    num_to_item = {n: it for it in items for n in it.numbers}
    n = 0
    for d in sorted(root.iterdir()):
        m = OWN_DIR_RE.match(d.name)
        if not (d.is_dir() and m and int(m.group(1)) in num_to_item):
            continue
        it, kind = num_to_item[int(m.group(1))], m.group(2)
        files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            continue
        e = next((x for x in catalog.entries if x.kind == kind and set(it.numbers) & set(x.exam)), None)
        if e is None:
            e = Entry(f"{kind}_l{it.n:03d}", kind, it.title, stain=it.stain, exam=list(it.numbers), section=it.section)
            catalog.entries.append(e)
        for k, f in enumerate(files):
            rel = f"images/own_{d.name}_{k:02d}{f.suffix.lower()}"
            shutil.copyfile(f, catalog_dir / rel)
            e.images.append(rel)
            n += 1
        e.sources.append(f"свої фото: data/extra/{d.name}")
    return n


DUP_COS = 0.955  # DINOv2-S cosine above which two pictures are the same photo (re-cropped / re-compressed)


def merge_duplicates(catalog: Catalog, catalog_dir: Path) -> int:
    """A workbook / web picture that is the same photo as an image already in the catalog is not added twice:
    in the same entry it is dropped (it would only make "another photo of the entry" look easy); in another
    entry its name becomes `also_named` of that entry and its exam numbers move there.  Entries left without
    images are removed."""
    from . import encoders
    from .recognizer import load_rgb

    refs = [(e, r) for e in catalog.entries for r in e.images]
    if not refs:
        return 0
    enc = encoders.load("dinov2_s")
    emb = np.concatenate([enc.embed_images([load_rgb(catalog_dir / r) for _, r in refs[k:k + 32]])
                          for k in range(0, len(refs), 32)])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    added = [i for i, (_, r) in enumerate(refs) if Path(r).name.startswith(("wb_", "web_"))]
    kept = [i for i in range(len(refs)) if i not in set(added)]
    merged = 0
    for i in added:
        e, r = refs[i]
        sims = emb[kept] @ emb[i]
        j = int(np.argmax(sims)) if kept else -1
        if j < 0 or sims[j] < DUP_COS:
            kept.append(i)
            continue
        other = refs[kept[j]][0]
        e.images.remove(r)
        merged += 1
        if other is not e:
            names = {norm_key(t) for t in [other.title, *other.aliases, *other.also_named]}
            if norm_key(e.title) not in names:
                other.also_named.append(e.title)
            if "_w" in e.id:  # an entry made from the workbooks: its list numbers belong to this photo
                other.exam = sorted(set(other.exam) | set(e.exam))
                other.section = other.section or e.section
            for src in e.sources:
                if src not in other.sources:
                    other.sources.append(src)
        log.info("duplicate photo %s (%s) = %s (%s) cos %.3f", r, e.title, refs[kept[j]][1], other.title, sims[j])
    catalog.entries = [e for e in catalog.entries if e.images]
    return merged


def add_web_refs(catalog: Catalog, items: list, links: dict, new_entries: dict, folder: Path | None,
                 catalog_dir: Path, counters: dict) -> int:
    """Reviewed open-licence photos (tools/fetch_web_refs.py) for list items with no atlas/workbook image."""
    mf = folder / "manifest.json" if folder else None
    if not mf or not mf.exists():
        return 0
    num_to_item = {n: it for it in items for n in it.numbers}
    by_id = {e.id: e for e in catalog.entries}
    n = 0
    for k, rec in enumerate(json.loads(mf.read_text(encoding="utf-8"))):
        src_file = folder / rec["file"]
        it = num_to_item.get(int(rec["exam"]))
        if it is None or not src_file.exists():
            continue
        kind = rec["kind"]
        same = [by_id[i] for i in links.get(it.n, []) if i in by_id and by_id[i].kind == kind]
        same += [e for e in catalog.entries if e.kind == kind and set(it.numbers) & set(e.exam) and e not in same]
        if same:
            e = same[0]
        else:
            counters[kind] += 1
            e = Entry(f"{kind}_w{counters[kind]:03d}", kind, it.title, stain=it.stain, exam=list(it.numbers),
                      section=it.section)
            catalog.entries.append(e)
            by_id[e.id] = e
            new_entries[("web", it.n, kind)] = e
            links.setdefault(it.n, []).append(e.id)
        rel = f"images/web_{k:04d}.jpg"
        shutil.copyfile(src_file, catalog_dir / rel)
        e.images.append(rel)
        e.sources.append(f"{WEB_SOURCE}: {rec['file_title'].removeprefix('File:')} ({rec.get('license') or '?'})")
        n += 1
    return n


def write_review(catalog_dir: Path, catalog: Catalog, decisions: list[Decision], stats: dict) -> None:
    by_id = {e.id: e for e in catalog.entries}
    rows = []
    for d in sorted(decisions, key=lambda d: (d.how.startswith("skip"), d.how, d.score)):
        e = by_id.get(d.target)
        img = f'<img src="{html.escape(d.file)}" loading="lazy">' if d.file else ""
        rows.append(
            f"<tr class='{'skip' if not d.file else d.how}'><td>{img}</td><td>{html.escape(d.img.pdf)}<br>с. {d.img.page}</td>"
            f"<td>{html.escape(d.img.title or d.img.row_label)}</td><td>{html.escape(d.how)} {d.score:.2f}</td>"
            f"<td>{html.escape(d.kind)}</td><td>{html.escape(e.id + ' «' + e.title + '»') if e else ''}</td></tr>")
    unc = "".join(f"<li>{html.escape(u)}</li>" for u in stats["uncovered"])
    (catalog_dir / "enrich_review.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Робочі зошити → каталог</title><style>"
        "body{font-family:sans-serif;margin:16px}td{border-bottom:1px solid #ddd;padding:4px;vertical-align:top;font-size:13px}"
        "img{max-width:160px;max-height:120px}tr.skip{opacity:.45}tr.new-list td:nth-child(4),tr.new-caption td:nth-child(4){color:#b45309}"
        "</style></head><body>"
        f"<h1>Перелік препаратів і робочі зошити</h1><p>{html.escape(json.dumps({k: v for k, v in stats.items() if k != 'uncovered'}, ensure_ascii=False))}</p>"
        f"<h2>Позиції переліку без жодної картинки ({len(stats['uncovered'])})</h2><p>Їх неможливо розпізнати, поки не "
        f"додати свої фото в <code>data/extra/list_&lt;N&gt;_micro/</code> або <code>data/extra/list_&lt;N&gt;_macro/</code> "
        f"(N — номер у переліку) і запустити <code>python -m atlas.enrich</code>.</p><ol>{unc}</ol>"
        "<h2>Рішення по картинках зошитів</h2><table><tr><th></th><th>файл</th><th>підпис</th><th>як</th><th>вид</th><th>запис</th></tr>"
        + "".join(rows) + "</table></body></html>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, default=None)
    ap.add_argument("--workbooks", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    raw = paths.raw_dir()
    lst = args.list or raw / LIST_PDF
    wb = args.workbooks or unpack_workbooks(raw)
    stats = run(args.out or paths.catalog_dir(), lst, wb, web_refs=raw / WEB_REFS)
    print(json.dumps({k: v for k, v in stats.items() if k != "uncovered"}, ensure_ascii=False, indent=1))
    print(f"exam items without any image: {len(stats['uncovered'])} (see enrich_review.html)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
