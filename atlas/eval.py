"""Evaluation of recognition (and detection) on synthetic + external test sets.

    python -m atlas.eval                 # full evaluation of the selected configuration -> reports/eval.md
    python -m atlas.eval --screen        # compare all registered encoders (raw kNN) -> reports/screen.json
    python -m atlas.eval --detect-only   # only the detection benchmark

Test sets
  same     : every reference photo shown differently (crop/scale/JPEG/colour/rotation/perspective,
             pasted into a fake screenshot with UI and text, cut out by a sloppy selection)
  loo      : leave-one-out - another photo of the same entry (entries with >= 2 photos)
  external : photos of catalog entries from other sources (Wikimedia Commons), if downloaded
  negatives: holdout (all photos of an entry removed from the index -> the right answer is "not sure"),
             wallpapers and other pathology that is not in the catalog
Calibration (temperature, isotonic map, threshold) is fitted on the val split (entries with even
number + seed A) and all reported numbers come from the disjoint test split (odd entries + seed B).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import encoders, paths, synth
from .catalog import Catalog, normalize_title
from .recognizer import (
    RESOURCES,
    Calibration,
    EmbeddingIndex,
    Recognizer,
    RecognizerConfig,
    choose_threshold,
    ece,
    entry_max,
    fit_isotonic,
    load_rgb,
    reference_set,
    softmax_rows,
)

log = logging.getLogger("atlas.eval")


# ----------------------------------------------------------------------------- data
@dataclass
class Query:
    image: Image.Image
    entry_id: str | None  # None for negatives
    kind: str | None
    set: str  # same | loo | external | holdout | negative
    exclude: list[int] = field(default_factory=list)  # reference indices hidden from the index
    split: str = "test"


def _dhash(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((17, 16)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def _catalog_hashes(catalog: Catalog) -> np.ndarray:
    return np.array([_dhash(load_rgb(catalog.image_path(r))) for e in catalog for r in e.images])


def is_reference_copy(im: Image.Image, hashes: np.ndarray, max_bits: int = 10) -> bool:
    """True if `im` is (nearly) the same picture as a catalog reference: a test photo that also appears in
    a workbook or in the reviewed web references is no longer an unseen photo."""
    return bool(len(hashes)) and int((hashes != _dhash(im)).sum(axis=1).min()) <= max_bits


def external_positives(catalog: Catalog) -> list[tuple[Image.Image, str, str]]:
    man = paths.data_dir() / "external" / "manifest.json"
    if not man.exists():
        return []
    out = []
    hashes = _catalog_hashes(catalog)
    for m in json.loads(man.read_text()):
        f = man.parent / m["file"]
        if not f.exists():
            continue
        if is_reference_copy(load_rgb(f), hashes):
            log.warning("external: %s is a copy of a catalog reference - skipped", m["file"])
            continue
        hits = [e for e in catalog.of_kind(m["kind"]) if normalize_title(e.title).startswith(normalize_title(m["title"]))]
        if not hits:
            log.warning("external: no entry for %s", m["title"])
            continue
        out.append((load_rgb(f), hits[0].id, m["kind"]))
    return out


def negative_images(min_photo_fraction: float = 0.5, catalog: Catalog | None = None) -> list[tuple[Image.Image, str]]:
    """Photos that are not in the catalog. Flat graphics (logo wallpapers) are skipped - they are not photos."""
    from .detect import photo_fraction

    root = paths.negatives_dir()
    out = []
    hashes = _catalog_hashes(catalog) if catalog is not None else np.zeros((0, 256), bool)
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            im = load_rgb(f)
            if photo_fraction(im) >= min_photo_fraction and not is_reference_copy(im, hashes):
                out.append((im, f.parent.name))
    return out


def entry_split(catalog: Catalog) -> dict[str, str]:
    """Deterministic val/test split of entries (alternating within each kind)."""
    out = {}
    for kind in ("macro", "micro"):
        for i, e in enumerate(catalog.of_kind(kind)):
            out[e.id] = "val" if i % 2 == 0 else "test"
    return out


def build_queries(catalog: Catalog, refs, seeds: dict[str, int], n_same: int = 1) -> list[Query]:
    split_of = entry_split(catalog)
    qs: list[Query] = []
    by_entry: dict[str, list[int]] = {}
    for i, eid in enumerate(refs.entry_ids):
        by_entry.setdefault(eid, []).append(i)
    for split, seed in seeds.items():
        rng = np.random.default_rng(seed)
        for i, p in enumerate(refs.paths):
            img = load_rgb(p)
            for _ in range(n_same):
                qs.append(Query(synth.screen_query(img, rng), refs.entry_ids[i], refs.kinds[i], "same", [], split))
    for i, p in enumerate(refs.paths):
        eid = refs.entry_ids[i]
        split = split_of[eid]
        img = load_rgb(p)
        if len(by_entry[eid]) >= 2:
            qs.append(Query(img, eid, refs.kinds[i], "loo", [i], split))
        qs.append(Query(img, None, refs.kinds[i], "holdout", list(by_entry[eid]), split))
    for k, (img, eid, kind) in enumerate(external_positives(catalog)):
        qs.append(Query(img, eid, kind, "external", [], "test" if k % 2 else "val"))
    for k, (img, src) in enumerate(negative_images(catalog=catalog)):
        qs.append(Query(img, None, None, f"negative:{src}", [], "test" if k % 2 else "val"))
    return qs


# ----------------------------------------------------------------------------- screening of encoders
def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def screen(catalog: Catalog, names: list[str], seed: int = 7) -> dict:
    refs = reference_set(catalog, use_extra=False)
    qs = build_queries(catalog, refs, {"test": seed})
    kinds_arr = np.array(refs.kinds)
    entries = {k: [e.id for e in catalog.of_kind(k)] for k in ("macro", "micro")}
    results: dict = {}
    for name in names:
        t0 = time.perf_counter()
        enc = encoders.load(name)
        idx = EmbeddingIndex.build_or_load(catalog, name)
        R = idx.emb[: len(refs.paths)]
        imgs = [q.image for q in qs]
        t = time.perf_counter()
        Q = enc.embed_images(imgs)
        per_img = (time.perf_counter() - t) / len(imgs) * 1000
        Qc = enc.embed_images([synth_center(q.image) for q in qs])
        res: dict = {"ms_per_image": round(per_img, 1), "dim": int(Q.shape[1])}
        for kind in ("macro", "micro"):
            cols = np.nonzero(kinds_arr == kind)[0]
            ents = entries[kind]
            col_entry = np.array(refs.entry_ids)[cols]
            r: dict = {}
            for views in (False, True):
                sel = [i for i, q in enumerate(qs) if q.kind == kind or (q.kind is None and q.set.startswith("negative"))]
                S = Q[sel] @ R[cols].T
                if views:
                    S = np.maximum(S, Qc[sel] @ R[cols].T)
                for jj, i in enumerate(sel):
                    if qs[i].exclude:
                        ex = np.isin(cols, qs[i].exclude)
                        S[jj, ex] = -np.inf
                E = entry_max(S, col_entry, ents)
                order = np.argsort(-E, axis=1)
                top1 = E.max(axis=1)
                stats: dict = {}
                for set_name in ("same", "loo", "external"):
                    m = [jj for jj, i in enumerate(sel) if qs[i].set == set_name]
                    if not m:
                        continue
                    truth = np.array([ents.index(qs[sel[jj]].entry_id) for jj in m])
                    o = order[m]
                    stats[f"{set_name}_top1"] = float((o[:, 0] == truth).mean())
                    stats[f"{set_name}_top3"] = float((o[:, :3] == truth[:, None]).any(axis=1).mean())
                    stats[f"{set_name}_n"] = len(m)
                    if set_name in ("same", "loo"):
                        ok = o[:, 0] == truth
                        stats.setdefault("_pos", []).extend(top1[m][ok].tolist())
                pos = np.array(stats.pop("_pos", []))
                hold = np.array([top1[jj] for jj, i in enumerate(sel) if qs[i].set == "holdout"])
                neg = np.array([top1[jj] for jj, i in enumerate(sel) if qs[i].set.startswith("negative")])
                stats["auroc_holdout"] = _auroc(pos, hold)
                stats["auroc_negatives"] = _auroc(pos, neg)
                r["views" if views else "plain"] = stats
            res[kind] = r
        res["total_s"] = round(time.perf_counter() - t0, 1)
        results[name] = res
        log.info("%s: %s", name, json.dumps(res, ensure_ascii=False))
        print(_screen_line(name, res), flush=True)
    return results


def synth_center(img: Image.Image) -> Image.Image:
    w, h = img.size
    return img.crop((int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88))) if min(w, h) >= 96 else img


def _screen_line(name: str, r: dict) -> str:
    parts = [f"{name:12s} {r['ms_per_image']:6.1f}ms"]
    for k in ("macro", "micro"):
        s = r[k]["plain"]
        v = r[k]["views"]
        parts.append(
            f"{k}: same {s.get('same_top1', 0):.3f}/{v.get('same_top1', 0):.3f} loo {s.get('loo_top1', 0):.3f}"
            f"/{s.get('loo_top3', 0):.3f} ext {s.get('external_top1', float('nan')):.3f}/{s.get('external_top3', float('nan')):.3f}"
            f" auc_h {s['auroc_holdout']:.3f} auc_n {s['auroc_negatives']:.3f}"
        )
    return " | ".join(parts)


def screen_markdown(results: dict) -> str:
    lines = [
        "| encoder | ms/img | kind | same top-1 (+crops) | same top-3 | LOO top-1 | LOO top-3 | external top-1 | external top-3 | AUROC holdout | AUROC other photos |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        for k in ("macro", "micro"):
            s, v = r[k]["plain"], r[k]["views"]

            def f(x):
                return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"

            lines.append(
                f"| {name} | {r['ms_per_image']} | {k} | {f(s.get('same_top1'))} ({f(v.get('same_top1'))}) | {f(s.get('same_top3'))} | "
                f"{f(s.get('loo_top1'))} | {f(s.get('loo_top3'))} | {f(s.get('external_top1'))} | {f(s.get('external_top3'))} | "
                f"{s['auroc_holdout']:.3f} | {s['auroc_negatives']:.3f} |"
            )
    return "\n".join(lines)


# ----------------------------------------------------------------------------- text (image-text models)
def titles_en() -> dict[str, str]:
    f = Path(__file__).with_name("resources") / "titles_en.json"
    return json.loads(f.read_text()) if f.exists() else {}


def text_prompts(catalog: Catalog) -> dict[str, str]:
    en = titles_en()
    out = {}
    for e in catalog:
        name = en.get(e.title, e.title)
        out[e.id] = (f"a gross pathology photograph of {name}" if e.kind == "macro"
                     else f"a histopathology image of {name}")
    return out


def screen_text(catalog: Catalog, names: list[str], seed: int = 7, weights=(0.0, 0.5, 1.0, 2.0, 4.0)) -> dict:
    """Zero-shot (text only) and image+text fusion for encoders with a text tower."""
    refs = reference_set(catalog, use_extra=False)
    qs = [q for q in build_queries(catalog, refs, {"test": seed}) if q.set in ("same", "loo", "external")]
    prompts = text_prompts(catalog)
    kinds_arr = np.array(refs.kinds)
    res: dict = {}
    for name in names:
        enc = encoders.load(name)
        if not enc.info.has_text:
            continue
        idx = EmbeddingIndex.build_or_load(catalog, name)
        R = idx.emb[: len(refs.paths)]
        Q = enc.embed_images([q.image for q in qs])
        r: dict = {}
        for kind in ("macro", "micro"):
            ents = [e.id for e in catalog.of_kind(kind)]
            T = enc.embed_texts([prompts[e] for e in ents])
            cols = np.nonzero(kinds_arr == kind)[0]
            col_entry = np.array(refs.entry_ids)[cols]
            sel = [i for i, q in enumerate(qs) if q.kind == kind]
            S = Q[sel] @ R[cols].T
            for jj, i in enumerate(sel):
                if qs[i].exclude:
                    S[jj, np.isin(cols, qs[i].exclude)] = -np.inf
            E = entry_max(S, col_entry, ents)
            Tq = Q[sel] @ T.T
            Tz = (Tq - Tq.mean(axis=1, keepdims=True)) / (Tq.std(axis=1, keepdims=True) + 1e-6)
            Ez = np.where(np.isfinite(E), E, -10)
            stats: dict = {}
            for set_name in ("same", "loo", "external"):
                m = [jj for jj, i in enumerate(sel) if qs[i].set == set_name]
                if not m:
                    continue
                truth = np.array([ents.index(qs[sel[jj]].entry_id) for jj in m])
                stats[f"{set_name}_zeroshot_top1"] = float((Tq[m].argmax(1) == truth).mean())
                stats[f"{set_name}_zeroshot_top3"] = float((np.argsort(-Tq[m], 1)[:, :3] == truth[:, None]).any(1).mean())
                for w in weights:
                    F = Ez[m] + w * 0.05 * Tz[m]
                    stats[f"{set_name}_fused_w{w}_top1"] = float((F.argmax(1) == truth).mean())
            r[kind] = stats
        res[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    return res


# ----------------------------------------------------------------------------- full pipeline evaluation
def run_queries(rec: Recognizer, qs: list[Query], mode_of, use_sift: bool, batch: int = 16):
    """Returns per-query dicts with prediction, probabilities and correctness."""
    out = []
    groups: dict[str, list[int]] = {}
    for i, q in enumerate(qs):
        groups.setdefault(mode_of(q), []).append(i)
    res: dict[int, object] = {}
    for mode, idxs in groups.items():
        for s in range(0, len(idxs), batch):
            chunk = idxs[s : s + batch]
            recs = rec.recognize_batch([qs[i].image for i in chunk], mode, exclude=[qs[i].exclude for i in chunk], use_sift=use_sift)
            for i, r in zip(chunk, recs, strict=True):
                res[i] = r
    for i, q in enumerate(qs):
        r = res[i]
        top = r.top
        out.append({
            "set": q.set, "split": q.split, "kind": q.kind,
            "truth": q.entry_id,
            "pred": [p.id for p in top],
            "conf": top[0].probability if top else 0.0,
            "exact": bool(top and top[0].exact_match),
            "correct1": bool(q.entry_id and top and top[0].id == q.entry_id),
            "correct3": bool(q.entry_id and any(p.id == q.entry_id for p in top[:3])),
            "negative": q.entry_id is None,
        })
    return out


def fit_calibration(rec: Recognizer, val_qs: list[Query], mode_of) -> Calibration:
    """Temperature (+ per-kind bias when kinds use different encoders) on val positives,
    isotonic P(correct) on all val queries, exact-match precision, threshold."""
    cal = Calibration(config=rec.config.key())
    rec.calibration = cal
    rec.kind_calibration = None  # every mode uses the calibration being fitted / evaluated
    pos = [q for q in val_qs if q.entry_id]
    # collect entry scores per mode
    groups: dict[str, list[Query]] = {}
    for q in pos:
        groups.setdefault(mode_of(q), []).append(q)
    S_all, y_all, kb_all = [], [], []
    for mode, qq in groups.items():
        sc = rec.score([q.image for q in qq], mode, [q.exclude for q in qq])
        S_all.append((sc, qq))
    # temperature only (bias fit when encoders differ)
    two_enc = rec.config.encoders["macro"] != rec.config.encoders["micro"]
    best = (np.inf, 0.05, 0.0)
    for b in (np.linspace(-3, 3, 13) if two_enc else [0.0]):
        cal.bias = {"macro": 0.0, "micro": float(b)}
        Ss, ys, kbs = [], [], []
        for sc, qq in S_all:
            bias = np.array([cal.bias[k] for k in sc.kinds])
            Ss.append(sc.entry)
            ys.append(np.array([sc.ids.index(q.entry_id) for q in qq]))
            kbs.append(np.broadcast_to(bias, sc.entry.shape))
        nll_t = []
        for S, y, kb in zip(Ss, ys, kbs, strict=True):
            nll_t.append((S, y, kb))
        # pool all modes (same number of columns within a mode)
        t_best, nll_best = None, np.inf
        for t in np.exp(np.linspace(np.log(0.003), np.log(0.5), 80)):
            nll = 0.0
            cnt = 0
            for S, y, kb in nll_t:
                p = softmax_rows(np.where(np.isfinite(S), S / t + kb, -np.inf))
                nll -= np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).sum()
                cnt += len(y)
            nll /= max(cnt, 1)
            if nll < nll_best:
                t_best, nll_best = float(t), nll
        if nll_best < best[0]:
            best = (nll_best, t_best, float(b))
    cal.temperature, cal.bias = best[1], {"macro": 0.0, "micro": best[2]}
    del S_all, y_all, kb_all
    # isotonic + threshold + exact precision on all val queries (incl. negatives)
    cal.iso_x, cal.iso_y = [0.0, 1.0], [0.0, 1.0]
    rows = run_queries(rec, val_qs, mode_of, use_sift=rec.sift is not None)
    p1 = np.array([r["conf"] for r in rows if not r["exact"]])
    c1 = np.array([r["correct1"] for r in rows if not r["exact"]])
    cal.iso_x, cal.iso_y = fit_isotonic(p1, c1)
    ex = [r for r in rows if r["exact"]]
    if ex:
        k = sum(r["correct1"] for r in ex)
        cal.exact_prob = float((k + 1) / (len(ex) + 2))
    conf = np.array([r["conf"] if r["exact"] else float(np.interp(r["conf"], cal.iso_x, cal.iso_y)) for r in rows])
    if ex:
        conf = np.array([max(c, cal.exact_prob) if r["exact"] else c for c, r in zip(conf, rows, strict=True)])
    correct = np.array([r["correct1"] for r in rows])
    neg = np.array([r["negative"] for r in rows])
    cal.threshold = choose_threshold(conf, correct, neg)
    cal.fitted_on = f"val split: {len(val_qs)} queries"
    rec.calibration = cal
    return cal


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    sets = sorted({r["set"] if not r["set"].startswith("negative") else "negatives" for r in rows})
    for s in sets:
        rr = [r for r in rows if (r["set"] == s) or (s == "negatives" and r["set"].startswith("negative"))]
        if not rr:
            continue
        d = {"n": len(rr)}
        if s not in ("holdout", "negatives"):
            d["top1"] = float(np.mean([r["correct1"] for r in rr]))
            d["top3"] = float(np.mean([r["correct3"] for r in rr]))
            acc = [r for r in rr if r["accepted"]]
            d["answered"] = len(acc) / len(rr)
            d["acc_answered"] = float(np.mean([r["correct1"] for r in acc])) if acc else float("nan")
            d["exact"] = float(np.mean([r["exact"] for r in rr]))
        else:
            d["unsure"] = float(np.mean([not r["accepted"] for r in rr]))
            d["false_exact"] = float(np.mean([r["exact"] for r in rr]))
        out[s] = d
    return out


def reliability_png(rows_table: list[tuple[float, float, float, int]], path: Path, title: str) -> None:
    from PIL import ImageDraw

    W = H = 360
    pad = 40
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f = synth.font(12)
    d.rectangle((pad, pad, W - pad, H - pad), outline=(0, 0, 0))
    d.line((pad, H - pad, W - pad, pad), fill=(160, 160, 160), width=1)
    span = W - 2 * pad
    for lo, mc, acc, _n in rows_table:
        x0 = pad + lo * span
        x1 = x0 + 0.1 * span
        d.rectangle((x0 + 2, H - pad - acc * span, x1 - 2, H - pad), fill=(70, 130, 180), outline=(30, 60, 90))
        d.ellipse((pad + mc * span - 3, H - pad - mc * span - 3, pad + mc * span + 3, H - pad - mc * span + 3), fill=(220, 80, 40))
    d.text((pad, 10), title, fill=(0, 0, 0), font=f)
    d.text((pad, H - pad + 8), "confidence 0 → 1  (bars: accuracy, dots: mean confidence)", fill=(0, 0, 0), font=f)
    im.save(path)


def latency(rec: Recognizer, imgs: list[Image.Image], mode: str) -> tuple[float, float]:
    ts = []
    rec.recognize(imgs[0], mode)  # warm-up
    for im in imgs:
        t = time.perf_counter()
        rec.recognize(im, mode)
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))


def full_eval(catalog: Catalog, config: RecognizerConfig, seeds=(101, 202), save: bool = True) -> dict:
    rec = Recognizer(catalog, config)
    qs = build_queries(catalog, rec.refs, {"val": seeds[0], "test": seeds[1]})
    val = [q for q in qs if q.split == "val"]
    test = [q for q in qs if q.split == "test"]
    report: dict = {"config": config.key(), "n_val": len(val), "n_test": len(test)}
    for mode_name, mode_of in (("kind", lambda q: q.kind or "both"), ("both", lambda q: "both")):
        rec.config.use_sift = config.use_sift
        cal = fit_calibration(rec, val, mode_of)
        report[f"calibration_{mode_name}"] = cal.__dict__.copy()
        for sift in ([True, False] if rec.sift else [False]):
            rows = run_queries(rec, test, mode_of, use_sift=sift)
            conf = np.array([max(r["conf"], 0) for r in rows])
            for r, c in zip(rows, conf, strict=True):
                r["accepted"] = bool(c >= cal.threshold)
            correct = np.array([r["correct1"] for r in rows])
            e, table = ece(conf, correct)
            report[f"{mode_name}_sift{int(sift)}"] = {"sets": summarize(rows), "ece": e, "reliability": table}
            if save and sift == bool(rec.sift):
                reliability_png(table, paths.reports_dir() / f"reliability_{mode_name}.png",
                                f"mode={mode_name}  ECE={e:.3f}  (test split)")
            if mode_name == "both" and sift == bool(rec.sift) and save:
                (paths.reports_dir() / "eval_rows.json").write_text(json.dumps(rows, ensure_ascii=False))
        if save:
            fname = "calibration_kind.json" if mode_name == "kind" else "calibration.json"
            cal.save(paths.index_dir() / fname)
            cal.save(RESOURCES / fname)  # shipped default (the catalog is deterministic from the PDFs)
    lat_imgs = [q.image for q in test if q.set == "same"][:60]
    report["latency_ms"] = dict(zip(("p50", "p95"), latency(rec, lat_imgs, "both"), strict=True))
    rec.config.use_sift = False
    s = rec.sift
    rec.sift = None
    report["latency_ms_nosift"] = dict(zip(("p50", "p95"), latency(rec, lat_imgs, "both"), strict=True))
    rec.sift = s
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", action="store_true", help="compare all encoders (raw kNN)")
    ap.add_argument("--screen-text", action="store_true", help="zero-shot text matching / image+text fusion")
    ap.add_argument("--encoders", nargs="*", default=None, help="encoders to screen (default: all)")
    ap.add_argument("--macro", default=None, help="encoder for macro (full eval)")
    ap.add_argument("--micro", default=None, help="encoder for micro (full eval)")
    ap.add_argument("--probe", nargs="*", default=None, metavar="KIND=W",
                    help="override linear-probe weights, e.g. --probe micro=0 (full eval)")
    ap.add_argument("--variant", default=None,
                    help="evaluate an alternative config: write reports/eval_<variant>.json only, keep calibration")
    ap.add_argument("--no-detect", action="store_true", help="skip the detection benchmark")
    ap.add_argument("--detect-only", action="store_true")
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.v else logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    catalog = Catalog.load()
    paths.reports_dir().mkdir(exist_ok=True)
    if args.screen_text:
        names = args.encoders or [n for n in encoders.available() if encoders.REGISTRY[n][0].has_text]
        res = screen_text(catalog, names)
        (paths.reports_dir() / "screen_text.json").write_text(json.dumps(res, indent=1))
        return 0
    if args.screen:
        names = args.encoders or encoders.available()
        res = screen(catalog, names)
        f = paths.reports_dir() / "screen.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        old.update(res)
        f.write_text(json.dumps(old, indent=1, ensure_ascii=False))
        print(screen_markdown(old))
        return 0
    from .recognizer import load_selected_config

    cfg = load_selected_config()
    if args.macro:
        cfg.encoders["macro"] = args.macro
    if args.micro:
        cfg.encoders["micro"] = args.micro
    if args.probe is not None:
        cfg.probe = {k: float(v) for k, v in (x.split("=") for x in args.probe)}
    from . import evalreport

    if args.variant:
        report = full_eval(catalog, cfg, save=False)
        (paths.reports_dir() / f"eval_{args.variant}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(json.dumps({k: v for k, v in report.items() if k.endswith("sift1") or k.startswith("latency")}, indent=1)[:4000])
        return 0

    det = None
    if not args.no_detect:
        from .detect import evaluate_detection

        det = evaluate_detection(catalog, cfg)
    if args.detect_only:
        print(json.dumps(det, indent=1))
        return 0
    report = full_eval(catalog, cfg)
    report["detection"] = det
    (paths.reports_dir() / "eval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    md = evalreport.render(report, paths.reports_dir())
    (paths.reports_dir() / "eval.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
