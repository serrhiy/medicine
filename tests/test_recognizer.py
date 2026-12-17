from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from atlas import synth
from atlas.catalog import Catalog, Entry
from atlas.recognizer import (
    Calibration,
    EmbeddingIndex,
    Recognizer,
    RecognizerConfig,
    SiftVerifier,
    choose_threshold,
    ece,
    entry_max,
    fit_isotonic,
    fit_temperature,
    load_selected_config,
    softmax_rows,
)

# Regression floor for top-1 on the fixed-seed "same photo, different display" sample with the selected
# configuration (measured value minus a small margin; see reports/eval.md).
SAME_TOP1_FLOOR = 0.95
LOO_TOP1_FLOOR = 0.25
NEG_UNSURE_FLOOR = 0.80


# ----------------------------------------------------------------------------- pure math
def test_entry_max_and_masking():
    sims = np.array([[0.1, 0.9, 0.3], [0.5, -np.inf, 0.2]], np.float32)
    out = entry_max(sims, np.array(["a", "a", "b"]), ["a", "b", "c"])
    assert out[0].tolist()[:2] == pytest.approx([0.9, 0.3]) and out[0, 2] == -np.inf
    assert out[1, 0] == pytest.approx(0.5)


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    n, k, t_true = 2000, 20, 0.05
    logits = rng.normal(0, 1, (n, k))
    p = softmax_rows(logits)
    y = np.array([rng.choice(k, p=pp) for pp in p])
    t = fit_temperature(logits * t_true, y)
    assert abs(t - t_true) / t_true < 0.15


def test_isotonic_and_ece_and_threshold():
    rng = np.random.default_rng(1)
    raw = rng.uniform(0, 1, 5000)
    correct = rng.uniform(0, 1, 5000) < raw**2  # over-confident raw scores
    e_raw, _ = ece(raw, correct)
    xs, ys = fit_isotonic(raw, correct)
    cal = np.interp(raw, xs, ys)
    e_cal, rows = ece(cal, correct)
    assert e_cal < e_raw / 3 and e_cal < 0.03
    assert sum(r[3] for r in rows) == 5000
    neg = np.zeros(5000, bool)
    t = choose_threshold(cal, correct, neg)
    assert 0.3 < t < 0.7  # accept when P(correct) > ~0.5


def test_calibration_roundtrip(tmp_path):
    c = Calibration(temperature=0.02, threshold=0.6, config="x")
    c.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == c


def test_sift_exact_match_and_rejection(catalog):
    v = SiftVerifier()
    e = catalog.find("Тигрове серце", "macro")[0]
    ref = Image.open(catalog.image_path(e.images[0])).convert("RGB")
    rng = np.random.default_rng(0)
    q = synth.display_augment(ref, rng, synth.AugParams(scale=(0.8, 1.2), crop=(0.7, 0.8)))
    rf = v.features(ref)
    n_in, n_good = v.inliers(v.features(q), rf)
    assert v.is_exact(n_in, n_good), (n_in, n_good)
    other = Image.open(catalog.image_path(catalog.find("Гідронефроз", "macro")[0].images[0])).convert("RGB")
    n_in, n_good = v.inliers(v.features(other), rf)
    assert not v.is_exact(n_in, n_good)


# ----------------------------------------------------------------------------- index cache / extra photos
@pytest.fixture()
def mini_catalog(tmp_path, catalog):
    """A 6-entry copy of the real catalog in a temp dir (fast to embed)."""
    root = tmp_path / "catalog"
    (root / "images").mkdir(parents=True)
    picked = catalog.of_kind("macro")[:3] + catalog.of_kind("micro")[:3]
    entries = []
    for e in picked:
        imgs = []
        for rel in e.images[:1]:
            shutil.copy(catalog.image_path(rel), root / rel)
            imgs.append(rel)
        entries.append(Entry(e.id, e.kind, e.title, description=e.description, images=imgs, stain=e.stain))
    cat = Catalog(entries, root=root)
    cat.save()
    return Catalog.load(root / "catalog.json")


def test_index_cached_and_rebuilt_on_change(mini_catalog, tmp_path):
    cache = tmp_path / "index"
    extra = tmp_path / "extra"
    idx = EmbeddingIndex.build_or_load(mini_catalog, "dinov2_s", cache, extra)
    assert (cache / "dinov2_s.npz").exists() and idx.emb.shape[0] == 6
    mtime = (cache / "dinov2_s.npz").stat().st_mtime_ns
    EmbeddingIndex.build_or_load(mini_catalog, "dinov2_s", cache, extra)
    assert (cache / "dinov2_s.npz").stat().st_mtime_ns == mtime, "unchanged catalog must reuse the cache"
    # a user photo in data/extra/<id>/ becomes an extra reference automatically
    eid = mini_catalog.entries[0].id
    (extra / eid).mkdir(parents=True)
    src = mini_catalog.image_path(mini_catalog.entries[0].images[0])
    Image.open(src).convert("RGB").rotate(90, expand=True).save(extra / eid / "my_photo.jpg")
    idx2 = EmbeddingIndex.build_or_load(mini_catalog, "dinov2_s", cache, extra)
    assert idx2.emb.shape[0] == 7 and idx2.refs.is_extra[-1] and idx2.refs.entry_ids[-1] == eid
    # editing catalog.json also invalidates the cache
    fp_before = mini_catalog.fingerprint(extra)
    data = json.loads((mini_catalog.root / "catalog.json").read_text())
    data[1]["description"] += " (edited)"
    (mini_catalog.root / "catalog.json").write_text(json.dumps(data, ensure_ascii=False))
    cat2 = Catalog.load(mini_catalog.root / "catalog.json")
    assert cat2.fingerprint(extra) != fp_before


def test_recognizer_output_format(mini_catalog, tmp_path):
    rec = Recognizer(mini_catalog, RecognizerConfig({"macro": "dinov2_s", "micro": "dinov2_s"}),
                     cache_dir=tmp_path / "idx", extra_root=tmp_path / "none")
    e = mini_catalog.entries[4]
    img = Image.open(mini_catalog.image_path(e.images[0]))
    r = rec.recognize(img, "both")
    assert len(r.top) == 3
    assert r.top[0].id == e.id and r.top[0].exact_match
    assert all(0 <= p.probability <= 1 for p in r.top)
    assert sum(p.probability for p in r.top) <= 1.0 + 1e-6
    assert r.top[0].ref_image.endswith(".png")
    assert {"id", "title", "probability", "exact_match"} <= set(r.top[0].__dict__)
    r2 = rec.recognize(img, "macro" if e.kind == "micro" else "micro")
    assert all(p.kind != e.kind for p in r2.top), "mode restricts the candidate kind"


# ----------------------------------------------------------------------------- regression on the real catalog
@pytest.fixture(scope="module")
def selected(catalog):
    return Recognizer.from_config(catalog, load_selected_config())


@pytest.mark.slow
def test_regression_same_photo_top1(catalog, selected):
    from atlas.eval import Query
    from atlas.recognizer import load_rgb

    rng = np.random.default_rng(12345)
    idx = rng.choice(len(selected.refs.paths), 120, replace=False)
    qs = [Query(synth.screen_query(load_rgb(selected.refs.paths[i]), rng), selected.refs.entry_ids[i],
                selected.refs.kinds[i], "same") for i in idx]
    ok = 0
    for q in qs:
        r = selected.recognize(q.image, q.kind)
        ok += r.top[0].id == q.entry_id
    assert ok / len(qs) >= SAME_TOP1_FLOOR, ok / len(qs)


@pytest.mark.slow
def test_regression_loo_and_negatives(catalog, selected):
    from atlas.eval import negative_images
    from atlas.recognizer import load_rgb

    refs = selected.refs
    by_entry: dict[str, list[int]] = {}
    for i, e in enumerate(refs.entry_ids):
        by_entry.setdefault(e, []).append(i)
    multi = [i for i, e in enumerate(refs.entry_ids) if len(by_entry[e]) >= 2][::2]
    imgs = [load_rgb(refs.paths[i]) for i in multi]
    res = []
    for k in range(0, len(imgs), 16):
        chunk = multi[k : k + 16]
        res += selected.recognize_batch(imgs[k : k + 16], "both", exclude=[[i] for i in chunk])
    loo = np.mean([r.top[0].id == refs.entry_ids[i] for r, i in zip(res, multi, strict=True)])
    assert loo >= LOO_TOP1_FLOOR, loo
    negs = [im for im, _ in negative_images(catalog=selected.catalog)]
    if negs:
        rn = selected.recognize_batch(negs, "both")
        unsure = np.mean([not r.confident for r in rn])
        assert unsure >= NEG_UNSURE_FLOOR, unsure


def test_sift_cache_load_does_not_hold_full_arrays(tmp_path, catalog):
    """Regression: slices of npz arrays kept a full decompressed copy per reference (tens of GB)."""
    ps = [catalog.image_path(e.images[0]) for e in catalog.entries[:4]]
    f = tmp_path / "sift.npz"
    SiftVerifier().precompute(ps, f, "fp")
    v = SiftVerifier()
    v.precompute(ps, f, "fp")
    assert len(v._cache) == 4
    for pts, desc in v._cache.values():
        assert pts.base is None and desc.base is None, "cached features must own their memory"


def test_probe_head_cache_roundtrip(tmp_path):
    from atlas.recognizer import ProbeHead

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8)).astype(np.float32)
    y = ["a"] * 20 + ["b"] * 20
    X[20:] += 2.0
    head = ProbeHead.fit(X, y)
    f = tmp_path / "p.npz"
    head.save(f, "fp1")
    assert ProbeHead.load(f, "other") is None  # catalog changed -> retrain
    again = ProbeHead.load(f, "fp1")
    np.testing.assert_allclose(again.log_proba(X, ["a", "b"]), head.log_proba(X, ["a", "b"]), atol=1e-6)
