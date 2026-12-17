"""Does a linear probe on frozen embeddings beat plain kNN for "another photo of the same entry"?

For every kind: entries with >=2 atlas images give LOO queries.  Images are split into folds; in each fold
the held-out images are removed from the reference set, the probe (multinomial logistic regression,
trained on the remaining images + N augmentations each) and kNN (max cosine per entry) both rank all
entries of that kind for the held-out images (also shown in a "screen" rendering).  Output: top-1/top-3.

    python tools/probe_experiment.py dinov2_s kaiko_s16 --aug 8
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from atlas import encoders, paths, synth
from atlas.catalog import Catalog
from atlas.recognizer import load_rgb, reference_set


def topk(scores: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-scores, axis=1)
    return float((order[:, 0] == truth).mean()), float((order[:, :3] == truth[:, None]).any(1).mean())


def run(name: str, n_aug: int, folds: int, seed: int = 3) -> dict:
    cat = Catalog.load()
    refs = reference_set(cat, use_extra=False)
    enc = encoders.load(name)
    rng = np.random.default_rng(seed)
    imgs = [load_rgb(p) for p in refs.paths]
    base = enc.embed_images(imgs)
    aug_imgs = [synth.display_augment(im, rng) for im in imgs for _ in range(n_aug)]
    aug = enc.embed_images(aug_imgs).reshape(len(imgs), n_aug, -1)
    query = enc.embed_images([synth.screen_query(im, rng) for im in imgs])
    out = {}
    for kind in ("macro", "micro"):
        ents = [e.id for e in cat.of_kind(kind)]
        idx = np.array([i for i, k in enumerate(refs.kinds) if k == kind])
        y = np.array([ents.index(refs.entry_ids[i]) for i in idx])
        counts = np.bincount(y, minlength=len(ents))
        multi = np.nonzero(counts[y] >= 2)[0]  # positions in idx usable for LOO
        perm = rng.permutation(multi)
        W = (0.005, 0.01, 0.02, 0.04)
        res = {"knn": [], "probe": [], "fused": []} | {f"w{w}": [] for w in W}
        truth_all = []
        for f in range(folds):
            held = perm[f::folds]
            # keep at least one image per entry in training
            held = np.array([h for h in held if (counts[y[h]] - np.isin(np.nonzero(y == y[h])[0], perm[f::folds]).sum()) >= 1])
            if len(held) == 0:
                continue
            train = np.setdiff1d(np.arange(len(idx)), held)
            Xtr = np.concatenate([base[idx[train]], aug[idx[train]].reshape(-1, base.shape[1])])
            ytr = np.concatenate([y[train], np.repeat(y[train], n_aug)])
            clf = LogisticRegression(alpha=0.1, max_iter=2000)
            clf.fit(Xtr, ytr)
            Q = query[idx[held]]
            proba = np.full((len(held), len(ents)), -1e9)
            proba[:, clf.classes_] = clf.predict_log_proba(Q)
            sims = Q @ base[idx[train]].T
            knn = np.full((len(held), len(ents)), -np.inf)
            for j, t in enumerate(train):
                knn[:, y[t]] = np.maximum(knn[:, y[t]], sims[:, j])
            res["knn"].append(knn)
            res["probe"].append(proba)
            # z-scored late fusion
            kz = (knn - np.nanmean(np.where(np.isfinite(knn), knn, np.nan), 1, keepdims=True))
            kz = np.where(np.isfinite(kz), kz, -10) / (np.nanstd(np.where(np.isfinite(knn), knn, np.nan), 1, keepdims=True) + 1e-6)
            pz = (proba - proba.mean(1, keepdims=True)) / (proba.std(1, keepdims=True) + 1e-6)
            res["fused"].append(kz + pz)
            for w in W:
                res[f"w{w}"].append(np.where(np.isfinite(knn), knn, -1) + w * np.maximum(proba, -30))
            truth_all.append(y[held])
        truth = np.concatenate(truth_all)
        out[kind] = {k: topk(np.concatenate(v), truth) for k, v in res.items()} | {"n": int(len(truth))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("encoders", nargs="+")
    ap.add_argument("--aug", type=int, default=8)
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()
    allres = {}
    for name in a.encoders:
        r = run(name, a.aug, a.folds)
        allres[name] = r
        for kind, d in r.items():
            print(f"{name:28s} {kind}: n={d['n']} " + "  ".join(f"{m} {d[m][0]:.3f}/{d[m][1]:.3f}" for m in d if m != "n"), flush=True)
    (paths.reports_dir() / "probe.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
