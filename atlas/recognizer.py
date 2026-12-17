"""Specimen recognition: embeddings + kNN over reference photos, calibrated probabilities,
optional exact-match verification with SIFT + RANSAC homography.

    rec = Recognizer.from_config()           # uses config + data/index cache
    res = rec.recognize(pil_image, mode="micro")
    res.top[0].title, res.top[0].probability, res.confident
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import encoders, paths
from .catalog import Catalog

log = logging.getLogger("atlas.recognizer")

MODES = ("macro", "micro", "both")


# ----------------------------------------------------------------------------- reference index
@dataclass
class RefSet:
    paths: list[Path]
    entry_ids: list[str]
    kinds: list[str]
    is_extra: list[bool]


def reference_set(catalog: Catalog, extra_root: Path | None = None, use_extra: bool = True) -> RefSet:
    rs = RefSet([], [], [], [])
    for e in catalog:
        for p in catalog.image_paths(e):
            rs.paths.append(p)
            rs.entry_ids.append(e.id)
            rs.kinds.append(e.kind)
            rs.is_extra.append(False)
    if use_extra:
        for eid, files in catalog.extra_images(extra_root).items():
            kind = catalog.get(eid).kind
            for p in files:
                rs.paths.append(p)
                rs.entry_ids.append(eid)
                rs.kinds.append(kind)
                rs.is_extra.append(True)
    return rs


def load_rgb(p: Path | str, max_side: int = 1600) -> Image.Image:
    im = Image.open(p)
    im.draft("RGB", (max_side, max_side))
    im = im.convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


class EmbeddingIndex:
    """Normalised embeddings of every reference image for one encoder (cached in data/index)."""

    def __init__(self, encoder_name: str, emb: np.ndarray, refs: RefSet, fingerprint: str):
        self.encoder_name = encoder_name
        self.emb = emb.astype(np.float32)
        self.refs = refs
        self.fingerprint = fingerprint
        self.entry_ids = np.array(refs.entry_ids)
        self.kinds = np.array(refs.kinds)

    @classmethod
    def build_or_load(
        cls, catalog: Catalog, encoder_name: str, cache_dir: Path | None = None, extra_root: Path | None = None,
        force: bool = False,
    ) -> EmbeddingIndex:
        cache_dir = cache_dir or paths.index_dir()
        fp = catalog.fingerprint(extra_root)
        refs = reference_set(catalog, extra_root)
        f = cache_dir / f"{encoder_name}.npz"
        if f.exists() and not force:
            z = np.load(f, allow_pickle=False)
            if str(z["fingerprint"]) == fp and list(z["paths"]) == [str(p) for p in refs.paths]:
                return cls(encoder_name, z["emb"], refs, fp)
            log.info("index %s is stale (catalog/extra changed) - rebuilding", f.name)
        parts = encoders.parse_ensemble(encoder_name)
        t = time.perf_counter()
        if len(parts) > 1:  # ensemble: combine the (cached) member indexes
            total = sum(w for _, w in parts)
            emb = np.concatenate(
                [cls.build_or_load(catalog, n, cache_dir, extra_root, force).emb * np.float32(np.sqrt(w / total))
                 for n, w in parts], axis=1)
        else:
            emb = embed_paths(encoders.load(encoder_name), refs.paths)
        log.info("embedded %d reference images with %s in %.1fs", len(refs.paths), encoder_name, time.perf_counter() - t)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(f, emb=emb, paths=np.array([str(p) for p in refs.paths]), fingerprint=np.array(fp))
        return cls(encoder_name, emb, refs, fp)


def embed_paths(enc: encoders.Encoder, ps: Sequence[Path], chunk: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(ps), chunk):
        out.append(enc.embed_images([load_rgb(p) for p in ps[i : i + chunk]]))
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def entry_max(sims: np.ndarray, col_entry: np.ndarray, entries: list[str]) -> np.ndarray:
    """(Q, N) image similarities -> (Q, E) max over each entry's images (-inf if masked out)."""
    out = np.full((sims.shape[0], len(entries)), -np.inf, dtype=np.float32)
    pos = {e: i for i, e in enumerate(entries)}
    cols = np.array([pos.get(e, -1) for e in col_entry])
    for j in range(len(entries)):
        idx = np.nonzero(cols == j)[0]
        if idx.size:
            out[:, j] = sims[:, idx].max(axis=1)
    return out


# ----------------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    """softmax(score / T + bias_kind) over entries, then isotonic map of top-1 prob -> P(correct)."""

    temperature: float = 0.03
    bias: dict[str, float] = field(default_factory=lambda: {"macro": 0.0, "micro": 0.0})
    iso_x: list[float] = field(default_factory=lambda: [0.0, 1.0])
    iso_y: list[float] = field(default_factory=lambda: [0.0, 1.0])
    threshold: float = 0.5  # on the calibrated probability
    exact_prob: float = 0.99  # P(correct | geometric exact match), measured
    config: str = ""
    fitted_on: str = ""

    def calibrate_top1(self, p: np.ndarray | float) -> np.ndarray:
        return np.interp(p, self.iso_x, self.iso_y)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        return cls(**json.loads(path.read_text()))


def softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    e[~np.isfinite(z)] = 0
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(scores: np.ndarray, labels: np.ndarray, kind_bias: np.ndarray | None = None) -> float:
    """Temperature T minimising NLL of softmax(scores/T) for in-catalog queries (labels = column)."""
    best_t, best_nll = 0.05, np.inf
    for t in np.exp(np.linspace(np.log(0.003), np.log(0.5), 120)):
        z = scores / t
        if kind_bias is not None:
            z = z + kind_bias
        p = softmax_rows(z)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def fit_isotonic(p_top1: np.ndarray, correct: np.ndarray) -> tuple[list[float], list[float]]:
    from sklearn.isotonic import IsotonicRegression

    ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
    ir.fit(p_top1, correct.astype(float))
    xs = np.asarray(ir.X_thresholds_, dtype=float)
    ys = np.asarray(ir.y_thresholds_, dtype=float)
    # keep it strictly usable by np.interp and avoid hard 0/1 extremes from few samples
    ys = np.clip(ys, 0.01, 0.995)
    return xs.tolist(), ys.tolist()


def choose_threshold(conf: np.ndarray, correct: np.ndarray, is_negative: np.ndarray) -> float:
    """Maximise selective accuracy: accept-and-correct or reject-when-wrong/negative counts as a success."""
    best_t, best_u = 0.5, -1.0
    for t in np.unique(np.concatenate([[0.0], conf, [1.01]])):
        acc = conf >= t
        good = (acc & correct & ~is_negative) | (~acc & (~correct | is_negative))
        u = good.mean()
        if u > best_u + 1e-9:
            best_t, best_u = float(t), u
    return best_t


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> tuple[float, list[tuple[float, float, float, int]]]:
    """Expected calibration error + reliability table rows (bin_lo, mean_conf, accuracy, count)."""
    edges = np.linspace(0, 1, bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            mc, acc = float(conf[m].mean()), float(correct[m].mean())
            total += m.mean() * abs(mc - acc)
            rows.append((float(lo), mc, acc, int(m.sum())))
    return float(total), rows


# ----------------------------------------------------------------------------- exact match (SIFT)
class SiftVerifier:
    """Geometric verification: SIFT keypoints + ratio test + RANSAC homography."""

    def __init__(self, max_side: int = 640, n_features: int = 1200, min_inliers: int = 18, min_ratio: float = 0.25):
        self.max_side = max_side
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.min_inliers = min_inliers
        self.min_ratio = min_ratio
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def features(self, img: Image.Image | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(img.convert("L")) if isinstance(img, Image.Image) else img
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        s = self.max_side / max(arr.shape)
        if s < 1:
            arr = cv2.resize(arr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kps, desc = self.sift.detectAndCompute(arr, None)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.array([k.pt for k in kps], np.float32), desc.astype(np.float32)

    def ref_features(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        key = str(path)
        if key not in self._cache:
            self._cache[key] = self.features(load_rgb(path, 1200))
        return self._cache[key]

    def precompute(self, ps: Sequence[Path], cache_file: Path | None = None, fingerprint: str = "") -> None:
        if cache_file and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as z:
                if str(z["fingerprint"]) == fingerprint and str(z["params"]) == self._params():
                    # read every array ONCE: each z[key] access decompresses the whole array again, and a
                    # slice of it would keep that full copy alive (this used to eat tens of GB)
                    offs, cached_paths = z["offsets"], z["paths"]
                    pts, desc = z["pts"], z["desc"]
                    for i, p in enumerate(cached_paths):
                        a, b = offs[i], offs[i + 1]
                        self._cache[str(p)] = (pts[a:b].copy(), desc[a:b].copy())
        missing = [p for p in ps if str(p) not in self._cache]
        for p in missing:
            self.ref_features(p)
        if cache_file and missing:
            keys = [str(p) for p in ps]
            pts = [self._cache[k][0] for k in keys]
            desc = [self._cache[k][1] for k in keys]
            offs = np.cumsum([0] + [len(x) for x in pts])
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, paths=np.array(keys), offsets=offs, pts=np.concatenate(pts) if pts else np.zeros((0, 2)),
                     desc=np.concatenate(desc) if desc else np.zeros((0, 128)), fingerprint=np.array(fingerprint),
                     params=np.array(self._params()))

    def _params(self) -> str:
        return f"{self.max_side}:{self.sift.getNFeatures()}"

    def inliers(self, q: tuple[np.ndarray, np.ndarray], r: tuple[np.ndarray, np.ndarray]) -> tuple[int, int]:
        (qp, qd), (rp, rd) = q, r
        if len(qd) < 8 or len(rd) < 8:
            return 0, 0
        knn = self.matcher.knnMatch(qd, rd, k=2)
        good = [m for m, *n in knn if n and m.distance < 0.75 * n[0].distance]
        if len(good) < 8:
            return 0, len(good)
        src = qp[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        dst = rp[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
        if H is None or mask is None:
            return 0, len(good)
        return int(mask.sum()), len(good)

    def is_exact(self, n_in: int, n_good: int) -> bool:
        return n_in >= self.min_inliers and n_in >= self.min_ratio * max(n_good, 1)


# ----------------------------------------------------------------------------- recognizer
@dataclass
class Prediction:
    id: str
    title: str
    kind: str
    probability: float
    exact_match: bool = False
    score: float = 0.0
    ref_image: str = ""


@dataclass
class Recognition:
    top: list[Prediction]
    confident: bool
    latency_ms: float = 0.0

    @property
    def best(self) -> Prediction | None:
        return self.top[0] if self.top else None


class ProbeHead:
    """Multinomial logistic regression over the entries of one kind, trained on frozen embeddings."""

    def __init__(self, classes: list[str], coef: np.ndarray, intercept: np.ndarray):
        self.classes = classes
        self.coef = coef.astype(np.float32)
        self.intercept = intercept.astype(np.float32)

    @classmethod
    def fit(cls, X: np.ndarray, y: list[str], C: float = 10.0) -> ProbeHead:
        from sklearn.linear_model import LogisticRegression

        classes = sorted(set(y))
        if len(classes) < 2:
            raise ValueError("a probe needs at least two classes")
        clf = LogisticRegression(alpha=1.0 / C, max_iter=2000)
        clf.fit(X, np.array([classes.index(c) for c in y]))
        coef, icpt = clf.coef_, clf.intercept_
        if len(classes) == 2:  # sklearn keeps one row for a binary problem: softmax over (0, w·x + b)
            coef, icpt = np.vstack([np.zeros_like(coef), coef]), np.concatenate([[0.0], icpt])
        return cls(classes, coef, icpt)

    def save(self, path: Path, fingerprint: str) -> None:
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, classes=np.array(self.classes), coef=self.coef, intercept=self.intercept,
                 fingerprint=np.array(fingerprint))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, fingerprint: str) -> ProbeHead | None:
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["fingerprint"]) != fingerprint:
                    return None
                return cls([str(c) for c in z["classes"]], z["coef"], z["intercept"])
        except Exception:  # noqa: BLE001 - a broken cache is simply rebuilt
            return None

    def log_proba(self, Q: np.ndarray, entries: list[str]) -> np.ndarray:
        """(n, len(entries)) log-probabilities (floored at -30).  Entries the probe was not trained on
        (only during hold-out evaluation) get the row median, i.e. no opinion."""
        z = Q @ self.coef.T + self.intercept
        z = z - z.max(axis=1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        out = np.repeat(np.median(np.maximum(lp, -30.0), axis=1, keepdims=True), len(entries), axis=1).astype(np.float32)
        pos = {c: i for i, c in enumerate(self.classes)}
        for j, e in enumerate(entries):
            if e in pos:
                out[:, j] = np.maximum(lp[:, pos[e]], -30.0)
        return out


def augmented_embeddings(
    catalog: Catalog, encoder_name: str, refs: RefSet, n_aug: int, cache_dir: Path, fingerprint: str,
    seed: int = 1234,
) -> np.ndarray:
    """(N refs, n_aug, D) embeddings of synthetic 'other display' versions of every reference (cached)."""
    from . import synth

    f = cache_dir / f"{encoder_name}.aug{n_aug}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if str(z["fingerprint"]) == fingerprint and list(z["paths"]) == [str(p) for p in refs.paths]:
            return z["emb"]
    parts = encoders.parse_ensemble(encoder_name)
    if len(parts) > 1:
        total = sum(w for _, w in parts)
        emb = np.concatenate(
            [augmented_embeddings(catalog, n, refs, n_aug, cache_dir, fingerprint, seed) * np.float32(np.sqrt(w / total))
             for n, w in parts], axis=2)
    else:
        log.info("embedding %d augmented references with %s (one-off, cached)", len(refs.paths) * n_aug, encoder_name)
        enc = encoders.load(encoder_name)
        rng = np.random.default_rng(seed)
        rows = []
        for p in refs.paths:
            im = load_rgb(p)
            rows.append(enc.embed_images([synth.display_augment(im, rng) for _ in range(n_aug)]))
        emb = np.stack(rows).astype(np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(f, emb=emb, paths=np.array([str(p) for p in refs.paths]), fingerprint=np.array(fingerprint))
    return emb


@dataclass
class RecognizerConfig:
    encoders: dict[str, str] = field(default_factory=lambda: {"macro": "dinov2_s", "micro": "dinov2_s"})
    use_sift: bool = True
    views: bool = True  # also score a central crop and keep the best
    sift_top_k: int = 3
    sift_refs_per_entry: int = 4
    # linear probe (logistic regression on frozen embeddings of references + augmentations) per kind:
    # entry score = kNN cosine + weight * log P_probe(entry).  0 / missing -> plain kNN.
    probe: dict[str, float] = field(default_factory=dict)
    probe_augs: int = 8

    def key(self) -> str:
        k = f"macro={self.encoders['macro']};micro={self.encoders['micro']}"
        pr = ",".join(f"{kind}:{w:g}" for kind, w in sorted(self.probe.items()) if w)
        return k + (f";probe={pr}" if pr else "")


def default_views(img: Image.Image) -> list[Image.Image]:
    """Full image + central crop (helps when the selection includes borders, captions or UI)."""
    w, h = img.size
    out = [img]
    if min(w, h) >= 96:
        out.append(img.crop((int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88))))
    return out


@dataclass
class Scores:
    ids: list[str]  # entry ids of the mode
    kinds: list[str]
    entry: np.ndarray  # (Q, E) max cosine per entry
    refs: np.ndarray  # (Q, N_refs) cosine per reference image (-inf: other kind / excluded)


class Recognizer:
    def __init__(
        self,
        catalog: Catalog,
        config: RecognizerConfig | None = None,
        calibration: Calibration | None = None,
        cache_dir: Path | None = None,
        extra_root: Path | None = None,
    ):
        self.catalog = catalog
        self.config = config or RecognizerConfig()
        self.cache_dir = cache_dir or paths.index_dir()
        self.calibration = calibration or Calibration(config=self.config.key())
        # separate calibration for single-kind modes (macro / micro); None -> self.calibration
        self.kind_calibration: Calibration | None = None
        self.indexes: dict[str, EmbeddingIndex] = {}
        for name in sorted(set(self.config.encoders.values())):
            self.indexes[name] = EmbeddingIndex.build_or_load(catalog, name, self.cache_dir, extra_root)
        self.refs = next(iter(self.indexes.values())).refs
        self.ref_entry = np.array(self.refs.entry_ids)
        self.ref_kind = np.array(self.refs.kinds)
        self.entries = {k: [e.id for e in catalog.of_kind(k)] for k in ("macro", "micro")}
        self._entry_refs = {eid: np.nonzero(self.ref_entry == eid)[0] for eid in set(self.refs.entry_ids)}
        self.extra_root = extra_root
        self._probes: dict[tuple, ProbeHead | None] = {}
        for kind, w in self.config.probe.items():
            if w:
                self.probe_for(kind)  # train (or load augmentations) up-front, not on the first query
        self.sift = SiftVerifier() if self.config.use_sift else None
        if self.sift:
            self.sift.precompute(self.refs.paths, self.cache_dir / "sift.npz", catalog.fingerprint(extra_root))

    # -- linear probe
    PROBE_FOLDS = 5

    def probe_for(self, kind: str, exclude: Sequence[int] = ()) -> ProbeHead | None:
        """Probe for `kind` trained without the excluded references (evaluation without leakage).

        Single excluded images map to an image fold, whole excluded entries to an entry fold, so that
        evaluation needs only a handful of extra probes."""
        cols = np.nonzero(self.ref_kind == kind)[0]
        ex = sorted(set(int(i) for i in exclude) & set(cols.tolist()))
        if not ex:
            key: tuple = (kind, "all")
            drop: set[int] = set()
        else:
            eids = {self.refs.entry_ids[i] for i in ex}
            pos = {int(c): j for j, c in enumerate(cols)}
            if len(eids) == 1 and set(ex) == set(self._entry_refs[next(iter(eids))].tolist()):
                ents = self.entries[kind]
                fold = ents.index(next(iter(eids))) % self.PROBE_FOLDS
                key = (kind, "entry", fold)
                drop = {int(c) for c in cols if ents.index(self.refs.entry_ids[c]) % self.PROBE_FOLDS == fold}
            elif len(ex) == 1:
                fold = pos[ex[0]] % self.PROBE_FOLDS
                key = (kind, "img", fold)
                drop = {int(c) for c in cols if pos[int(c)] % self.PROBE_FOLDS == fold}
            else:
                key = (kind, "exact", tuple(ex))
                drop = set(ex)
        if key not in self._probes:
            name = self.config.encoders[kind]
            idx = self.indexes[name]
            aug = augmented_embeddings(self.catalog, name, self.refs, self.config.probe_augs, self.cache_dir,
                                       idx.fingerprint)
            rows = np.array([c for c in cols if int(c) not in drop])
            X = np.concatenate([idx.emb[rows], aug[rows].reshape(-1, idx.emb.shape[1])])
            y = [self.refs.entry_ids[r] for r in rows] * 1 + [self.refs.entry_ids[r] for r in rows for _ in range(aug.shape[1])]
            cache = None
            if key == (kind, "all"):  # the probe the app uses: keep it on disk next to the index
                cache = self.cache_dir / f"{name}.probe-{kind}.npz"
                fp = f"{idx.fingerprint}|{self.config.probe_augs}|{len(y)}"
                head = ProbeHead.load(cache, fp)
                if head is not None:
                    self._probes[key] = head
                    return head
            t = time.perf_counter()
            try:
                self._probes[key] = ProbeHead.fit(X, y)
            except ValueError:
                self._probes[key] = None
            log.info("trained probe %s on %d samples in %.1fs", key, len(y), time.perf_counter() - t)
            if cache is not None and self._probes[key] is not None:
                self._probes[key].save(cache, fp)
        return self._probes[key]

    # -- construction from the project config / calibration file
    @classmethod
    def from_config(cls, catalog: Catalog | None = None, config: RecognizerConfig | None = None) -> Recognizer:
        catalog = catalog or Catalog.load()
        config = config or load_selected_config()
        rec = cls(catalog, config, _load_calibration("calibration.json", config))
        rec.kind_calibration = _load_calibration("calibration_kind.json", config)
        return rec

    # -- scoring
    def embed_views(self, images: Sequence[Image.Image], encoder_name: str) -> tuple[np.ndarray, list[int]]:
        return self.embed_queries(images, [encoder_name])[encoder_name]

    def embed_queries(self, images: Sequence[Image.Image], names: Sequence[str]) -> dict[str, tuple[np.ndarray, list[int]]]:
        """Query embeddings (all views) for several encoder names; every base model runs once, even when it
        is shared between the macro and micro encoders (e.g. ``dinov2_s`` and ``dinov2_s+kaiko_s16``)."""
        views_per = [default_views(im) if self.config.views else [im] for im in images]
        flat = [v for vs in views_per for v in vs]
        counts = [len(v) for v in views_per]
        base: dict[str, np.ndarray] = {}

        def member(n: str) -> np.ndarray:
            if n not in base:
                base[n] = encoders.load(n).embed_images(flat)
            return base[n]

        out = {}
        for name in dict.fromkeys(names):
            parts = encoders.parse_ensemble(name)
            if len(parts) == 1:
                out[name] = (member(parts[0][0]), counts)
            else:
                total = sum(w for _, w in parts)
                q = np.concatenate([member(n) * np.float32(np.sqrt(w / total)) for n, w in parts], axis=1)
                out[name] = (q.astype(np.float32), counts)
        return out

    def score(
        self,
        images: Sequence[Image.Image],
        mode: str,
        exclude: Sequence[Sequence[int]] | None = None,
        query_emb: dict[str, tuple[np.ndarray, list[int]]] | None = None,
    ) -> Scores:
        """Similarity of each query to every reference (max over views) and to every entry of the mode.
        exclude[i] = reference indices hidden from query i (leave-one-out / hold-out evaluation)."""
        kinds = ["macro", "micro"] if mode == "both" else [mode]
        n = len(images) if images is not None else len(next(iter(query_emb.values()))[1])  # type: ignore[union-attr]
        ref_s = np.full((n, len(self.refs.paths)), -np.inf, np.float32)
        missing = [self.config.encoders[k] for k in kinds if not (query_emb and self.config.encoders[k] in query_emb)]
        computed = self.embed_queries(images, missing) if missing else {}
        for k in kinds:
            name = self.config.encoders[k]
            idx = self.indexes[name]
            q, counts = query_emb[name] if query_emb and name in query_emb else computed[name]
            cols = np.nonzero(self.ref_kind == k)[0]
            sims = q @ idx.emb[cols].T
            start = 0
            for i, c in enumerate(counts):
                ref_s[i, cols] = sims[start : start + c].max(axis=0)
                start += c
        if exclude is not None:
            for i, ex in enumerate(exclude):
                if len(ex):
                    ref_s[i, np.asarray(ex, dtype=int)] = -np.inf
        ids = [e for k in kinds for e in self.entries[k]]
        ks = [k for k in kinds for _ in self.entries[k]]
        E = entry_max(ref_s, self.ref_entry, ids)
        for k in kinds:
            w = self.config.probe.get(k, 0.0)
            if not w:
                continue
            name = self.config.encoders[k]
            q, counts = query_emb[name] if query_emb and name in query_emb else computed[name]
            first = np.cumsum([0, *counts[:-1]])  # the full-image view of every query
            jcols = np.array([j for j, kk in enumerate(ks) if kk == k])
            ents = [ids[j] for j in jcols]
            groups: dict[tuple, list[int]] = {}
            for i in range(n):
                groups.setdefault(tuple(exclude[i]) if exclude is not None else (), []).append(i)
            for ex, rows in groups.items():
                probe = self.probe_for(k, ex)
                if probe is None:
                    continue
                lp = probe.log_proba(q[first[rows]], ents)
                sub = E[np.ix_(rows, jcols)]
                E[np.ix_(rows, jcols)] = np.where(np.isfinite(sub), sub + w * lp, sub)
        return Scores(ids, ks, E, ref_s)

    def calibration_for(self, mode: str) -> Calibration:
        return self.kind_calibration if mode != "both" and self.kind_calibration else self.calibration

    def probabilities(self, scores: np.ndarray, kinds: list[str], cal: Calibration | None = None) -> np.ndarray:
        c = cal or self.calibration
        bias = np.array([c.bias.get(k, 0.0) for k in kinds], np.float32)
        z = np.where(np.isfinite(scores), scores / c.temperature + bias[None, :], -np.inf)
        return softmax_rows(z)

    def recognize(self, image: Image.Image, mode: str = "both") -> Recognition:
        return self.recognize_batch([image], mode)[0]

    def recognize_batch(
        self,
        images: Sequence[Image.Image],
        mode: str = "both",
        top_k: int = 3,
        exclude: Sequence[Sequence[int]] | None = None,
        use_sift: bool | None = None,
        query_emb: dict[str, tuple[np.ndarray, list[int]]] | None = None,
    ) -> list[Recognition]:
        if mode not in MODES:
            raise ValueError(mode)
        t0 = time.perf_counter()
        images = [im.convert("RGB") for im in images]
        if not images:
            return []
        sc = self.score(images, mode, exclude, query_emb)
        cal = self.calibration_for(mode)
        probs = self.probabilities(sc.entry, sc.kinds, cal)
        use_sift = self.sift is not None if use_sift is None else (use_sift and self.sift is not None)
        out = []
        for i, im in enumerate(images):
            order = list(np.argsort(-probs[i])[: max(top_k, self.config.sift_top_k)])
            exact = self._verify(im, [sc.ids[j] for j in order[: self.config.sift_top_k]], sc.refs[i]) if use_sift else None
            p = probs[i]
            conf = float(cal.calibrate_top1(float(p[order[0]])))
            if exact is not None:
                j = sc.ids.index(exact)
                order = [j] + [o for o in order if o != j]
                conf = max(conf, cal.exact_prob)
            rest_mass = max(1e-9, 1.0 - float(p[order[0]]))
            preds = []
            for rank, j in enumerate(order[:top_k]):
                e = self.catalog.get(sc.ids[j])
                prob = conf if rank == 0 else float(p[j]) / rest_mass * (1.0 - conf)
                preds.append(
                    Prediction(e.id, e.title, e.kind, prob, exact_match=(rank == 0 and exact is not None),
                               score=float(sc.entry[i, j]), ref_image=self._best_ref(e.id, sc.refs[i]))
                )
            out.append(Recognition(preds, confident=conf >= cal.threshold))
        dt = (time.perf_counter() - t0) * 1000 / len(images)
        for r in out:
            r.latency_ms = dt
        return out

    def _best_ref(self, entry_id: str, ref_row: np.ndarray) -> str:
        cols = self._entry_refs.get(entry_id)
        if cols is None or not len(cols):
            return ""
        return str(self.refs.paths[cols[int(np.argmax(ref_row[cols]))]])

    def _verify(self, image: Image.Image, cand_ids: list[str], ref_row: np.ndarray) -> str | None:
        """Exact-match check against the most similar reference photos of the top candidates."""
        assert self.sift is not None
        q = self.sift.features(image)
        if len(q[1]) < 8:
            return None
        best, best_in = None, 0
        for eid in cand_ids:
            cols = self._entry_refs.get(eid, np.zeros(0, int))
            cols = [c for c in cols[np.argsort(-ref_row[cols])] if np.isfinite(ref_row[c])]
            for c in cols[: self.config.sift_refs_per_entry]:
                n_in, n_good = self.sift.inliers(q, self.sift.ref_features(self.refs.paths[c]))
                if self.sift.is_exact(n_in, n_good) and n_in > best_in:
                    best, best_in = eid, n_in
        return best


# ----------------------------------------------------------------------------- selected configuration
RESOURCES = Path(__file__).with_name("resources")


def calibration_path(name: str = "calibration.json") -> Path:
    """data/index/<name> (written by `python -m atlas.eval`), else the copy shipped in atlas/resources."""
    local = paths.index_dir() / name
    return local if local.exists() else RESOURCES / name


def _load_calibration(name: str, config: RecognizerConfig) -> Calibration | None:
    f = calibration_path(name)
    if not f.exists():
        log.warning("no %s - run `python -m atlas.eval` to calibrate; using defaults", name)
        return None
    c = Calibration.load(f)
    if c.config != config.key():
        log.warning("%s is for %s, not %s - using defaults", f, c.config, config.key())
        return None
    return c


SELECTED_FILE = Path(__file__).with_name("selected_model.json")


def load_selected_config() -> RecognizerConfig:
    """Encoders chosen by atlas.eval (atlas/selected_model.json), overridable in the user config."""
    cfg = RecognizerConfig()
    if SELECTED_FILE.exists():
        d = json.loads(SELECTED_FILE.read_text())
        cfg.encoders = d.get("encoders", cfg.encoders)
        cfg.use_sift = d.get("use_sift", cfg.use_sift)
        cfg.views = d.get("views", cfg.views)
        cfg.probe = {k: float(v) for k, v in d.get("probe", {}).items()}
    try:
        from .config import load_config

        user = load_config()
        enc = user.get("recognizer", {}).get("encoders")
        if enc:
            cfg.encoders.update(enc)
    except Exception:  # pragma: no cover - config is optional
        pass
    return cfg
