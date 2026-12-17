"""Catalog data model: entries extracted from the atlases plus user-supplied extra photos."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from . import paths

Kind = Literal["macro", "micro"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Entry:
    id: str
    kind: Kind
    title: str
    aliases: list[str] = field(default_factory=list)
    stain: str = ""
    description: str = ""
    images: list[str] = field(default_factory=list)  # relative to catalog dir
    source_pages: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # left-column captions that are not stains
    # exam list ("Перелік мікро- та макропрепаратів до іспиту"): numbers and section
    exam: list[int] = field(default_factory=list)
    section: str = ""
    # explanations from the workbooks ("1 – кардіоміоцити, 2 – грануляційна тканина ...")
    workbook_notes: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # e.g. "атлас мікропрепаратів, с. 12", "РЗ 3.3, с. 10"
    # other names under which the very same photo appears in the course materials (workbooks)
    also_named: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Entry:
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def normalize_title(s: str) -> str:
    """Case/quote/whitespace-insensitive key used for matching titles."""
    s = unicodedata.normalize("NFC", s).lower()
    s = s.replace("’", "'").replace("ʼ", "'")
    s = re.sub(r"[«»\"“”„]", "", s)
    return re.sub(r"\s+", " ", s).strip()


class Catalog:
    def __init__(self, entries: list[Entry], root: Path | None = None):
        self.entries = entries
        self.root = root or paths.catalog_dir()
        self._by_id = {e.id: e for e in entries}

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def get(self, entry_id: str) -> Entry:
        return self._by_id[entry_id]

    def of_kind(self, kind: str) -> list[Entry]:
        if kind in ("both", "all", None):
            return list(self.entries)
        return [e for e in self.entries if e.kind == kind]

    def find(self, title: str, kind: str | None = None) -> list[Entry]:
        key = normalize_title(title)
        out = [e for e in self.entries if normalize_title(e.title).startswith(key)]
        if kind:
            out = [e for e in out if e.kind == kind]
        return out

    def image_path(self, rel: str) -> Path:
        return self.root / rel

    def image_paths(self, entry: Entry) -> list[Path]:
        return [self.image_path(r) for r in entry.images]

    def extra_images(self, extra_root: Path | None = None) -> dict[str, list[Path]]:
        """User photos in data/extra/<id>/ become additional references for that entry."""
        root = extra_root or paths.extra_dir()
        out: dict[str, list[Path]] = {}
        if not root.is_dir():
            return out
        for d in sorted(root.iterdir()):
            if d.is_dir() and d.name in self._by_id:
                files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
                if files:
                    out[d.name] = files
        return out

    def fingerprint(self, extra_root: Path | None = None) -> str:
        """Hash of catalog.json + extra files; the embedding index is rebuilt when it changes."""
        h = hashlib.sha256()
        cp = self.root / "catalog.json"
        if cp.exists():
            h.update(cp.read_bytes())
        else:
            h.update(json.dumps([e.to_dict() for e in self.entries], ensure_ascii=False).encode())
        for eid, files in self.extra_images(extra_root).items():
            for f in files:
                st = f.stat()
                h.update(f"{eid}/{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
        return h.hexdigest()[:16]

    def save(self, path: Path | None = None) -> Path:
        path = path or self.root / "catalog.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([e.to_dict() for e in self.entries], ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> Catalog:
        path = path or paths.catalog_path()
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run: python -m atlas.ingest data/raw/macro.pdf data/raw/micro.pdf"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([Entry.from_dict(d) for d in data], root=path.parent)
