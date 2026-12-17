from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MACRO_PDF = RAW / "macro.pdf"
MICRO_PDF = RAW / "micro.pdf"

needs_pdfs = pytest.mark.skipif(
    not (MACRO_PDF.exists() and MICRO_PDF.exists()), reason="data/raw/macro.pdf and micro.pdf are required"
)


@pytest.fixture(scope="session")
def fresh_catalog(tmp_path_factory):
    """Run the ingest from scratch into a temporary directory (tests the code, not a stale catalog)."""
    if not (MACRO_PDF.exists() and MICRO_PDF.exists()):
        pytest.skip("atlas PDFs not available")
    from atlas import ingest

    out = tmp_path_factory.mktemp("catalog")
    cat, issues, stats = ingest.run([MACRO_PDF, MICRO_PDF], out)
    return cat, issues, stats, out


@pytest.fixture(scope="session")
def catalog():
    """The project catalog in data/catalog (built by `python -m atlas.ingest`)."""
    from atlas.catalog import Catalog

    p = ROOT / "data" / "catalog" / "catalog.json"
    if not p.exists():
        pytest.skip("run `python -m atlas.ingest` first")
    return Catalog.load(p)
