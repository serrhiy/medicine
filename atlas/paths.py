"""Project-relative data locations. Override the root with ATLAS_DATA_DIR."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    env = os.environ.get("ATLAS_DATA_DIR")
    return Path(env).expanduser() if env else PROJECT_ROOT / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def catalog_dir() -> Path:
    return data_dir() / "catalog"


def catalog_path() -> Path:
    return catalog_dir() / "catalog.json"


def extra_dir() -> Path:
    return data_dir() / "extra"


def index_dir() -> Path:
    return data_dir() / "index"


def negatives_dir() -> Path:
    return data_dir() / "negatives"


def reports_dir() -> Path:
    return PROJECT_ROOT / "reports"
