"""User configuration (TOML) and logging setup.

Linux:  ~/.config/atlas/config.toml        (respects XDG_CONFIG_HOME)
macOS:  ~/Library/Application Support/atlas/config.toml
"""

from __future__ import annotations

import copy
import logging
import logging.handlers
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "hotkeys": {
        # pynput syntax; <cmd> is used on macOS instead of <ctrl>
        "select": "<ctrl>+<shift>+p",
        "fullscreen": "<ctrl>+<shift>+o",
    },
    "recognizer": {
        # "encoders": {"macro": "dinov2_s", "micro": "dinov2_s"},   # override atlas/selected_model.json
    },
    "training": {
        "enabled": False,
        "reveal_seconds": 0,  # 0 = only by button; N = reveal automatically after N seconds
    },
    "ui": {
        "card_width": 340,
        "max_cards": 8,
    },
    "capture": {
        "backend": "auto",  # auto | mss | quartz | portal | grim | gnome-screenshot | spectacle
    },
}


def config_dir() -> Path:
    env = os.environ.get("ATLAS_CONFIG_DIR")
    if env:
        return Path(env).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "atlas"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "atlas"


def config_path() -> Path:
    return config_dir() / "config.toml"


def state_dir() -> Path:
    """Logs, quiz statistics (SQLite)."""
    if os.environ.get("ATLAS_CONFIG_DIR"):
        return config_dir()
    if sys.platform == "darwin":
        return config_dir()
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "atlas"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def platform_defaults() -> dict[str, Any]:
    d = copy.deepcopy(DEFAULTS)
    if sys.platform == "darwin":
        d["hotkeys"] = {"select": "<cmd>+<shift>+p", "fullscreen": "<cmd>+<shift>+o"}
    return d


def load_config(path: Path | None = None) -> dict[str, Any]:
    path = path or config_path()
    cfg = platform_defaults()
    if path.exists():
        try:
            cfg = _merge(cfg, tomllib.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:  # broken user config must not break the app
            logging.getLogger("atlas").error("cannot parse %s: %s - using defaults", path, exc)
    return cfg


def save_config(cfg: dict[str, Any], path: Path | None = None) -> Path:
    import tomli_w

    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(cfg), encoding="utf-8")
    return path


def setup_logging(level: int = logging.INFO, to_file: bool = True) -> Path | None:
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    if not to_file:
        return None
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = d / "atlas.log"
    fh = logging.handlers.RotatingFileHandler(f, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    return f
