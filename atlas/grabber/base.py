from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

Rect = tuple[float, float, float, float]  # x, y, w, h


class CaptureError(RuntimeError):
    pass


class PermissionDenied(CaptureError):
    """The OS refused screen capture (macOS 'Screen Recording' permission, portal denied ...)."""


@dataclass
class MonitorShot:
    image: Image.Image  # physical pixels
    geometry: Rect  # logical desktop coordinates of the monitor (Qt)
    scale: float = 1.0  # physical pixels per logical pixel
    name: str = ""
    preselected: bool = False  # the backend already let the user pick a region (portal/slurp)


class ScreenGrabber:
    name = "base"
    supports_interactive = False

    def grab(self, interactive: bool = False) -> list[MonitorShot]:  # pragma: no cover - interface
        raise NotImplementedError

    def available(self) -> bool:
        return True


def logical_to_image(shot: MonitorShot, rect: Rect) -> tuple[int, int, int, int]:
    """Logical desktop rect -> (x0, y0, x1, y1) in the monitor image pixels (clipped)."""
    gx, gy, _, _ = shot.geometry
    x, y, w, h = rect
    s = shot.scale
    x0 = int(round((x - gx) * s))
    y0 = int(round((y - gy) * s))
    x1 = int(round((x + w - gx) * s))
    y1 = int(round((y + h - gy) * s))
    W, H = shot.image.size
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def image_to_logical(shot: MonitorShot, box: tuple[int, int, int, int], offset: tuple[int, int] = (0, 0)) -> Rect:
    """Box in image pixels (optionally relative to a crop starting at `offset`) -> logical desktop rect."""
    gx, gy, _, _ = shot.geometry
    s = shot.scale
    x0, y0, x1, y1 = box
    ox, oy = offset
    return (gx + (x0 + ox) / s, gy + (y0 + oy) / s, (x1 - x0) / s, (y1 - y0) / s)


def looks_black(img: Image.Image, tol: float = 2.0) -> bool:
    """macOS without 'Screen Recording' permission returns black (or wallpaper-only) frames."""
    small = np.asarray(img.convert("L").resize((64, 36)))
    return float(small.max()) <= tol
