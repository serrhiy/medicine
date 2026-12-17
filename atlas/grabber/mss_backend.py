"""mss backend: X11, macOS (CoreGraphics), Windows."""

from __future__ import annotations

import logging
import sys

from PIL import Image

from .base import MonitorShot, PermissionDenied, ScreenGrabber, looks_black

log = logging.getLogger("atlas.grabber")

MAC_PERMISSION_HELP = (
    "macOS заблокувала знімок екрана. Відкрийте «Системні параметри → Приватність і безпека → "
    "Запис екрана» (Screen Recording), увімкніть дозвіл для Terminal/Python (або Atlas.app) і "
    "перезапустіть програму."
)


class MssGrabber(ScreenGrabber):
    name = "mss"

    def __init__(self, qt_screens: list[tuple[tuple[float, float, float, float], float, str]] | None = None):
        # qt_screens: [(logical geometry, devicePixelRatio, name)], used to map mss monitors to Qt screens
        self.qt_screens = qt_screens

    def available(self) -> bool:
        try:
            import mss  # noqa: F401
        except Exception:
            return False
        return True

    def grab(self, interactive: bool = False) -> list[MonitorShot]:
        import mss

        shots = []
        with mss.mss() as sct:
            mons = sct.monitors[1:]
            for i, m in enumerate(mons):
                raw = sct.grab(m)
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                geom, scale, name = self._match(i, m, img.size)
                shots.append(MonitorShot(img, geom, scale, name))
        if sys.platform == "darwin" and shots and all(looks_black(s.image) for s in shots):
            raise PermissionDenied(MAC_PERMISSION_HELP)
        return shots

    def _match(self, i: int, mon: dict, size: tuple[int, int]):
        """mss gives physical (X11) or point (macOS) monitor rects; Qt gives logical rects + DPR."""
        if self.qt_screens:
            # nearest Qt screen by top-left position in either coordinate system
            best = min(
                self.qt_screens,
                key=lambda q: min(
                    abs(q[0][0] - mon["left"]) + abs(q[0][1] - mon["top"]),
                    abs(q[0][0] * q[1] - mon["left"]) + abs(q[0][1] * q[1] - mon["top"]),
                ),
            )
            geom, dpr, name = best
            scale = size[0] / geom[2] if geom[2] else dpr
            return geom, scale, name
        scale = size[0] / mon["width"] if mon["width"] else 1.0
        return (float(mon["left"]), float(mon["top"]), size[0] / scale, size[1] / scale), scale, f"monitor{i + 1}"
