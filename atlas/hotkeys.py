"""Global hotkeys via pynput (macOS, X11).  Wayland: not possible -> use `atlas-trigger`."""

from __future__ import annotations

import logging
from collections.abc import Callable

from .grabber import session_type

log = logging.getLogger("atlas.hotkeys")


def hotkeys_supported() -> bool:
    return session_type() in ("macos", "x11", "windows")


class HotkeyListener:
    """Calls the callbacks from pynput's thread; the caller must marshal to the Qt thread (signals)."""

    def __init__(self, bindings: dict[str, Callable[[], None]]):
        self.bindings = bindings
        self._listener = None

    def start(self) -> bool:
        if not hotkeys_supported():
            log.warning("global hotkeys are not available in a %s session; bind `atlas-trigger select` "
                        "to a shortcut in your desktop settings", session_type())
            return False
        try:
            from pynput import keyboard
        except Exception as exc:  # pragma: no cover - depends on the platform
            log.error("pynput unavailable (%s); use atlas-trigger", exc)
            return False
        try:
            self._listener = keyboard.GlobalHotKeys(self.bindings)
            self._listener.start()
        except Exception as exc:  # pragma: no cover
            log.error("cannot register hotkeys %s: %s (macOS: grant Accessibility/Input Monitoring)", list(self.bindings), exc)
            return False
        log.info("hotkeys: %s", ", ".join(self.bindings))
        return True

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
