"""Pick a capture backend from the environment (pure logic, unit-tested)."""

from __future__ import annotations

import logging
import os
import shutil
import sys
from collections.abc import Callable, Mapping

from .base import CaptureError, ScreenGrabber

log = logging.getLogger("atlas.grabber")

WLROOTS_DESKTOPS = ("sway", "hyprland", "river", "wayfire", "labwc", "niri", "dwl")


def session_type(env: Mapping[str, str] | None = None, platform: str | None = None) -> str:
    """'macos' | 'x11' | 'wayland' | 'windows' | 'unknown'."""
    env = os.environ if env is None else env
    platform = platform or sys.platform
    if platform == "darwin":
        return "macos"
    if platform.startswith("win"):
        return "windows"
    st = env.get("XDG_SESSION_TYPE", "").lower()
    if st in ("x11", "wayland"):
        return st
    if env.get("WAYLAND_DISPLAY"):
        return "wayland"
    if env.get("DISPLAY"):
        return "x11"
    return "unknown"


def choose_backend(
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
    portal_ok: bool | None = None,
    preferred: str = "auto",
) -> list[str]:
    """Ordered list of backend names to try."""
    env = os.environ if env is None else env
    if preferred and preferred != "auto":
        return [preferred]
    st = session_type(env, platform)
    if st in ("macos", "windows", "x11"):
        return ["mss"]
    if st == "wayland":
        order: list[str] = []
        if portal_ok is None:
            portal_ok = bool(env.get("DBUS_SESSION_BUS_ADDRESS"))
        if portal_ok:
            order.append("portal")
        desktop = env.get("XDG_CURRENT_DESKTOP", "").lower()
        cli = []
        if which("grim"):
            cli.append("grim")
        if which("gnome-screenshot"):
            cli.append("gnome-screenshot")
        if which("spectacle"):
            cli.append("spectacle")
        # grim only works on wlroots compositors; prefer the desktop's own tool elsewhere
        if "grim" in cli and not any(d in desktop for d in WLROOTS_DESKTOPS):
            cli.remove("grim")
            cli.append("grim")
        if "kde" in desktop and "spectacle" in cli:
            cli.remove("spectacle")
            cli.insert(0, "spectacle")
        return order + cli
    return ["mss"]


def make(name: str, qt_screens=None) -> ScreenGrabber:
    from .mss_backend import MssGrabber
    from .wayland import GnomeScreenshotGrabber, GrimGrabber, PortalGrabber, SpectacleGrabber

    table = {
        "mss": MssGrabber,
        "quartz": MssGrabber,  # mss uses CoreGraphics (CGWindowListCreateImage) on macOS
        "portal": PortalGrabber,
        "grim": GrimGrabber,
        "gnome-screenshot": GnomeScreenshotGrabber,
        "spectacle": SpectacleGrabber,
    }
    if name not in table:
        raise CaptureError(f"unknown capture backend {name!r}")
    return table[name](qt_screens=qt_screens)


def create_grabber(preferred: str = "auto", qt_screens=None) -> ScreenGrabber:
    for name in choose_backend(preferred=preferred):
        g = make(name, qt_screens)
        if g.available():
            log.info("capture backend: %s (session %s)", name, session_type())
            return g
    raise CaptureError("no screen capture backend available for this session")
