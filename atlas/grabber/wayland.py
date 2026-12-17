"""Wayland capture: xdg-desktop-portal Screenshot (D-Bus) with CLI fallbacks.

On Wayland, applications cannot read the screen directly (mss does not work) and cannot place windows
at absolute coordinates.  The portal returns a PNG file URI; with interactive=True the compositor shows
its own area-selection UI, so atlas does not need its own selection window.
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import shutil
import subprocess
import tempfile
import urllib.parse
from pathlib import Path

from PIL import Image

from .base import CaptureError, MonitorShot, PermissionDenied, ScreenGrabber

log = logging.getLogger("atlas.grabber")


def _whole_desktop_shots(img: Image.Image, qt_screens, preselected: bool = False) -> list[MonitorShot]:
    """Split a whole-desktop image into per-monitor shots using Qt screen geometries."""
    if preselected or not qt_screens:
        w, h = img.size
        return [MonitorShot(img, (0.0, 0.0, float(w), float(h)), 1.0, "desktop", preselected)]
    # desktop bounding box in logical units
    minx = min(g[0] for g, _, _ in qt_screens)
    miny = min(g[1] for g, _, _ in qt_screens)
    maxx = max(g[0] + g[2] for g, _, _ in qt_screens)
    scale = img.size[0] / (maxx - minx) if maxx > minx else 1.0
    shots = []
    for (x, y, w, h), _dpr, name in qt_screens:
        box = (int((x - minx) * scale), int((y - miny) * scale), int((x - minx + w) * scale), int((y - miny + h) * scale))
        shots.append(MonitorShot(img.crop(box), (x, y, w, h), scale, name))
    return shots


class PortalGrabber(ScreenGrabber):
    """org.freedesktop.portal.Screenshot via jeepney (pure-Python D-Bus)."""

    name = "portal"
    supports_interactive = True
    TIMEOUT = 120.0  # the user may take a while in the interactive dialog

    def __init__(self, qt_screens=None):
        self.qt_screens = qt_screens

    def available(self) -> bool:
        if not os.environ.get("DBUS_SESSION_BUS_ADDRESS") and not Path(f"/run/user/{os.getuid()}/bus").exists():
            return False
        try:
            import jeepney  # noqa: F401
        except ImportError:
            return False
        return True

    def grab(self, interactive: bool = False) -> list[MonitorShot]:
        uri = self.request_screenshot(interactive)
        path = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path))
        try:
            img = Image.open(path).convert("RGB")
        finally:
            with contextlib.suppress(OSError):
                path.unlink()  # the portal leaves the file in ~/Pictures - do not litter
        return _whole_desktop_shots(img, self.qt_screens, preselected=interactive)

    def request_screenshot(self, interactive: bool) -> str:
        from jeepney import DBusAddress, MatchRule, message_bus, new_method_call
        from jeepney.io.blocking import Proxy, open_dbus_connection

        token = "atlas_" + secrets.token_hex(6)
        with open_dbus_connection(bus="SESSION") as conn:
            sender = conn.unique_name.lstrip(":").replace(".", "_")
            req_path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
            rule = MatchRule(type="signal", interface="org.freedesktop.portal.Request", member="Response", path=req_path)
            Proxy(message_bus, conn).AddMatch(rule)
            portal = DBusAddress("/org/freedesktop/portal/desktop", bus_name="org.freedesktop.portal.Desktop",
                                 interface="org.freedesktop.portal.Screenshot")
            opts = {"handle_token": ("s", token), "interactive": ("b", interactive), "modal": ("b", True)}
            with conn.filter(rule) as queue:
                reply = conn.send_and_get_reply(new_method_call(portal, "Screenshot", "sa{sv}", ("", opts)))
                if reply.header.message_type.name == "error":
                    raise CaptureError(f"portal error: {reply.body}")
                msg = conn.recv_until_filtered(queue, timeout=self.TIMEOUT)
        return parse_portal_response(msg.body)


def parse_portal_response(body: tuple) -> str:
    """Response(u response, a{sv} results): 0 = success, 1 = cancelled, 2 = other error."""
    code, results = body
    if code == 1:
        raise CaptureError("screenshot cancelled")
    if code != 0:
        raise PermissionDenied(f"xdg-desktop-portal відмовив у знімку екрана (response={code})")
    uri = results.get("uri")
    if isinstance(uri, tuple):  # jeepney variants are (signature, value)
        uri = uri[1]
    if not uri:
        raise CaptureError("portal returned no uri")
    return uri


class _CliGrabber(ScreenGrabber):
    exe = ""
    supports_interactive = True

    def __init__(self, qt_screens=None):
        self.qt_screens = qt_screens

    def available(self) -> bool:
        return shutil.which(self.exe) is not None

    def command(self, out: str, interactive: bool) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError

    def grab(self, interactive: bool = False) -> list[MonitorShot]:
        with tempfile.TemporaryDirectory(prefix="atlas-") as d:
            out = os.path.join(d, "shot.png")
            cmd = self.command(out, interactive)
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180, shell=False)
            if r.returncode != 0 or not os.path.exists(out):
                raise CaptureError(f"{cmd[0]} failed ({r.returncode}): {r.stderr.strip()[:200]}")
            img = Image.open(out).convert("RGB")
            img.load()
        return _whole_desktop_shots(img, self.qt_screens, preselected=interactive)


class GrimGrabber(_CliGrabber):
    """wlroots compositors (sway, Hyprland, river ...): grim [+ slurp for the region]."""

    name = "grim"
    exe = "grim"

    def available(self) -> bool:
        return shutil.which("grim") is not None

    def command(self, out, interactive):
        if interactive:
            if not shutil.which("slurp"):
                raise CaptureError("slurp is required for interactive selection with grim")
            region = subprocess.run(["slurp"], capture_output=True, text=True, timeout=180).stdout.strip()
            if not region:
                raise CaptureError("screenshot cancelled")
            return ["grim", "-g", region, out]
        return ["grim", out]


class GnomeScreenshotGrabber(_CliGrabber):
    name = "gnome-screenshot"
    exe = "gnome-screenshot"

    def command(self, out, interactive):
        return ["gnome-screenshot", "-a", "-f", out] if interactive else ["gnome-screenshot", "-f", out]


class SpectacleGrabber(_CliGrabber):
    name = "spectacle"
    exe = "spectacle"

    def command(self, out, interactive):
        return ["spectacle", "-b", "-n", "-r" if interactive else "-f", "-o", out]
