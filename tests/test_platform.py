"""Backend selection, HiDPI coordinate mapping, portal parsing, IPC, config."""

from __future__ import annotations

import pytest
from PIL import Image

from atlas.grabber import MonitorShot, choose_backend, image_to_logical, logical_to_image, session_type
from atlas.grabber.base import looks_black
from atlas.grabber.select import make
from atlas.grabber.wayland import _whole_desktop_shots, parse_portal_response


def which_from(*names):
    return lambda n: f"/usr/bin/{n}" if n in names else None


@pytest.mark.parametrize(
    "env,platform,expected",
    [
        ({}, "darwin", "macos"),
        ({"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}, "linux", "x11"),
        ({"XDG_SESSION_TYPE": "wayland"}, "linux", "wayland"),
        ({"WAYLAND_DISPLAY": "wayland-0"}, "linux", "wayland"),
        ({"DISPLAY": ":1"}, "linux", "x11"),
        ({}, "linux", "unknown"),
    ],
)
def test_session_type(env, platform, expected):
    assert session_type(env, platform) == expected


def test_backend_choice_x11_and_macos():
    assert choose_backend({"XDG_SESSION_TYPE": "x11"}, "linux") == ["mss"]
    assert choose_backend({}, "darwin") == ["mss"]


def test_backend_choice_wayland_gnome():
    env = {"XDG_SESSION_TYPE": "wayland", "XDG_CURRENT_DESKTOP": "ubuntu:GNOME", "DBUS_SESSION_BUS_ADDRESS": "x"}
    order = choose_backend(env, "linux", which_from("grim", "gnome-screenshot"))
    assert order[0] == "portal"
    assert order.index("gnome-screenshot") < order.index("grim")  # grim needs wlroots


def test_backend_choice_wayland_sway_without_portal():
    env = {"XDG_SESSION_TYPE": "wayland", "XDG_CURRENT_DESKTOP": "sway"}
    assert choose_backend(env, "linux", which_from("grim", "slurp"), portal_ok=False) == ["grim"]


def test_backend_choice_kde_prefers_spectacle_and_override():
    env = {"XDG_SESSION_TYPE": "wayland", "XDG_CURRENT_DESKTOP": "KDE"}
    assert choose_backend(env, "linux", which_from("spectacle", "grim"), portal_ok=False)[0] == "spectacle"
    assert choose_backend(env, "linux", preferred="grim") == ["grim"]


def test_make_backends():
    for name in ("mss", "quartz", "portal", "grim", "gnome-screenshot", "spectacle"):
        assert make(name).name in ("mss", "portal", "grim", "gnome-screenshot", "spectacle")


def test_hidpi_coordinate_roundtrip():
    # Retina: second monitor to the right, logical 1440x900 at x=1920, image 2880x1800 physical pixels
    shot = MonitorShot(Image.new("RGB", (2880, 1800)), (1920.0, 0.0, 1440.0, 900.0), 2.0)
    px = logical_to_image(shot, (2020.0, 100.0, 200.0, 50.0))
    assert px == (200, 200, 600, 300)
    back = image_to_logical(shot, (0, 0, 400, 100), offset=(200, 200))
    assert back == (2020.0, 100.0, 200.0, 50.0)
    # clipping to the monitor
    assert logical_to_image(shot, (1900.0, -10.0, 100.0, 100.0)) == (0, 0, 160, 180)


def test_fractional_scaling():
    shot = MonitorShot(Image.new("RGB", (2400, 1350)), (0.0, 0.0, 1600.0, 900.0), 1.5)
    assert logical_to_image(shot, (100.0, 100.0, 200.0, 200.0)) == (150, 150, 450, 450)


def test_wayland_desktop_split_into_monitors():
    img = Image.new("RGB", (3840 + 2560, 2160))
    screens = [((0.0, 0.0, 1920.0, 1080.0), 2.0, "eDP-1"), ((1920.0, 0.0, 1280.0, 1080.0), 2.0, "HDMI-1")]
    shots = _whole_desktop_shots(img, screens)
    assert [s.image.size for s in shots] == [(3840, 2160), (2560, 2160)]
    assert shots[1].geometry == (1920.0, 0.0, 1280.0, 1080.0) and shots[1].scale == 2.0


def test_portal_response_parsing():
    assert parse_portal_response((0, {"uri": ("s", "file:///tmp/x.png")})) == "file:///tmp/x.png"
    from atlas.grabber import CaptureError, PermissionDenied

    with pytest.raises(CaptureError):
        parse_portal_response((1, {}))
    with pytest.raises(PermissionDenied):
        parse_portal_response((2, {}))


def test_black_frame_detection():
    assert looks_black(Image.new("RGB", (800, 600)))
    assert not looks_black(Image.new("RGB", (800, 600), (30, 30, 30)))


def test_config_defaults_and_override(tmp_path, monkeypatch):
    from atlas import config

    monkeypatch.setenv("ATLAS_CONFIG_DIR", str(tmp_path))
    cfg = config.load_config()
    assert cfg["hotkeys"]["select"].endswith("+p")
    cfg["training"]["enabled"] = True
    config.save_config(cfg)
    assert config.load_config()["training"]["enabled"] is True
    (tmp_path / "config.toml").write_text("this is [not toml")
    assert config.load_config()["training"]["enabled"] is False  # broken file -> defaults


def test_mac_hotkey_defaults(monkeypatch):
    from atlas import config

    monkeypatch.setattr(config.sys, "platform", "darwin")
    assert config.platform_defaults()["hotkeys"]["select"] == "<cmd>+<shift>+p"


def _run_client(code: str, timeout: float = 15.0) -> str:
    """Run a client in a separate process (like atlas-trigger) while pumping the Qt event loop."""
    import subprocess
    import sys
    import time

    from PySide6.QtCore import QCoreApplication

    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t = time.time()
    while p.poll() is None and time.time() - t < timeout:
        QCoreApplication.processEvents()
        time.sleep(0.005)
    out, err = p.communicate(timeout=5)
    QCoreApplication.processEvents()
    return out.strip()


def test_ipc_single_instance_and_commands(qapp):
    from atlas.ipc import CommandServer, send_command

    name = "atlas-test-ipc"
    srv = CommandServer(name)
    assert srv.listen()
    second = CommandServer(name)
    assert not second.listen(), "a second instance must not take over the socket"
    got = []
    srv.command.connect(got.append)
    out = _run_client(f"from atlas.ipc import send_command; print(send_command('select', name={name!r}))")
    assert out == "True" and got == ["select"]
    out = _run_client(f"from atlas.ipc import send_command; print(send_command('fullscreen', name={name!r}))")
    assert got == ["select", "fullscreen"]
    srv.close()
    assert not send_command("select", name=name, timeout_ms=200)
    with pytest.raises(ValueError):
        send_command("rm -rf", name=name)


def test_trigger_cli_without_instance(capsys):
    from atlas import ipc

    rc = ipc.trigger_main(["quiz"]) if not ipc.send_command("show", timeout_ms=100) else 0
    assert rc in (0, 1)
