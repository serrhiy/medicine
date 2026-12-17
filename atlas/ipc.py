"""Single-instance guard + command channel (QLocalServer / QLocalSocket).

The running app listens on a per-user local socket.  `atlas-trigger select|fullscreen|quiz|quit`
sends one command; on Wayland (no global hotkeys for apps) the user binds `atlas-trigger select`
to a key combination in the desktop settings.  Starting `atlas` twice just forwards "show".
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import logging
import sys

from PySide6.QtCore import QByteArray, QCoreApplication, QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

log = logging.getLogger("atlas.ipc")

COMMANDS = ("select", "fullscreen", "quiz", "show", "rebuild", "quit")


def server_name() -> str:
    user = getpass.getuser()
    return "atlas-" + hashlib.sha1(user.encode()).hexdigest()[:10]


def send_command(cmd: str, timeout_ms: int = 1500, name: str | None = None) -> bool:
    """Send a command to the running instance. Returns False if no instance is running."""
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command {cmd!r}; expected one of {COMMANDS}")
    QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
    sock = QLocalSocket()
    sock.connectToServer(name or server_name())
    if not sock.waitForConnected(timeout_ms):
        return False
    sock.write(QByteArray((cmd + "\n").encode()))
    sock.flush()
    sock.waitForBytesWritten(timeout_ms)
    ok = sock.waitForReadyRead(timeout_ms) and bytes(sock.readAll().data()).strip() == b"ok"
    sock.disconnectFromServer()
    return ok


class CommandServer(QObject):
    """Owns the local server; emits `command(str)` for each received command."""

    command = Signal(str)

    def __init__(self, name: str | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self.name = name or server_name()
        self.server = QLocalServer(self)
        self.server.newConnection.connect(self._on_connection)

    def listen(self) -> bool:
        """Start listening. Returns False if another instance already owns the socket."""
        probe = QLocalSocket()
        probe.connectToServer(self.name)
        if probe.waitForConnected(300):
            probe.disconnectFromServer()
            return False
        QLocalServer.removeServer(self.name)  # stale socket file after a crash
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        ok = self.server.listen(self.name)
        if not ok:
            log.error("cannot listen on %s: %s", self.name, self.server.errorString())
        return ok

    def close(self) -> None:
        self.server.close()

    def _on_connection(self) -> None:
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            sock.readyRead.connect(lambda s=sock: self._on_ready(s))
            sock.disconnected.connect(sock.deleteLater)
            if sock.bytesAvailable():  # data may have arrived before readyRead was connected
                self._on_ready(sock)

    def _on_ready(self, sock: QLocalSocket) -> None:
        while sock.canReadLine():
            cmd = bytes(sock.readLine().data()).decode(errors="replace").strip()
            if cmd in COMMANDS:
                sock.write(b"ok\n")
                sock.flush()
                log.info("ipc command: %s", cmd)
                self.command.emit(cmd)
            else:
                sock.write(b"error\n")
                sock.flush()


def trigger_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="atlas-trigger",
        description="Send a command to the running atlas app (bind this to a key in your desktop settings).",
    )
    ap.add_argument("command", nargs="?", default="select", choices=COMMANDS)
    args = ap.parse_args(argv)
    if send_command(args.command):
        return 0
    print("atlas is not running (start it with `atlas`)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(trigger_main())
