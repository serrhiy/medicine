"""The desktop app: tray icon, hotkeys / IPC, capture -> selection -> recognition -> cards."""

from __future__ import annotations

import logging
import sys
import traceback
from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

from . import paths
from .catalog import Catalog
from .config import load_config, save_config, setup_logging, state_dir
from .grabber import CaptureError, MonitorShot, PermissionDenied, ScreenGrabber, create_grabber, session_type
from .hotkeys import HotkeyListener
from .ipc import CommandServer, send_command
from .pipeline import Finding, analyze
from .recognizer import Recognizer
from .ui import strings as S
from .ui.results import ResultSession
from .ui.selection import SelectionSession

log = logging.getLogger("atlas.app")


class _Task(QRunnable):
    def __init__(self, fn: Callable, done: Callable, fail: Callable):
        super().__init__()
        self.fn, self.done, self.fail = fn, done, fail

    def run(self) -> None:
        try:
            res = self.fn()
        except Exception as exc:
            log.error("background task failed: %s\n%s", exc, traceback.format_exc())
            self.fail(exc)
            return
        self.done(res)


def qt_screens() -> list[tuple[tuple[float, float, float, float], float, str]]:
    out = []
    for s in QGuiApplication.screens():
        g = s.geometry()
        out.append(((float(g.x()), float(g.y()), float(g.width()), float(g.height())), s.devicePixelRatio(), s.name()))
    return out


def app_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#7b2d8b"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(4, 4, 56, 56)
    p.setPen(QColor("white"))
    f = p.font()
    f.setPixelSize(34)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "A")
    p.end()
    return QIcon(pm)


class Controller(QObject):
    """Wires everything together. All UI work happens on the Qt thread; capture and recognition
    run in a worker thread and come back through signals."""

    _recognizer_ready = Signal(object)
    _results_ready = Signal(object, object, object)  # findings, shot, overlay flag
    _failed = Signal(str)
    hotkey = Signal(str)

    def __init__(
        self,
        catalog: Catalog,
        recognizer_factory: Callable[[], Recognizer],
        grabber: ScreenGrabber | None = None,
        config: dict | None = None,
        overlay_mode: bool | None = None,
    ):
        super().__init__()
        self.catalog = catalog
        self.cfg = config or load_config()
        self.recognizer_factory = recognizer_factory
        self.recognizer: Recognizer | None = None
        self._grabber = grabber
        self.mode = "both"  # macro and micro are always searched together
        self.training = bool(self.cfg["training"].get("enabled", False))
        self.overlay_mode = session_type() == "wayland" if overlay_mode is None else overlay_mode
        self.pool = QThreadPool.globalInstance()
        self.sessions: list[ResultSession] = []
        self.selection: SelectionSession | None = None
        self.busy = False
        self._pending: Callable[[], None] | None = None
        self._recognizer_ready.connect(self._on_recognizer)
        self._results_ready.connect(self._show_results)
        self._failed.connect(self._on_failed)
        self.hotkey.connect(self.handle_command)
        self.on_message: Callable[[str], None] = lambda m: log.info("message: %s", m)

    # ------------------------------------------------------------------ recognizer
    def load_recognizer_async(self) -> None:
        self.pool.start(_Task(self.recognizer_factory, self._recognizer_ready.emit, lambda e: self._failed.emit(str(e))))

    def _on_recognizer(self, rec: Recognizer) -> None:
        self.recognizer = rec
        log.info("recognizer ready: %s", rec.config.key())
        if self._pending:
            p, self._pending = self._pending, None
            p()

    @property
    def grabber(self) -> ScreenGrabber:
        if self._grabber is None:
            self._grabber = create_grabber(self.cfg["capture"].get("backend", "auto"), qt_screens())
        return self._grabber

    # ------------------------------------------------------------------ commands
    def handle_command(self, cmd: str) -> None:
        if cmd == "select":
            self.start_select()
        elif cmd == "fullscreen":
            self.start_fullscreen()
        elif cmd == "quiz":
            self.open_quiz()
        elif cmd == "rebuild":
            self.rebuild_index()
        elif cmd == "show":
            self.on_message("Atlas працює. " + S.TRAY_SELECT + ": " + self.cfg["hotkeys"]["select"])
        elif cmd == "quit":
            QApplication.quit()

    def _grab(self, interactive: bool = False) -> list[MonitorShot] | None:
        try:
            return self.grabber.grab(interactive=interactive)
        except PermissionDenied as exc:
            self._on_failed(str(exc))
        except CaptureError as exc:
            if "cancel" not in str(exc):
                self._on_failed(f"Не вдалося зробити знімок екрана: {exc}")
        return None

    def start_select(self) -> None:
        if self.selection is not None:
            return
        self.close_results()
        shots = self._grab()
        if not shots:
            return
        if len(shots) == 1 and shots[0].preselected:
            self._analyze(shots[0], None, detect_all=False)
            return
        self.selection = SelectionSession(shots)
        self.selection.selected.connect(self._on_selected)
        self.selection.cancelled.connect(self._on_selection_cancelled)
        self.selection.start()

    def _on_selection_cancelled(self) -> None:
        self.selection = None

    def _on_selected(self, shot: MonitorShot, rect) -> None:
        self.selection = None
        self._analyze(shot, rect, detect_all=False)

    def start_fullscreen(self) -> None:
        self.close_results()
        shots = self._grab()
        if not shots:
            return
        for shot in shots:
            self._analyze(shot, None, detect_all=True)

    def _analyze(self, shot: MonitorShot, rect, detect_all: bool) -> None:
        if self.recognizer is None:
            self.on_message(S.WORKING)
            self._pending = lambda: self._analyze(shot, rect, detect_all)
            return
        rec, mode = self.recognizer, self.mode
        self.busy = True
        self.pool.start(_Task(lambda: analyze(shot, rec, mode, rect, detect_all),
                              lambda f: self._results_ready.emit(f, shot, rect),
                              lambda e: self._failed.emit(str(e))))

    def _show_results(self, findings: list[Finding], shot: MonitorShot, rect) -> None:
        self.busy = False
        if not findings:
            self.on_message(S.NOTHING_FOUND)
            return
        ui = self.cfg["ui"]
        sess = ResultSession(
            findings[: int(ui.get("max_cards", 8))],
            self.catalog,
            mode="overlay" if self.overlay_mode else "windows",
            training=self.training,
            reveal_seconds=int(self.cfg["training"].get("reveal_seconds", 0)),
            card_width=int(ui.get("card_width", 340)),
            screen_rect=shot.geometry if self.overlay_mode else None,
            background=shot.image if self.overlay_mode else None,
        )
        sess.finished.connect(lambda s=sess: self.sessions.remove(s) if s in self.sessions else None)
        self.sessions.append(sess)
        sess.show()

    def close_results(self) -> None:
        for s in list(self.sessions):
            s.close_all()

    def _on_failed(self, msg: str) -> None:
        self.busy = False
        log.error(msg)
        self.on_message(msg)

    # ------------------------------------------------------------------ settings
    def set_training(self, on: bool) -> None:
        self.training = on
        self.cfg["training"]["enabled"] = on
        self._save()

    def _save(self) -> None:
        try:
            save_config(self.cfg)
        except Exception as exc:  # pragma: no cover
            log.warning("cannot save config: %s", exc)

    def rebuild_index(self) -> None:
        def work():
            from .recognizer import EmbeddingIndex

            for name in set(self.recognizer.config.encoders.values()) if self.recognizer else []:
                EmbeddingIndex.build_or_load(self.catalog, name, force=True)
            return self.recognizer_factory()

        self.pool.start(_Task(work, lambda r: (self._recognizer_ready.emit(r), self.on_message(S.INDEX_REBUILT)),
                              lambda e: self._failed.emit(str(e))))

    def open_quiz(self) -> None:
        from .trainer import Quiz, QuizStats
        from .ui.quiz import QuizWindow

        stats = QuizStats(state_dir() / "quiz.sqlite")
        self._quiz = QuizWindow(Quiz(self.catalog, stats, "both"))
        self._quiz.show()
        self._quiz.raise_()


class Tray(QObject):
    def __init__(self, ctl: Controller):
        super().__init__()
        self.ctl = ctl
        self.icon = QSystemTrayIcon(app_icon())
        self.icon.setToolTip(S.APP_NAME)
        menu = QMenu()
        hk = ctl.cfg["hotkeys"]
        menu.addAction(f"{S.TRAY_SELECT}  ({hk['select']})", ctl.start_select)
        menu.addAction(f"{S.TRAY_FULLSCREEN}  ({hk['fullscreen']})", ctl.start_fullscreen)
        menu.addSeparator()
        tr = QAction(S.TRAY_TRAINING, menu, checkable=True)
        tr.setChecked(ctl.training)
        tr.toggled.connect(ctl.set_training)
        menu.addAction(tr)
        menu.addAction(S.TRAY_QUIZ, ctl.open_quiz)
        menu.addSeparator()
        menu.addAction(S.TRAY_REBUILD, ctl.rebuild_index)
        menu.addAction(S.TRAY_QUIT, QApplication.quit)
        self.menu = menu
        self.icon.setContextMenu(menu)
        ctl.on_message = self.message

    def show(self) -> None:
        self.icon.show()

    def message(self, text: str) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable() and self.icon.isVisible():
            self.icon.showMessage(S.APP_NAME, text, QSystemTrayIcon.MessageIcon.Information, 4000)
        else:
            log.info("%s", text)
            if len(text) > 60:
                QMessageBox.information(None, S.APP_NAME, text)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    logfile = setup_logging()
    log.info("starting atlas (log: %s, session: %s)", logfile, session_type())
    app = QApplication(argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("atlas")
    app.setWindowIcon(app_icon())
    server = CommandServer()
    if not server.listen():
        log.info("atlas is already running - forwarding 'show'")
        send_command("show")
        return 0
    try:
        catalog = Catalog.load()
    except FileNotFoundError as exc:
        QMessageBox.critical(None, S.APP_NAME, str(exc))
        return 1
    ctl = Controller(catalog, lambda: Recognizer.from_config(catalog))
    server.command.connect(ctl.handle_command)
    tray = Tray(ctl)
    if QSystemTrayIcon.isSystemTrayAvailable():
        tray.show()
    else:
        log.warning("no system tray (GNOME needs the AppIndicator extension); use atlas-trigger quiz|select|quit")
    hk = ctl.cfg["hotkeys"]
    listener = HotkeyListener({hk["select"]: lambda: ctl.hotkey.emit("select"),
                               hk["fullscreen"]: lambda: ctl.hotkey.emit("fullscreen")})
    listener.start()
    ctl.load_recognizer_async()
    QTimer.singleShot(0, lambda: log.info("data: %s", paths.data_dir()))
    rc = app.exec()
    listener.stop()
    server.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
