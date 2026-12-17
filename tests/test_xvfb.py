"""Integration: a real `mss` capture of a virtual X display showing an atlas photo -> recognition.

Skipped when Xvfb is not installed (`sudo apt install xvfb`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("Xvfb") is None or not sys.platform.startswith("linux"), reason="Xvfb not available"
)


@pytest.fixture()
def xvfb():
    display = ":97"
    proc = subprocess.Popen(["Xvfb", display, "-screen", "0", "1280x1024x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    yield display
    proc.terminate()
    proc.wait(5)


def test_mss_capture_on_xvfb_recognizes_photo(xvfb, catalog, tmp_path):
    entry = catalog.find("Тигрове серце", "macro")[0]
    img = catalog.image_path(entry.images[0])
    env = {**os.environ, "DISPLAY": xvfb, "QT_QPA_PLATFORM": "xcb", "XDG_SESSION_TYPE": "x11"}
    # show the photo in a plain Qt window on the virtual display
    viewer = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from PySide6.QtWidgets import QApplication, QLabel; from PySide6.QtGui import QPixmap;"
         "a=QApplication([]); l=QLabel(); l.setPixmap(QPixmap(sys.argv[1])); l.move(200,150); l.show(); a.exec()",
         str(img)],
        env=env,
    )
    try:
        time.sleep(3.0)
        code = (
            "from atlas.grabber.mss_backend import MssGrabber; from atlas.catalog import Catalog;"
            "from atlas.recognizer import Recognizer; from atlas.pipeline import analyze;"
            "shots = MssGrabber().grab(); c = Catalog.load(); r = Recognizer.from_config(c);"
            "f = analyze(shots[0], r, 'macro', None, detect_all=True);"
            "print(shots[0].image.size, [x.recognition.top[0].id for x in f])"
        )
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        assert "(1280, 1024)" in out.stdout
        assert entry.id in out.stdout, out.stdout
    finally:
        viewer.terminate()
        viewer.wait(5)
