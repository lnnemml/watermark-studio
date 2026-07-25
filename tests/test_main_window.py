"""Headless tests for MainWindow re-open behavior (D14).

Covers the single-file-per-session fix: loading a second file replaces the
first, a running job blocks a new load, and a window-wide drop routes through
the loader. Qt runs headless via the ``offscreen`` platform plugin.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


@pytest.fixture
def two_photos(tmp_path):
    a = str(tmp_path / "a.png")
    b = str(tmp_path / "b.png")
    cv2.imwrite(a, np.zeros((40, 60, 3), dtype=np.uint8))
    cv2.imwrite(b, np.full((30, 50, 3), 200, dtype=np.uint8))
    return a, b


def test_accepts_drops(qapp):
    from ui.main_window import MainWindow

    win = MainWindow()
    try:
        assert win.acceptDrops() is True
    finally:
        win.close()


def test_reopen_replaces_current_file(qapp, two_photos):
    from ui.main_window import MainWindow, _PAGE_PREVIEW

    a, b = two_photos
    win = MainWindow()
    try:
        win._on_file_dropped(a)
        assert win._stack.currentIndex() == _PAGE_PREVIEW
        assert win._current_info.path == a
        # Re-open (impossible before D14) fully swaps the loaded media.
        win._on_file_dropped(b)
        assert win._current_info.path == b
        assert win._current_info.width == 50
    finally:
        win.close()


def test_load_blocked_during_processing(qapp, two_photos, monkeypatch):
    from ui import main_window
    from ui.main_window import MainWindow

    a, b = two_photos
    calls: list[str] = []
    monkeypatch.setattr(
        main_window.QMessageBox,
        "information",
        lambda *args, **kwargs: calls.append(args[1]),
    )

    win = MainWindow()
    try:
        win._on_file_dropped(a)
        win._worker = object()  # pretend a job is running
        win._on_file_dropped(b)
        assert win._current_info.path == a  # blocked
        assert calls == ["Processing in progress"]
    finally:
        win._worker = None
        win.close()


def test_first_supported_path_filters_extensions(qapp, tmp_path):
    from PySide6.QtCore import QMimeData, QUrl

    from ui.main_window import MainWindow

    good = str(tmp_path / "clip.mp4")
    bad = str(tmp_path / "notes.txt")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(bad), QUrl.fromLocalFile(good)])

    class _Evt:
        def mimeData(self):
            return mime

    assert MainWindow._first_supported_path(_Evt()) == os.path.abspath(good)

    mime_none = QMimeData()
    mime_none.setUrls([QUrl.fromLocalFile(bad)])

    class _EvtNone:
        def mimeData(self):
            return mime_none

    assert MainWindow._first_supported_path(_EvtNone()) is None
