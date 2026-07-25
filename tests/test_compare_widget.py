"""Headless Qt smoke test for ui.compare_widget (D13).

Qt runs headless via the ``offscreen`` platform plugin, set before PySide6 is
imported anywhere.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


def test_compare_widget_creates(qapp):
    from ui.compare_widget import CompareWidget

    widget = CompareWidget()
    try:
        before = np.zeros((100, 200, 3), dtype=np.uint8)
        after = np.full((100, 200, 3), 128, dtype=np.uint8)
        widget.set_images(before, after)
        assert widget._before is not None
        assert widget._after is not None
    finally:
        widget.deleteLater()
