"""Tests for the batch queue (D12).

The heavy pipeline logic is already covered by the job-runner suites; here we
cover the reusable output-path helper, the BatchItem dataclass, and light Qt
smoke tests for the dialog (skipped if PySide6 is unavailable).

Qt runs headless via the ``offscreen`` platform plugin, set before PySide6 is
imported anywhere.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import config

# --- build_output_path (importing it pulls in PySide6, which is a hard dep) ---

from ui.main_window import build_output_path  # noqa: E402


def _settings(tmp_path) -> dict:
    return {"output_dir": str(tmp_path / "out")}


def test_build_output_path_creates_dir_and_names(tmp_path):
    settings = _settings(tmp_path)
    out = build_output_path("/some/where/beach.mp4", settings, ".mp4")
    assert out.endswith("beach_clean.mp4")
    assert os.path.isdir(os.path.dirname(out))  # output dir created


def test_build_output_path_collision(tmp_path):
    settings = _settings(tmp_path)
    first = build_output_path("/x/clip.mp4", settings, ".mp4")
    # Materialize the first result so the next call must dodge it.
    open(first, "w").close()
    second = build_output_path("/x/clip.mp4", settings, ".mp4")
    assert first.endswith("clip_clean.mp4")
    assert second.endswith("clip_clean_2.mp4")


def test_build_output_path_ext(tmp_path):
    settings = _settings(tmp_path)
    out = build_output_path("/x/photo.jpg", settings, ".png")
    assert out.endswith("photo_clean.png")


def test_batch_item_defaults():
    from core.media_probe import MediaInfo
    from ui.batch_worker import BatchItem

    info = MediaInfo(path="/x/a.mp4", media_type="video", width=1080, height=1920)
    item = BatchItem(
        path="/x/a.mp4",
        info=info,
        output_path="/out/a_clean.mp4",
        mask=np.zeros((100, 100), dtype=np.uint8),
    )
    assert item.status == "Pending"
    assert item.info.media_type == "video"
    assert item.mask.shape == (100, 100)


# --- Qt smoke tests ---------------------------------------------------------

pytest.importorskip("PySide6")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


@pytest.fixture
def empty_presets(tmp_path, monkeypatch):
    """Point preset_manager at an empty presets dir."""
    presets = tmp_path / "presets"

    def fake_get(key):
        if key == "presets_dir":
            return str(presets)
        return config.DEFAULTS[key]

    monkeypatch.setattr(config, "get", fake_get)
    return presets


def test_batch_dialog_creates(qapp, empty_presets):
    from ui.batch_dialog import BatchDialog

    dialog = BatchDialog()
    try:
        assert dialog._table.rowCount() == 0
        assert dialog._table.columnCount() == 4  # File | Resolution | Preset | Status
    finally:
        dialog.deleteLater()


def test_batch_dialog_auto_assign(qapp, empty_presets):
    from core import preset_manager
    from core.media_probe import MediaInfo
    from ui.batch_dialog import _COL_PRESET, BatchDialog

    # Save a 1080×1920 preset into the (monkeypatched) empty presets dir.
    mask = np.zeros((1920, 1080), dtype=np.uint8)
    mask[:10, :10] = 255
    preset_manager.save_preset("Corner", mask, 1080, 1920)

    dialog = BatchDialog()
    try:
        # Matching file → first preset auto-selected (index 1, past "(none)").
        match = MediaInfo(
            path="/x/clip.mp4", media_type="video", width=1080, height=1920
        )
        dialog._add_row(match)
        combo = dialog._table.cellWidget(0, _COL_PRESET)
        assert combo.count() == 2  # "(none)" + the matching preset
        assert combo.currentIndex() == 1
        assert combo.currentData()["name"] == "Corner"
        assert dialog._preset_for_row(0) is not None

        # Non-matching resolution → only "(none)", no preset assigned.
        other = MediaInfo(
            path="/x/wide.mp4", media_type="video", width=1920, height=1080
        )
        dialog._add_row(other)
        combo2 = dialog._table.cellWidget(1, _COL_PRESET)
        assert combo2.count() == 1
        assert combo2.currentData() is None
        assert dialog._preset_for_row(1) is None
    finally:
        dialog.deleteLater()


def test_batch_dialog_no_presets_message(qapp, empty_presets, monkeypatch):
    from ui import batch_dialog
    from ui.batch_dialog import BatchDialog

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        batch_dialog.QMessageBox,
        "information",
        lambda *args, **kwargs: calls.append((args[1], args[2])),
    )

    dialog = BatchDialog()
    try:
        dialog._on_process_all()
        assert len(calls) == 1
        title, body = calls[0]
        assert "preset" in body.lower()
        assert dialog._worker is None  # never started a worker
    finally:
        dialog.deleteLater()
