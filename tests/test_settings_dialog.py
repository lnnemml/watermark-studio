"""Headless smoke tests for the Settings dialog and output templating (D14).

Qt runs headless via the ``offscreen`` platform plugin, set before PySide6 is
imported anywhere. ``config`` is redirected to a tmp file so the real settings
are never touched.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

import config


@pytest.fixture
def tmp_config(tmp_path, monkeypatch):
    """Point config at a throwaway settings.json under tmp_path."""
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setattr(config, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_dir / "settings.json")
    return cfg_dir


# --- Output templating (pure, no Qt beyond the import) ----------------------

from ui.main_window import build_output_path  # noqa: E402


def test_default_template(tmp_path):
    settings = {"output_dir": str(tmp_path / "out")}  # no output_template key
    out = build_output_path("/x/beach.mp4", settings, ".mp4")
    assert out.endswith("beach_clean.mp4")


def test_custom_template_date(tmp_path):
    settings = {
        "output_dir": str(tmp_path / "out"),
        "output_template": "{stem}-{date}",
    }
    out = build_output_path("/x/clip.mp4", settings, ".mp4")
    name = os.path.basename(out)
    assert name.startswith("clip-")
    assert name.endswith(".mp4")
    # {date} rendered as YYYY-MM-DD → four leading digits after the dash.
    assert name[len("clip-"):len("clip-") + 4].isdigit()


def test_bad_template_falls_back(tmp_path):
    settings = {
        "output_dir": str(tmp_path / "out"),
        "output_template": "{unknown_var}",
    }
    out = build_output_path("/x/clip.mp4", settings, ".mp4")
    assert out.endswith("clip_clean.mp4")


# --- SettingsDialog smoke ---------------------------------------------------

pytest.importorskip("PySide6")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


def test_settings_dialog_loads_defaults(qapp, tmp_config):
    from ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog()
    try:
        assert dialog._output_edit.text() == config.DEFAULTS["output_dir"]
        assert dialog._feather_spin.value() == config.DEFAULTS["feather_px"]
        assert dialog._vram_combo.currentData() == config.DEFAULTS["vram_preset"]
        assert dialog._template_edit.text() == config.DEFAULTS["output_template"]
    finally:
        dialog.deleteLater()


def test_settings_dialog_apply_persists(qapp, tmp_config):
    from ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog()
    try:
        dialog._feather_spin.setValue(4)
        dialog._template_edit.setText("{stem}_done")
        dialog._vram_combo.setCurrentIndex(dialog._vram_combo.findData("cpu_only"))
        dialog._apply()

        saved = config.load()
        assert saved["feather_px"] == 4
        assert saved["output_template"] == "{stem}_done"
        assert saved["vram_preset"] == "cpu_only"
    finally:
        dialog.deleteLater()


def test_settings_dialog_blank_template_defaults(qapp, tmp_config):
    from ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog()
    try:
        dialog._template_edit.setText("   ")
        dialog._apply()
        assert config.load()["output_template"] == "{stem}_clean"
    finally:
        dialog.deleteLater()
