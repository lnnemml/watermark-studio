"""Standalone tests for core.preset_manager and MaskModel.load_mask (no Qt).

The presets directory is redirected to ``tmp_path`` by monkeypatching
``config.get`` so tests never touch the real ``~/.config`` directory.
"""

from __future__ import annotations

import numpy as np
import pytest

import config
from core import preset_manager
from core.mask_model import MaskModel


@pytest.fixture(autouse=True)
def _tmp_presets_dir(tmp_path, monkeypatch):
    """Point preset_manager at a throwaway presets dir for every test."""
    presets = tmp_path / "presets"

    def fake_get(key):
        if key == "presets_dir":
            return str(presets)
        return config.DEFAULTS[key]

    monkeypatch.setattr(config, "get", fake_get)
    return presets


def _mask(h: int = 40, w: int = 30, box: int = 8) -> np.ndarray:
    """A (h, w) mask with a filled square near the top-left."""
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[4 : 4 + box, 4 : 4 + box] = 255
    return mask


# --- Round-trip ----------------------------------------------------------


def test_save_and_load():
    mask = _mask()
    json_path = preset_manager.save_preset("Gemini sparkle", mask, 30, 40)
    assert json_path.exists()
    assert json_path.with_suffix(".png").exists()

    loaded, meta = preset_manager.load_preset(json_path)
    np.testing.assert_array_equal(loaded, mask)
    assert meta["name"] == "Gemini sparkle"
    assert meta["width"] == 30
    assert meta["height"] == 40
    assert meta["created"]  # ISO timestamp present


# --- Listing / filtering -------------------------------------------------


def test_list_presets():
    preset_manager.save_preset("HD", _mask(40, 30), 30, 40)
    preset_manager.save_preset("Square", _mask(20, 20), 20, 20)

    hd = preset_manager.list_presets((30, 40))
    assert [p["name"] for p in hd] == ["HD"]

    square = preset_manager.list_presets((20, 20))
    assert [p["name"] for p in square] == ["Square"]

    assert preset_manager.list_presets((99, 99)) == []


def test_list_presets_all():
    preset_manager.save_preset("Bravo", _mask(40, 30), 30, 40)
    preset_manager.save_preset("Alpha", _mask(20, 20), 20, 20)

    names = [p["name"] for p in preset_manager.list_presets()]
    assert names == ["Alpha", "Bravo"]  # sorted by name


# --- MaskModel.load_mask -------------------------------------------------


def test_resolution_mismatch():
    model = MaskModel(30, 40)  # (H=40, W=30)
    wrong = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ValueError):
        model.load_mask(wrong)


def test_load_mask_is_undoable():
    model = MaskModel(30, 40)
    preset = _mask(40, 30)
    model.load_mask(preset)
    np.testing.assert_array_equal(model.get_mask(), preset)

    assert model.undo() is True
    assert model.is_empty()  # back to the pre-preset (empty) state


# --- Slugify -------------------------------------------------------------


def test_slugify():
    assert preset_manager._slugify("Gemini sparkle") == "gemini-sparkle"
    assert preset_manager._slugify("1080×1920 preset!!") == "10801920-preset"
    assert preset_manager._slugify("  Trim   spaces  ") == "trim-spaces"
    assert preset_manager._slugify("café") == "cafe"
    # Purely non-transliterable (Cyrillic) falls back to a safe default.
    assert preset_manager._slugify("Водяной знак") == "preset"


def test_slug_collision():
    p1 = preset_manager.save_preset("Same", _mask(40, 30), 30, 40)
    p2 = preset_manager.save_preset("Same", _mask(40, 30), 30, 40)
    assert p1 != p2
    assert p1.stem == "same"
    assert p2.stem == "same_2"


# --- Delete --------------------------------------------------------------


def test_delete_preset():
    json_path = preset_manager.save_preset("Doomed", _mask(), 30, 40)
    png_path = json_path.with_suffix(".png")
    assert json_path.exists() and png_path.exists()

    preset_manager.delete_preset(json_path)
    assert not json_path.exists()
    assert not png_path.exists()
    assert preset_manager.list_presets() == []


# --- Validation / errors -------------------------------------------------


def test_save_empty_mask_raises():
    empty = np.zeros((40, 30), dtype=np.uint8)
    with pytest.raises(ValueError):
        preset_manager.save_preset("Nothing", empty, 30, 40)


def test_save_empty_name_raises():
    with pytest.raises(ValueError):
        preset_manager.save_preset("   ", _mask(), 30, 40)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        preset_manager.load_preset(tmp_path / "nope.json")
