"""Persisted application settings and VRAM presets for Watermark Studio.

Settings live in ``~/.config/watermark-studio/settings.json`` and are created
with defaults on first run. This module is Qt-free by convention (it sits at the
top level alongside ``core/``) so it can be imported and tested standalone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CONFIG_DIR: Path = Path.home() / ".config" / "watermark-studio"
CONFIG_FILE: Path = CONFIG_DIR / "settings.json"

# User-facing defaults. Paths are stored unexpanded ("~/...") so the settings
# file stays portable; expand with ``Path(...).expanduser()`` at use sites.
DEFAULTS: dict[str, Any] = {
    "propainter_path": "~/Documents/ProPainter",
    "propainter_python": "",  # empty = auto-detect from ProPainter venv
    "output_dir": "~/Videos/watermark-studio",
    "presets_dir": "~/.config/watermark-studio/presets",
    "vram_preset": "4gb_safe",
    "feather_px": 12,
    "output_template": "{stem}_clean",  # supports {stem}, {date}, {time}
}

# VRAM presets are a fixed lookup table (not user-editable). See
# docs/wiki/architecture.md for the rationale behind each value.
VRAM_PRESETS: dict[str, dict[str, Any]] = {
    "4gb_safe": {
        "subvideo_length": 30,
        "fp16": True,
        "neighbor_length": 8,
        "ref_stride": 15,
        "max_crop": 320,
    },
    "8gb_plus": {
        "subvideo_length": 80,
        "fp16": True,
        "neighbor_length": 10,
        "ref_stride": 10,
        "max_crop": 512,
    },
    "cpu_only": {
        "subvideo_length": 30,
        "fp16": False,
        "neighbor_length": 8,
        "ref_stride": 15,
        "max_crop": 320,
    },
}


def load() -> dict[str, Any]:
    """Return the current settings, creating the defaults file on first run.

    Missing keys are backfilled from ``DEFAULTS`` so upgrades that add new
    settings do not break an existing config file.
    """
    if not CONFIG_FILE.exists():
        save(DEFAULTS)
        return dict(DEFAULTS)

    with CONFIG_FILE.open(encoding="utf-8") as fh:
        data = json.load(fh)

    merged = dict(DEFAULTS)
    merged.update(data)
    return merged


def save(settings: dict[str, Any]) -> None:
    """Write ``settings`` to disk, creating the config directory if needed."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG_FILE.open("w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2)
        fh.write("\n")


def get(key: str) -> Any:
    """Return the value for ``key`` from the persisted settings."""
    return load()[key]


def set(key: str, value: Any) -> None:  # noqa: A001 - matches spec'd public API
    """Persist ``value`` under ``key``, leaving other settings untouched."""
    settings = load()
    settings[key] = value
    save(settings)
