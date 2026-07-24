"""Mask preset I/O: save, load, list, and delete resolution-keyed masks.

Qt-free by convention (it sits in ``core/``), so it can be imported and tested
standalone. Each preset is two files in the presets directory:

* ``{slug}.json`` — metadata ``{"name", "width", "height", "created"}``
* ``{slug}.png`` — the mask as a grayscale uint8 PNG (255 = masked, 0 = clear)

Presets are keyed to the source resolution: a 1080×1920 mask only aligns to a
1080×1920 frame, so :func:`list_presets` filters by ``(width, height)``. This
powers the one-click repeat workflow for recurring watermark positions (D11).

The slug is an ASCII filename derived from the (possibly Unicode) name; the
name itself is preserved verbatim in the JSON. Slug collisions get a numeric
suffix (``_2``, ``_3``, …).
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import config


def presets_dir() -> Path:
    """Return the presets directory, creating it on first call.

    Reads ``presets_dir`` from config (default
    ``~/.config/watermark-studio/presets``).
    """
    path = Path(config.get("presets_dir")).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slugify(name: str) -> str:
    """Turn a display name into an ASCII slug for filenames.

    Lowercases, transliterates Unicode to ASCII where possible, maps spaces to
    hyphens, and strips anything that is not ``[a-z0-9-]``. Runs of hyphens are
    collapsed and trimmed. Falls back to ``"preset"`` if nothing survives (e.g.
    a purely non-transliterable name like Cyrillic).
    """
    # Decompose accents (é → e) and drop non-ASCII remnants.
    normalized = unicodedata.normalize("NFKD", name)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_only = ascii_only.lower().strip()
    ascii_only = ascii_only.replace(" ", "-")
    ascii_only = re.sub(r"[^a-z0-9-]", "", ascii_only)
    ascii_only = re.sub(r"-+", "-", ascii_only).strip("-")
    return ascii_only or "preset"


def _unique_slug(base: str, directory: Path) -> str:
    """Return ``base`` or ``base_2``/``base_3``/… so ``{slug}.json`` is free."""
    if not (directory / f"{base}.json").exists():
        return base
    n = 2
    while (directory / f"{base}_{n}.json").exists():
        n += 1
    return f"{base}_{n}"


def save_preset(name: str, mask: np.ndarray, width: int, height: int) -> Path:
    """Save a mask as a named preset. Returns the JSON path.

    * ``mask`` is uint8 ``(H, W)``, same as :meth:`MaskModel.get_mask`.
    * ``width`` / ``height`` are the source media resolution (for matching on
      load).
    * Creates ``{slug}.json`` + ``{slug}.png`` in :func:`presets_dir`.

    :raises ValueError: if ``name`` is empty/whitespace or ``mask`` has no
        masked pixels.
    """
    if not name or not name.strip():
        raise ValueError("Preset name must not be empty.")
    if mask is None or not mask.any():
        raise ValueError("Cannot save an empty mask as a preset.")

    name = name.strip()
    directory = presets_dir()
    slug = _unique_slug(_slugify(name), directory)

    png_path = directory / f"{slug}.png"
    json_path = directory / f"{slug}.json"

    # Store the mask as a plain grayscale PNG at full media resolution.
    if not cv2.imwrite(str(png_path), mask):
        raise ValueError(f"Failed to write preset mask to {png_path}.")

    metadata = {
        "name": name,
        "width": int(width),
        "height": int(height),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    return json_path


def load_preset(json_path: Path) -> tuple[np.ndarray, dict]:
    """Load a preset from its JSON file. Returns ``(mask, metadata_dict)``.

    :raises FileNotFoundError: if the JSON or its sibling PNG is missing.
    :raises ValueError: if the JSON is corrupt or the PNG cannot be decoded.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Preset metadata not found: {json_path}")

    try:
        with json_path.open(encoding="utf-8") as fh:
            metadata = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise ValueError(f"Corrupt preset metadata in {json_path}: {err}") from err

    png_path = json_path.with_suffix(".png")
    if not png_path.exists():
        raise FileNotFoundError(f"Preset mask image not found: {png_path}")

    mask = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not decode preset mask image: {png_path}")

    return mask, metadata


def list_presets(resolution: tuple[int, int] | None = None) -> list[dict]:
    """List all presets, optionally filtered by ``(width, height)`` resolution.

    Returns a list of dicts ``{"name", "width", "height", "created", "path"}``
    sorted by name. ``path`` is the :class:`~pathlib.Path` to the JSON file.
    Corrupt or malformed metadata files are skipped rather than raising.
    """
    directory = presets_dir()
    results: list[dict] = []
    for json_path in directory.glob("*.json"):
        try:
            with json_path.open(encoding="utf-8") as fh:
                metadata = json.load(fh)
            width = int(metadata["width"])
            height = int(metadata["height"])
            name = str(metadata["name"])
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError, TypeError):
            continue  # skip unreadable/malformed presets

        if resolution is not None and (width, height) != resolution:
            continue

        results.append(
            {
                "name": name,
                "width": width,
                "height": height,
                "created": metadata.get("created", ""),
                "path": json_path,
            }
        )

    results.sort(key=lambda item: item["name"].lower())
    return results


def delete_preset(json_path: Path) -> None:
    """Delete a preset's JSON + PNG files. Missing files are ignored."""
    json_path = Path(json_path)
    png_path = json_path.with_suffix(".png")
    json_path.unlink(missing_ok=True)
    png_path.unlink(missing_ok=True)
