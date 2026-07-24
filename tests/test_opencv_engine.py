"""Unit tests for core.engines.opencv_inpaint (no Qt, no GPU, no subprocess)."""

from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from core.engines.base import CancelledError
from core.engines.opencv_inpaint import OpenCVInpaintEngine


def _make_image(tmp_path, size=64, color=(120, 60, 200)):
    """Write a solid-color image with light noise; return its path."""
    img = np.full((size, size, 3), color, dtype=np.uint8)
    rng = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.randu(rng, 0, 20)
    img = cv2.add(img, rng)
    path = str(tmp_path / "input.png")
    cv2.imwrite(path, img)
    return path, img


def _center_mask(size=64, box=16):
    """A (size, size) mask with a `box`×`box` filled square in the center."""
    mask = np.zeros((size, size), dtype=np.uint8)
    lo = (size - box) // 2
    mask[lo : lo + box, lo : lo + box] = 255
    return mask


def test_name():
    assert OpenCVInpaintEngine().name == "OpenCV Inpaint"


def test_process_returns_file(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    options = {"work_dir": str(tmp_path)}

    out = OpenCVInpaintEngine().process(path, mask, options)

    assert out
    result = cv2.imread(out)
    assert result is not None  # a valid, readable image


def test_process_output_shape(tmp_path):
    path, img = _make_image(tmp_path)
    mask = _center_mask()
    options = {"work_dir": str(tmp_path)}

    out = OpenCVInpaintEngine().process(path, mask, options)
    result = cv2.imread(out)

    assert result.shape == img.shape


def test_process_modifies_masked_region(tmp_path):
    # Paint a distinct block under the mask so we can prove inpainting changed it.
    img = np.full((64, 64, 3), (120, 60, 200), dtype=np.uint8)
    img[24:40, 24:40] = (0, 255, 0)  # bright green block, exactly the mask area
    path = str(tmp_path / "input.png")
    cv2.imwrite(path, img)
    mask = _center_mask()

    out = OpenCVInpaintEngine().process(path, mask, {"work_dir": str(tmp_path)})
    result = cv2.imread(out)

    original_region = img[24:40, 24:40]
    result_region = result[24:40, 24:40]
    assert not np.array_equal(original_region, result_region)


def test_cancel_before_start(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(CancelledError):
        OpenCVInpaintEngine().process(
            path, mask, {"work_dir": str(tmp_path)}, cancel_event=cancel
        )


def test_bad_image_path(tmp_path):
    mask = _center_mask()
    with pytest.raises(RuntimeError, match="Cannot read image"):
        OpenCVInpaintEngine().process(
            str(tmp_path / "nope.png"), mask, {"work_dir": str(tmp_path)}
        )


def test_navier_stokes_method(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    options = {"work_dir": str(tmp_path), "inpaint_method": cv2.INPAINT_NS}

    out = OpenCVInpaintEngine().process(path, mask, options)
    assert cv2.imread(out) is not None


def test_custom_radius(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    options = {"work_dir": str(tmp_path), "inpaint_radius": 5}

    out = OpenCVInpaintEngine().process(path, mask, options)
    assert cv2.imread(out) is not None


def test_progress_callback_called(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    calls: list[float] = []

    OpenCVInpaintEngine().process(
        path, mask, {"work_dir": str(tmp_path)}, progress_cb=calls.append
    )

    assert calls == [1.0]
