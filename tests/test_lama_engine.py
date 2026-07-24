"""Unit tests for core.engines.lama (no Qt; iopaint-optional).

iopaint is an optional dependency and is not expected in the test environment.
Tests that require it are skipped when it is absent; the always-run tests cover
the graceful-degradation path that ships by default.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from core.engines.lama import LamaEngine
from core.engines.opencv_inpaint import OpenCVInpaintEngine
from core.job_runner import select_photo_engine

_iopaint_available = LamaEngine.check_available()


def _make_image(tmp_path, size=64, color=(120, 60, 200)):
    img = np.full((size, size, 3), color, dtype=np.uint8)
    path = str(tmp_path / "input.png")
    cv2.imwrite(path, img)
    return path, img


def _center_mask(size=64, box=16):
    mask = np.zeros((size, size), dtype=np.uint8)
    lo = (size - box) // 2
    mask[lo : lo + box, lo : lo + box] = 255
    return mask


def test_name():
    assert LamaEngine().name == "LaMa"


def test_check_available_returns_bool():
    result = LamaEngine.check_available()
    assert isinstance(result, bool)


@pytest.mark.skipif(_iopaint_available, reason="iopaint is installed")
def test_process_without_iopaint(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    with pytest.raises(RuntimeError, match="iopaint is not installed"):
        LamaEngine().process(path, mask, {"work_dir": str(tmp_path)})


@pytest.mark.skipif(_iopaint_available, reason="iopaint is installed")
def test_select_photo_engine_fallback():
    # With iopaint unavailable, auto-selection must yield the OpenCV fallback.
    assert isinstance(select_photo_engine(), OpenCVInpaintEngine)


@pytest.mark.skipif(not _iopaint_available, reason="iopaint not installed")
def test_process_returns_file(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    out = LamaEngine().process(path, mask, {"work_dir": str(tmp_path)})
    assert cv2.imread(out) is not None


@pytest.mark.skipif(not _iopaint_available, reason="iopaint not installed")
def test_process_output_shape(tmp_path):
    path, img = _make_image(tmp_path)
    mask = _center_mask()
    out = LamaEngine().process(path, mask, {"work_dir": str(tmp_path)})
    assert cv2.imread(out).shape == img.shape


@pytest.mark.skipif(not _iopaint_available, reason="iopaint not installed")
def test_cancel_before_start(tmp_path):
    from core.engines.base import CancelledError

    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        LamaEngine().process(
            path, mask, {"work_dir": str(tmp_path)}, cancel_event=cancel
        )
