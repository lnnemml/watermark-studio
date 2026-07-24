"""Unit tests for the photo pipeline in core.job_runner (no Qt, no GPU)."""

from __future__ import annotations

import os
import threading
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from core.engines.base import BaseEngine, CancelledError
from core.engines.opencv_inpaint import OpenCVInpaintEngine
from core.job_runner import run_photo_pipeline, select_photo_engine


def _make_image(tmp_path, size=64, color=(120, 60, 200)):
    img = np.full((size, size, 3), color, dtype=np.uint8)
    img[24:40, 24:40] = (0, 255, 0)  # block under the mask
    path = str(tmp_path / "input.png")
    cv2.imwrite(path, img)
    return path, img


def _center_mask(size=64, box=16):
    mask = np.zeros((size, size), dtype=np.uint8)
    lo = (size - box) // 2
    mask[lo : lo + box, lo : lo + box] = 255
    return mask


def test_photo_pipeline_with_opencv(tmp_path):
    path, img = _make_image(tmp_path)
    mask = _center_mask()
    out_path = str(tmp_path / "out.png")

    result = run_photo_pipeline(path, mask, out_path, OpenCVInpaintEngine())

    assert result == out_path
    written = cv2.imread(out_path)
    assert written is not None
    assert written.shape == img.shape


def test_photo_pipeline_cancel(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    out_path = str(tmp_path / "out.png")
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(CancelledError):
        run_photo_pipeline(
            path, mask, out_path, OpenCVInpaintEngine(), cancel_event=cancel
        )


def test_photo_pipeline_bad_input(tmp_path):
    mask = _center_mask()
    out_path = str(tmp_path / "out.png")
    with pytest.raises(RuntimeError, match="Cannot read image"):
        run_photo_pipeline(
            str(tmp_path / "nope.png"), mask, out_path, OpenCVInpaintEngine()
        )


def test_photo_pipeline_empty_mask(tmp_path):
    path, _ = _make_image(tmp_path)
    empty = np.zeros((64, 64), dtype=np.uint8)
    out_path = str(tmp_path / "out.png")
    with pytest.raises(ValueError, match="mask is empty"):
        run_photo_pipeline(path, empty, out_path, OpenCVInpaintEngine())


def test_photo_pipeline_cleanup(tmp_path):
    """The managed temp work_dir is removed on both success and error."""
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    out_path = str(tmp_path / "out.png")

    real_mkdtemp = __import__("tempfile").mkdtemp
    created: list[str] = []

    def spy_mkdtemp(*args, **kwargs):
        d = real_mkdtemp(*args, **kwargs)
        created.append(d)
        return d

    # Success path.
    with patch("core.job_runner.tempfile.mkdtemp", side_effect=spy_mkdtemp):
        run_photo_pipeline(path, mask, out_path, OpenCVInpaintEngine())
    assert created and not os.path.exists(created[-1])

    # Error path (bad input) still cleans up.
    with patch("core.job_runner.tempfile.mkdtemp", side_effect=spy_mkdtemp):
        with pytest.raises(RuntimeError):
            run_photo_pipeline(
                str(tmp_path / "nope.png"), mask, out_path, OpenCVInpaintEngine()
            )
    assert not os.path.exists(created[-1])


def test_select_photo_engine():
    engine = select_photo_engine()
    assert isinstance(engine, BaseEngine)
