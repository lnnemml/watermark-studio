"""Unit tests for core.engines.lama (no Qt; torch-optional).

torch is an optional dependency; the LaMa engine falls back to OpenCV when it is
absent. Tests that need torch (or the ~300 MB weights) are skipped when torch is
unavailable; the always-run tests cover the pure helpers and the auto-selection
fallback that ships by default.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.engines.lama import LamaEngine, _MODEL_PATH, _norm_img
from core.engines.opencv_inpaint import OpenCVInpaintEngine
from core.job_runner import select_photo_engine

_torch_available = LamaEngine.check_available()
# Inference tests need the weights already cached — we never trigger the ~300 MB
# download from the test suite (it would be slow and network-dependent).
_model_ready = _torch_available and _MODEL_PATH.exists()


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
    # Availability is gated on torch, not iopaint.
    assert isinstance(LamaEngine.check_available(), bool)


def test_norm_img_2d():
    # A 2D (H, W) mask gains a channel axis → (1, H, W), float32 in [0, 1].
    mask = np.full((8, 6), 255, dtype=np.uint8)
    out = _norm_img(mask)
    assert out.shape == (1, 8, 6)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.allclose(out, 1.0)


def test_norm_img_3d():
    # A 3D (H, W, C) image → (C, H, W), float32 in [0, 1].
    img = np.zeros((4, 5, 3), dtype=np.uint8)
    img[..., 0] = 255  # full red channel
    out = _norm_img(img)
    assert out.shape == (3, 4, 5)
    assert out.dtype == np.float32
    assert np.allclose(out[0], 1.0)  # channel 0 -> 1.0
    assert np.allclose(out[1], 0.0)


def test_download_model_path():
    # The cache path is our own dir, not iopaint's, and names the JIT weights.
    assert _MODEL_PATH.name == "big-lama.pt"
    expected = Path.home() / ".cache" / "watermark-studio" / "big-lama.pt"
    assert _MODEL_PATH == expected


def test_select_photo_engine_returns_base():
    # With or without torch, auto-selection yields a usable engine.
    engine = select_photo_engine()
    if _torch_available:
        assert isinstance(engine, LamaEngine)
    else:
        assert isinstance(engine, OpenCVInpaintEngine)


@pytest.mark.skipif(not _model_ready, reason="LaMa weights not cached")
def test_process_returns_file(tmp_path):
    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    out = LamaEngine().process(path, mask, {"work_dir": str(tmp_path)})
    assert cv2.imread(out) is not None


@pytest.mark.skipif(not _model_ready, reason="LaMa weights not cached")
def test_process_output_shape(tmp_path):
    path, img = _make_image(tmp_path)
    mask = _center_mask()
    out = LamaEngine().process(path, mask, {"work_dir": str(tmp_path)})
    assert cv2.imread(out).shape == img.shape


@pytest.mark.skipif(not _torch_available, reason="torch not installed")
def test_cancel_before_start(tmp_path):
    import threading

    from core.engines.base import CancelledError

    path, _ = _make_image(tmp_path)
    mask = _center_mask()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        LamaEngine().process(
            path, mask, {"work_dir": str(tmp_path)}, cancel_event=cancel
        )
