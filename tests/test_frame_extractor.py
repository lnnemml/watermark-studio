"""Tests for core.frame_extractor (D13). No Qt — pure cv2 + numpy.

Uses a synthetic 10-frame brightness-ramp video generated in tmp_path so the
suite needs no fixtures on disk.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.frame_extractor import FrameExtractor


@pytest.fixture
def short_video(tmp_path):
    """Create a 10-frame synthetic video for testing."""
    path = str(tmp_path / "test.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 30.0, (64, 64))
    for i in range(10):
        frame = np.full((64, 64, 3), i * 25, dtype=np.uint8)  # brightness ramp
        writer.write(frame)
    writer.release()
    return path


def test_frame_count(short_video):
    ext = FrameExtractor(short_video)
    try:
        assert ext.frame_count == 10
    finally:
        ext.close()


def test_fps(short_video):
    ext = FrameExtractor(short_video)
    try:
        assert ext.fps == pytest.approx(30.0, abs=0.5)
    finally:
        ext.close()


def test_get_frame_shape(short_video):
    ext = FrameExtractor(short_video)
    try:
        frame = ext.get_frame(0)
        assert frame.shape == (64, 64, 3)
        assert frame.dtype == np.uint8
    finally:
        ext.close()


def test_get_frame_clamp(short_video):
    ext = FrameExtractor(short_video)
    try:
        low = ext.get_frame(-1)
        high = ext.get_frame(999)
        # -1 clamps to frame 0, 999 clamps to frame 9 (the last).
        assert np.array_equal(low, ext.get_frame(0))
        assert np.array_equal(high, ext.get_frame(9))
    finally:
        ext.close()


def test_get_frame_content(short_video):
    ext = FrameExtractor(short_video)
    try:
        first = ext.get_frame(0)
        last = ext.get_frame(9)
        assert first.mean() < last.mean()  # brightness ramp
    finally:
        ext.close()


def test_close_idempotent(short_video):
    ext = FrameExtractor(short_video)
    ext.close()
    ext.close()  # no error on a second close


def test_bad_path_raises():
    with pytest.raises(ValueError):
        FrameExtractor("/nonexistent/path/to/video.mp4")
