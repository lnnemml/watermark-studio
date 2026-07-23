"""Standalone tests for core.job_runner (no Qt, no real ffmpeg/ProPainter)."""

from __future__ import annotations

import os
import shutil
import threading
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from core.engines.base import BaseEngine, CancelledError
from core.job_runner import (
    _composite_video,
    _ffmpeg_crop,
    _ffmpeg_mux_audio,
    check_ffmpeg,
    run_video_pipeline,
)
from core.media_probe import MediaInfo


# --- helpers -----------------------------------------------------------------


def _write_video(path, frames, fps=10.0):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def _read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def _solid(h, w, bgr):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = bgr
    return frame


def _fake_ffmpeg_crop(input_path, output_path, cx, cy, cw, ch):
    """cv2-based stand-in for the ffmpeg crop (no ffmpeg needed in tests)."""
    frames = _read_frames(input_path)
    cropped = [f[cy : cy + ch, cx : cx + cw].copy() for f in frames]
    _write_video(output_path, cropped)


class _IdentityEngine(BaseEngine):
    """Engine that returns its input crop unchanged (copies it as the result)."""

    @property
    def name(self) -> str:
        return "Fake"

    def process(self, media_path, mask, options, progress_cb=None, cancel_event=None):
        result = os.path.join(options["work_dir"], "result.mp4")
        shutil.copy(media_path, result)
        if progress_cb is not None:
            progress_cb(1.0)
        return result


# --- check_ffmpeg ------------------------------------------------------------


def test_check_ffmpeg_true():
    with patch("core.job_runner.shutil.which", return_value="/usr/bin/ffmpeg"):
        assert check_ffmpeg() is True


def test_check_ffmpeg_false():
    with patch("core.job_runner.shutil.which", return_value=None):
        assert check_ffmpeg() is False


# --- ffmpeg command construction ---------------------------------------------


def test_ffmpeg_crop_command():
    result = MagicMock()
    result.returncode = 0
    with patch("core.job_runner.subprocess.run", return_value=result) as run:
        _ffmpeg_crop("in.mp4", "out.mp4", 8, 12, 64, 48)
    cmd = run.call_args.args[0]
    assert "ffmpeg" in cmd
    assert "-vf" in cmd
    assert "crop=64:48:8:12" in cmd
    assert "-crf" in cmd and "10" in cmd
    assert "-an" in cmd


def test_ffmpeg_crop_failure():
    result = MagicMock()
    result.returncode = 1
    result.stderr = "error msg"
    with patch("core.job_runner.subprocess.run", return_value=result):
        with pytest.raises(RuntimeError, match="ffmpeg crop failed"):
            _ffmpeg_crop("in.mp4", "out.mp4", 0, 0, 16, 16)


def test_ffmpeg_mux_audio_command(tmp_path):
    out = str(tmp_path / "out.mp4")
    result = MagicMock()
    result.returncode = 0
    # Make the output "exist" so the fallback copy is not triggered.
    with patch("core.job_runner.subprocess.run", return_value=result) as run, patch(
        "core.job_runner.os.path.exists", return_value=True
    ):
        _ffmpeg_mux_audio("video.mp4", "audio_src.mp4", out)
    cmd = run.call_args.args[0]
    assert "-c:v" in cmd and "copy" in cmd
    assert "-c:a" in cmd and "aac" in cmd
    assert "0:v:0" in cmd
    assert "1:a:0?" in cmd
    assert "-shortest" in cmd


def test_ffmpeg_mux_audio_fallback_copies(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"videodata")
    out = str(tmp_path / "out.mp4")
    result = MagicMock()
    result.returncode = 1  # ffmpeg failed → fall back to copy
    with patch("core.job_runner.subprocess.run", return_value=result):
        _ffmpeg_mux_audio(str(video), "audio_src.mp4", out)
    assert os.path.exists(out)
    assert open(out, "rb").read() == b"videodata"


# --- compositing loop --------------------------------------------------------


def test_composite_video_frame_count(tmp_path):
    orig = str(tmp_path / "orig.mp4")
    inp = str(tmp_path / "inp.mp4")
    out = str(tmp_path / "out.mp4")

    blue = _solid(32, 32, (255, 0, 0))
    green = _solid(16, 16, (0, 255, 0))
    _write_video(orig, [blue.copy() for _ in range(3)])
    _write_video(inp, [green.copy() for _ in range(3)])

    alpha = np.ones((16, 16), dtype=np.float32)
    info = MediaInfo(path=orig, media_type="video", width=32, height=32,
                     fps=10.0, frame_count=3)

    _composite_video(orig, inp, out, 8, 8, alpha, info)

    frames = _read_frames(out)
    assert len(frames) == 3
    for f in frames:
        # Crop center came from the green inpaint; outside stayed blue.
        assert int(np.argmax(f[16, 16])) == 1  # G dominant
        assert int(np.argmax(f[2, 2])) == 0  # B dominant


def test_composite_video_cancel(tmp_path):
    orig = str(tmp_path / "orig.mp4")
    inp = str(tmp_path / "inp.mp4")
    out = str(tmp_path / "out.mp4")
    _write_video(orig, [_solid(32, 32, (255, 0, 0)) for _ in range(3)])
    _write_video(inp, [_solid(16, 16, (0, 255, 0)) for _ in range(3)])

    alpha = np.ones((16, 16), dtype=np.float32)
    info = MediaInfo(path=orig, media_type="video", width=32, height=32,
                     fps=10.0, frame_count=3)

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        _composite_video(orig, inp, out, 8, 8, alpha, info, cancel_event=cancel)


# --- full pipeline -----------------------------------------------------------


def _make_input(tmp_path):
    path = str(tmp_path / "input.mp4")
    _write_video(path, [_solid(32, 32, (255, 0, 0)) for _ in range(3)])
    return path


def _mask_32():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[10:22, 10:22] = 255
    return mask


_PRESET = {
    "max_crop": 320,
    "subvideo_length": 30,
    "fp16": True,
    "neighbor_length": 8,
    "ref_stride": 15,
}


def test_run_video_pipeline_orchestration(tmp_path):
    input_path = _make_input(tmp_path)
    output_path = str(tmp_path / "out.mp4")
    mask = _mask_32()

    progress: list[float] = []
    logs: list[str] = []
    created_dirs: list[str] = []

    real_mkdtemp = __import__("tempfile").mkdtemp

    def spy_mkdtemp(*a, **k):
        d = real_mkdtemp(*a, **k)
        created_dirs.append(d)
        return d

    def fake_mux(video_path, audio_source_path, out, log_cb=None):
        shutil.copy(video_path, out)

    with patch("core.job_runner._ffmpeg_crop", side_effect=_fake_ffmpeg_crop), patch(
        "core.job_runner._ffmpeg_mux_audio", side_effect=fake_mux
    ), patch("core.job_runner.tempfile.mkdtemp", side_effect=spy_mkdtemp):
        result = run_video_pipeline(
            input_path,
            mask,
            output_path,
            _IdentityEngine(),
            propainter_path="/fake/propainter",
            vram_preset=_PRESET,
            feather_px=4,
            progress_cb=progress.append,
            log_cb=logs.append,
        )

    assert result == output_path
    assert os.path.exists(output_path)

    # Progress is non-decreasing (within float epsilon) and reaches completion.
    assert all(b - a >= -1e-9 for a, b in zip(progress, progress[1:]))
    assert progress[-1] == pytest.approx(1.0)
    assert progress[0] == pytest.approx(0.05)

    joined = " ".join(logs)
    for expected in ("Crop box", "Cropping", "Running", "Compositing", "Muxing", "Done"):
        assert expected in joined

    # Temp work dir was cleaned up.
    assert created_dirs
    assert not os.path.exists(created_dirs[0])


def test_run_video_pipeline_cancel_before_engine(tmp_path):
    input_path = _make_input(tmp_path)
    output_path = str(tmp_path / "out.mp4")
    cancel = threading.Event()
    created_dirs: list[str] = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def spy_mkdtemp(*a, **k):
        d = real_mkdtemp(*a, **k)
        created_dirs.append(d)
        return d

    def crop_then_cancel(input_path, output_path, cx, cy, cw, ch):
        _fake_ffmpeg_crop(input_path, output_path, cx, cy, cw, ch)
        cancel.set()  # request cancel right after the crop stage

    engine = MagicMock(spec=BaseEngine)
    engine.name = "Fake"

    with patch("core.job_runner._ffmpeg_crop", side_effect=crop_then_cancel), patch(
        "core.job_runner.tempfile.mkdtemp", side_effect=spy_mkdtemp
    ):
        with pytest.raises(CancelledError):
            run_video_pipeline(
                input_path,
                _mask_32(),
                output_path,
                engine,
                propainter_path="/fake/propainter",
                vram_preset=_PRESET,
                cancel_event=cancel,
            )

    engine.process.assert_not_called()
    assert created_dirs
    assert not os.path.exists(created_dirs[0])


def test_run_video_pipeline_engine_error(tmp_path):
    input_path = _make_input(tmp_path)
    output_path = str(tmp_path / "out.mp4")
    created_dirs: list[str] = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def spy_mkdtemp(*a, **k):
        d = real_mkdtemp(*a, **k)
        created_dirs.append(d)
        return d

    engine = MagicMock(spec=BaseEngine)
    engine.name = "Fake"
    engine.process.side_effect = RuntimeError("GPU blew up")

    with patch("core.job_runner._ffmpeg_crop", side_effect=_fake_ffmpeg_crop), patch(
        "core.job_runner.tempfile.mkdtemp", side_effect=spy_mkdtemp
    ):
        with pytest.raises(RuntimeError, match="GPU blew up"):
            run_video_pipeline(
                input_path,
                _mask_32(),
                output_path,
                engine,
                propainter_path="/fake/propainter",
                vram_preset=_PRESET,
            )

    assert created_dirs
    assert not os.path.exists(created_dirs[0])
