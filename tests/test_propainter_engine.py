"""Unit tests for core.engines.propainter (mocked subprocess, no Qt, no GPU)."""

from __future__ import annotations

import os
import sys
import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.engines.base import CancelledError
from core.engines.propainter import (
    ProPainterEngine,
    check_installation,
    check_vram,
)


def _make_install(tmp_path):
    """Create a fake ProPainter repo dir with the inference script."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "inference_propainter.py").write_text("# fake\n")
    return str(tmp_path)


def _make_options(propainter_path, work_dir, *, fp16=True):
    return {
        "propainter_path": propainter_path,
        "work_dir": str(work_dir),
        "subvideo_length": 30,
        "fp16": fp16,
        "neighbor_length": 8,
        "ref_stride": 15,
    }


def _mock_proc(stdout_lines, stderr="", returncode=0):
    proc = MagicMock()
    proc.stdout = iter(stdout_lines)
    proc.stderr.read.return_value = stderr
    proc.wait.return_value = returncode
    proc.returncode = returncode
    return proc


def _mask():
    return np.zeros((16, 16), dtype=np.uint8)


def test_name():
    assert ProPainterEngine().name == "ProPainter"


def test_missing_propainter_raises(tmp_path):
    options = _make_options(str(tmp_path / "nope"), tmp_path)
    with patch("subprocess.Popen") as popen:
        with pytest.raises(FileNotFoundError, match="not found"):
            ProPainterEngine().process("video.mp4", _mask(), options)
        popen.assert_not_called()


def test_process_builds_correct_command(tmp_path):
    install = _make_install(tmp_path / "propainter")
    work_dir = tmp_path / "work"
    results = work_dir / "propainter_results"
    results.mkdir(parents=True)
    (results / "inpainted_video.mp4").write_bytes(b"")

    proc = _mock_proc(["Processing 3/3\n"], returncode=0)

    # fp16=True
    with patch("subprocess.Popen", return_value=proc) as popen:
        options = _make_options(install, work_dir, fp16=True)
        result = ProPainterEngine().process("video.mp4", _mask(), options)

    assert result == str(results / "inpainted_video.mp4")
    cmd = popen.call_args.args[0]
    kwargs = popen.call_args.kwargs
    assert cmd[0] == sys.executable
    for flag in ("--video", "--mask", "--output", "--subvideo_length",
                 "--neighbor_length", "--ref_stride", "--mask_dilation"):
        assert flag in cmd
    assert "--fp16" in cmd
    assert kwargs["cwd"] == install
    assert kwargs["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    # fp16=False → no flag
    proc2 = _mock_proc(["Processing 3/3\n"], returncode=0)
    with patch("subprocess.Popen", return_value=proc2) as popen2:
        options = _make_options(install, work_dir, fp16=False)
        ProPainterEngine().process("video.mp4", _mask(), options)
    assert "--fp16" not in popen2.call_args.args[0]


def test_cancel_terminates_process(tmp_path):
    install = _make_install(tmp_path / "propainter")
    work_dir = tmp_path / "work"

    cancel = threading.Event()
    cancel.set()  # already cancelled before the first line is read

    proc = _mock_proc(["line 1\n", "line 2\n"], returncode=0)

    with patch("subprocess.Popen", return_value=proc):
        options = _make_options(install, work_dir)
        with pytest.raises(CancelledError):
            ProPainterEngine().process(
                "video.mp4", _mask(), options, cancel_event=cancel
            )
    proc.terminate.assert_called_once()


def test_nonzero_exit_raises_runtime_error(tmp_path):
    install = _make_install(tmp_path / "propainter")
    work_dir = tmp_path / "work"
    proc = _mock_proc(["output\n"], stderr="some error\n", returncode=1)

    with patch("subprocess.Popen", return_value=proc):
        options = _make_options(install, work_dir)
        with pytest.raises(RuntimeError, match="some error") as exc:
            ProPainterEngine().process("video.mp4", _mask(), options)
    assert "exit code 1" in str(exc.value)


def test_oom_error_message(tmp_path):
    install = _make_install(tmp_path / "propainter")
    work_dir = tmp_path / "work"
    proc = _mock_proc(
        ["output\n"], stderr="RuntimeError: CUDA out of memory\n", returncode=1
    )

    with patch("subprocess.Popen", return_value=proc):
        options = _make_options(install, work_dir)
        with pytest.raises(RuntimeError) as exc:
            ProPainterEngine().process("video.mp4", _mask(), options)
    msg = str(exc.value)
    assert "GPU ran out of memory" in msg
    assert "browser" in msg
    assert "4GB safe" in msg


def test_module_not_found_error_message(tmp_path):
    install = _make_install(tmp_path / "propainter")
    work_dir = tmp_path / "work"
    proc = _mock_proc(
        ["output\n"],
        stderr="ModuleNotFoundError: No module named 'torch'\n",
        returncode=1,
    )

    with patch("subprocess.Popen", return_value=proc):
        options = _make_options(install, work_dir)
        with pytest.raises(RuntimeError) as exc:
            ProPainterEngine().process("video.mp4", _mask(), options)
    msg = str(exc.value)
    assert "dependency" in msg
    assert sys.executable in msg


def test_check_vram_returns_int():
    result = MagicMock()
    result.returncode = 0
    result.stdout = "4096\n"
    with patch("subprocess.run", return_value=result):
        assert check_vram() == 4096


def test_check_vram_returns_none_on_error():
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert check_vram() is None


def test_check_installation(tmp_path):
    install = _make_install(tmp_path)
    assert check_installation(install) is True
    assert check_installation("/nonexistent") is False
