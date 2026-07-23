"""ProPainterEngine — subprocess wrapper around ProPainter's inference script.

This is step 6 of the video pipeline (docs/wiki/architecture.md): it receives an
already-cropped video plus a cropped mask, runs ProPainter's
``inference_propainter.py`` as a child process, and returns the path to the
inpainted output video. It does not crop, composite, or mux audio — those are
the JobRunner's job (B7).

ProPainter is invoked as a subprocess against a separately-cloned repo (never
vendored, per the hard constraints). Launched with ``sys.executable`` so the
child uses the same interpreter/environment as the app (learnings.md L7), with
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` for 4GB-VRAM discipline
(learnings.md L6).

Qt-free: depends only on stdlib, numpy, and cv2.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import threading
from typing import Any, Callable

import cv2
import numpy as np

from core.engines.base import BaseEngine, CancelledError

# Matches a progress fraction like "12 / 30" or "12/30" anywhere in a log line.
_FRACTION_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

_DEFAULT_MASK_DILATION = 4


class ProPainterEngine(BaseEngine):
    """Runs ProPainter's ``inference_propainter.py`` on a cropped clip."""

    @property
    def name(self) -> str:
        return "ProPainter"

    def process(
        self,
        media_path: str,
        mask: np.ndarray,
        options: dict[str, Any],
        progress_cb: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        propainter_path = options["propainter_path"]
        work_dir = options["work_dir"]

        # 1. Validate installation.
        script_path = os.path.join(propainter_path, "inference_propainter.py")
        if not os.path.isfile(script_path):
            raise FileNotFoundError(
                f"ProPainter not found at '{propainter_path}'. Check the path in "
                "Settings or clone it: "
                "git clone https://github.com/sczhou/ProPainter.git"
            )

        # 2. Prepare workspace inside the caller-managed work_dir.
        mask_path = os.path.join(work_dir, "mask.png")
        results_dir = os.path.join(work_dir, "propainter_results")
        os.makedirs(results_dir, exist_ok=True)
        # Write the mask as a single file — ProPainter applies it to every
        # frame. A directory expects one mask per frame; with a single file in
        # it, most frames get no mask → black fill instead of inpainting (L14).
        cv2.imwrite(mask_path, mask)

        # 3. Build the command (ported from prototype run_propainter).
        # L13: ProPainter has its own venv (torch); resolve its interpreter
        # rather than reusing the app's (L7's single-env assumption no longer
        # holds — see learnings.md).
        python = resolve_python(
            propainter_path, options.get("propainter_python", "")
        )
        mask_dilation = options.get("mask_dilation", _DEFAULT_MASK_DILATION)
        cmd = [
            python,  # L13: ProPainter's own interpreter
            script_path,
            "--video", media_path,
            "--mask", mask_path,
            "--output", results_dir,
            "--mask_dilation", str(mask_dilation),
            "--neighbor_length", str(options["neighbor_length"]),
            "--ref_stride", str(options["ref_stride"]),
            "--subvideo_length", str(options["subvideo_length"]),
        ]
        if options["fp16"]:
            cmd.append("--fp16")

        # 4. Environment: keep VRAM fragmentation in check (L6).
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        # 5. Launch. Popen (not run) so we can stream stdout, poll cancel_event,
        # and capture stderr for error reporting.
        proc = subprocess.Popen(
            cmd,
            cwd=propainter_path,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # 6. Stream stdout line by line, parsing progress and honoring cancel.
        stdout_lines: list[str] = []
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                _terminate(proc)
                raise CancelledError("Processing cancelled by user.")

            stdout_lines.append(line)

            if progress_cb is not None:
                match = _FRACTION_RE.search(line)
                if match:
                    current, total = int(match.group(1)), int(match.group(2))
                    if total > 0:
                        progress_cb(current / total)

        # 7. Drain stderr and wait for the return code.
        stderr_text = proc.stderr.read()
        returncode = proc.wait()

        # 8. Diagnose failures with human-readable, actionable messages.
        if returncode != 0:
            if "CUDA out of memory" in stderr_text or "OutOfMemoryError" in stderr_text:
                raise RuntimeError(
                    "GPU ran out of memory. Close your browser to free ~400MB of "
                    "VRAM, or switch to the '4GB safe' VRAM preset in Settings."
                )
            if "ModuleNotFoundError" in stderr_text:
                raise RuntimeError(
                    "ProPainter is missing a dependency — check that its "
                    "requirements are installed in the ProPainter Python "
                    f"environment. Interpreter used: {python}"
                )
            source = stderr_text if stderr_text.strip() else "".join(stdout_lines)
            last_lines = "".join(source.splitlines(keepends=True)[-15:])
            raise RuntimeError(
                f"ProPainter failed (exit code {returncode}). Last output:\n"
                f"{last_lines}"
            )

        # 9. Locate the output video.
        candidates = glob.glob(
            os.path.join(results_dir, "**", "*inpaint*.mp4"), recursive=True
        )
        if not candidates:
            candidates = [
                c
                for c in glob.glob(
                    os.path.join(results_dir, "**", "*.mp4"), recursive=True
                )
                if "mask" not in os.path.basename(c).lower()
            ]
        if not candidates:
            raise RuntimeError(
                "Cannot find ProPainter output. Check the ProPainter logs above."
            )

        # 10. Newest file wins.
        return max(candidates, key=os.path.getmtime)


def _terminate(proc: subprocess.Popen) -> None:
    """Terminate a subprocess gracefully, escalating to kill after 5s."""
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def check_vram() -> int | None:
    """Return free VRAM in MiB for the first GPU, or ``None`` if unavailable.

    Best-effort preflight via ``nvidia-smi``. Never raises: any failure (missing
    binary, non-zero exit, unparseable output, timeout) yields ``None`` so the
    caller can decide how to proceed.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None
        first_line = result.stdout.strip().splitlines()[0]
        return int(first_line.strip())
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def resolve_python(propainter_path: str, configured_python: str = "") -> str:
    """Resolve the Python interpreter to run ProPainter with.

    The desktop app and ProPainter live in separate virtualenvs (the app needs
    PySide6/opencv, ProPainter needs torch/torchvision — see learnings.md L13),
    so we cannot assume ``sys.executable`` has ProPainter's dependencies.

    Resolution order:

    1. An explicit ``configured_python`` (from settings), if it exists on disk.
       A stale/missing configured path is ignored rather than fatal — we fall
       through to auto-detection.
    2. Auto-detect a venv inside the ProPainter repo:
       ``venv/bin/python``, ``.venv/bin/python``, then the ``python3`` variants.
    3. Fall back to ``sys.executable`` (works if the user installed torch into
       the app's own venv).

    Never raises: returns a best-effort path. If the returned interpreter does
    not actually exist, the failure surfaces clearly when Popen runs.
    """
    if configured_python:
        expanded = os.path.expanduser(configured_python)
        if os.path.isfile(expanded):
            return expanded

    base = os.path.expanduser(propainter_path)
    for rel in (
        "venv/bin/python",
        ".venv/bin/python",
        "venv/bin/python3",
        ".venv/bin/python3",
    ):
        candidate = os.path.join(base, rel)
        if os.path.isfile(candidate):
            return candidate

    return sys.executable


def check_installation(propainter_path: str) -> bool:
    """Return True if ``inference_propainter.py`` exists at ``propainter_path``.

    Expands ``~``. Used by the Settings dialog to validate the configured path.
    """
    expanded = os.path.expanduser(propainter_path)
    return os.path.isfile(os.path.join(expanded, "inference_propainter.py"))


def _main() -> None:
    """CLI smoke test: run the engine on one clip without the UI."""
    import argparse
    import shutil
    import tempfile

    import config

    parser = argparse.ArgumentParser(
        description="Run ProPainter on a cropped clip (smoke test)."
    )
    parser.add_argument("video", help="Path to the (cropped) input video.")
    parser.add_argument("mask_png", help="Path to a grayscale mask PNG.")
    parser.add_argument(
        "--propainter", required=True, help="Path to the ProPainter repo."
    )
    parser.add_argument(
        "--python",
        default="",
        help="Explicit ProPainter interpreter (default: auto-detect its venv).",
    )
    parser.add_argument(
        "--preset",
        default="4gb_safe",
        choices=list(config.VRAM_PRESETS),
        help="VRAM preset to source engine options from.",
    )
    args = parser.parse_args()

    free = check_vram()
    print(f"Free VRAM: {free} MiB" if free is not None else "nvidia-smi not available")

    propainter_path = os.path.expanduser(args.propainter)
    print(f"Interpreter: {resolve_python(propainter_path, args.python or '')}")

    mask = cv2.imread(args.mask_png, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        parser.error(f"Cannot read mask image: {args.mask_png}")

    preset = config.VRAM_PRESETS[args.preset]
    work_dir = tempfile.mkdtemp(prefix="propainter_smoke_")
    options = {
        "propainter_path": propainter_path,
        "propainter_python": args.python or "",
        "work_dir": work_dir,
        "subvideo_length": preset["subvideo_length"],
        "fp16": preset["fp16"],
        "neighbor_length": preset["neighbor_length"],
        "ref_stride": preset["ref_stride"],
    }

    def print_progress(p: float) -> None:
        print(f"\rProgress: {p:.0%}", end="", flush=True)

    try:
        result = ProPainterEngine().process(
            args.video, mask, options, progress_cb=print_progress, cancel_event=None
        )
        print(f"\nResult: {result}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    _main()
