"""Removal pipeline orchestration for both video and photo.

Synchronous and Qt-free so it can be tested standalone; the QThread wrappers that
drive these in the background live in ``ui/job_worker.py``.

**Video** (:func:`run_video_pipeline`, steps 4–8) — given a source video and a
full-frame mask:

    4. computes a square crop box around the mask (crop_planner)
    5. crops the video to that box with ffmpeg
    6. runs the inpainting engine (ProPainter) on the crop
    7. composites the inpainted crop back, masked and feathered (L4)
    8. muxes the original audio onto the result

**Photo** (:func:`run_photo_pipeline`) — the same shape minus ffmpeg, audio, and
the frame loop: read → crop → inpaint → composite → save. The engine is chosen by
:func:`select_photo_engine` (LaMa if torch is available, else the OpenCV
fallback — ADR-0004).

Progress is reported as an overall 0.0–1.0 fraction weighted so the slow inpaint
stage dominates the bar. A managed temp dir holds every intermediate artifact and
is always removed in a ``finally`` block, including on cancel or error.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Callable

import cv2
import numpy as np

from core import compositor, crop_planner, media_probe
from core.engines.base import BaseEngine, CancelledError


def check_ffmpeg() -> bool:
    """Return True if the ``ffmpeg`` binary is available on PATH."""
    return shutil.which("ffmpeg") is not None


def run_video_pipeline(
    input_path: str,
    mask: np.ndarray,
    output_path: str,
    engine: BaseEngine,
    propainter_path: str,
    vram_preset: dict[str, Any],
    feather_px: int = 12,
    propainter_python: str = "",
    progress_cb: Callable[[float], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Run the full video removal pipeline and return ``output_path``.

    Args:
        input_path: Source video file.
        mask: Full-frame uint8 (H, W) mask, 255 = pixels to remove.
        output_path: Destination file (its directory must already exist).
        engine: A :class:`BaseEngine` instance (ProPainterEngine for now).
        propainter_path: Path to the ProPainter repo (passed to the engine).
        vram_preset: One entry from ``config.VRAM_PRESETS`` (max_crop,
            subvideo_length, fp16, neighbor_length, ref_stride).
        feather_px: Feather radius for the masked composite.
        propainter_python: Explicit ProPainter interpreter; empty auto-detects
            its venv (see ProPainterEngine.resolve_python, learnings.md L13).
        progress_cb: Called with overall progress in [0.0, 1.0].
        log_cb: Called with human-readable stage messages.
        cancel_event: When set, the pipeline aborts and raises CancelledError.

    Returns:
        ``output_path`` on success.

    Raises:
        CancelledError: If cancellation was requested.
        RuntimeError: On ffmpeg or engine failure (human-readable message).
    """
    work_dir = tempfile.mkdtemp(prefix="wms_")
    try:
        _check_cancel(cancel_event)

        # Step 4: compute the crop box around the mask.
        info = media_probe.probe(input_path)
        cx, cy, cw, ch = crop_planner.compute_crop_box(
            mask, info.width, info.height, vram_preset["max_crop"]
        )
        cropped_mask = crop_planner.crop_mask(mask, cx, cy, cw, ch)
        _log(log_cb, f"Crop box: ({cx}, {cy}) {cw}×{ch}")

        # Step 5: crop the video with ffmpeg.
        _check_cancel(cancel_event)
        cropped_video = os.path.join(work_dir, "crop.mp4")
        _log(log_cb, "Cropping video...")
        _ffmpeg_crop(input_path, cropped_video, cx, cy, cw, ch)
        _progress(progress_cb, 0.05)

        # Step 6: run the inpainting engine on the crop.
        _check_cancel(cancel_event)
        _log(log_cb, f"Running {engine.name}...")
        engine_options = {
            "propainter_path": propainter_path,
            "propainter_python": propainter_python,
            "work_dir": work_dir,
            "subvideo_length": vram_preset["subvideo_length"],
            "fp16": vram_preset["fp16"],
            "neighbor_length": vram_preset["neighbor_length"],
            "ref_stride": vram_preset["ref_stride"],
        }
        inpainted_path = engine.process(
            cropped_video,
            cropped_mask,
            engine_options,
            progress_cb=lambda p: _progress(progress_cb, 0.05 + p * 0.75),
            cancel_event=cancel_event,
        )
        _progress(progress_cb, 0.80)

        # Step 7: composite the inpainted crop back, masked and feathered.
        _check_cancel(cancel_event)
        _log(log_cb, "Compositing...")
        alpha = compositor.build_feathered_alpha(cropped_mask, feather_px)
        composited_video = os.path.join(work_dir, "composited.mp4")
        _composite_video(
            input_path,
            inpainted_path,
            composited_video,
            cx,
            cy,
            alpha,
            info,
            progress_cb=lambda p: _progress(progress_cb, 0.80 + p * 0.15),
            cancel_event=cancel_event,
        )
        _progress(progress_cb, 0.95)

        # Step 8: mux the original audio onto the composited video.
        _check_cancel(cancel_event)
        _log(log_cb, "Muxing audio...")
        _ffmpeg_mux_audio(composited_video, input_path, output_path, log_cb=log_cb)
        _progress(progress_cb, 1.0)

        _log(log_cb, f"Done — saved to {output_path}")
        return output_path

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_photo_pipeline(
    input_path: str,
    mask: np.ndarray,
    output_path: str,
    engine: BaseEngine,
    feather_px: int = 12,
    max_crop: int = 320,
    progress_cb: Callable[[float], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Run the full photo removal pipeline and return ``output_path``.

    The same shape as :func:`run_video_pipeline` minus ffmpeg, audio, and the
    per-frame loop: read → crop → inpaint → composite → save.

    Args:
        input_path: Source image file.
        mask: Full-image uint8 (H, W) mask, 255 = pixels to remove.
        output_path: Destination file (its directory must already exist).
        engine: A photo :class:`BaseEngine` (LaMa or OpenCV) — see
            :func:`select_photo_engine`.
        feather_px: Feather radius for the masked composite (L4).
        max_crop: Maximum crop side length (photos have no VRAM preset; the
            default matches the ``4gb_safe`` video preset).
        progress_cb: Called with overall progress in [0.0, 1.0].
        log_cb: Called with human-readable stage messages.
        cancel_event: When set, the pipeline aborts and raises CancelledError.

    Returns:
        ``output_path`` on success.

    Raises:
        CancelledError: If cancellation was requested.
        ValueError: If the mask is empty (from crop_planner).
        RuntimeError: If the image cannot be read or the engine fails.
    """
    work_dir = tempfile.mkdtemp(prefix="wms_photo_")
    try:
        _check_cancel(cancel_event)

        # Read the source image.
        original = cv2.imread(input_path)
        if original is None:
            raise RuntimeError(
                f"Cannot read image '{input_path}'. Check that the file exists "
                "and is a supported image format."
            )
        h, w = original.shape[:2]

        # Crop around the mask (same planner as video).
        cx, cy, cw, ch = crop_planner.compute_crop_box(mask, w, h, max_crop)
        cropped_mask = crop_planner.crop_mask(mask, cx, cy, cw, ch)
        cropped_image = original[cy : cy + ch, cx : cx + cw]
        _log(log_cb, f"Crop box: ({cx}, {cy}) {cw}×{ch}")

        crop_path = os.path.join(work_dir, "crop.png")
        cv2.imwrite(crop_path, cropped_image)

        # Run the inpainting engine on the crop.
        _check_cancel(cancel_event)
        _log(log_cb, f"Running {engine.name}...")
        _progress(progress_cb, 0.1)
        inpainted_path = engine.process(
            crop_path,
            cropped_mask,
            {"work_dir": work_dir, "log_cb": log_cb},
            progress_cb=lambda p: _progress(progress_cb, 0.1 + p * 0.7),
            cancel_event=cancel_event,
        )
        _progress(progress_cb, 0.8)

        # Composite the inpainted crop back, masked and feathered (L4).
        _check_cancel(cancel_event)
        _log(log_cb, "Compositing...")
        inpainted_crop = cv2.imread(inpainted_path)
        if inpainted_crop is None:
            raise RuntimeError("Engine produced an unreadable output image.")
        alpha = compositor.build_feathered_alpha(cropped_mask, feather_px)
        result = compositor.composite_photo(original, inpainted_crop, cx, cy, alpha)

        cv2.imwrite(output_path, result)
        _progress(progress_cb, 1.0)

        _log(log_cb, f"Done — saved to {output_path}")
        return output_path

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def select_photo_engine() -> BaseEngine:
    """Choose the best available photo inpainting engine.

    LaMa (direct torch.jit) if torch is available, otherwise the OpenCV fallback
    (ADR-0004). Capability-aware, never hardcoded — the app degrades gracefully
    when torch is absent.
    """
    try:
        from core.engines.lama import LamaEngine

        if LamaEngine.check_available():
            return LamaEngine()
    except ImportError:
        pass

    from core.engines.opencv_inpaint import OpenCVInpaintEngine

    return OpenCVInpaintEngine()


# --- Callback / cancel helpers ------------------------------------------------


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Processing cancelled by user.")


def _progress(progress_cb: Callable[[float], None] | None, value: float) -> None:
    if progress_cb is not None:
        progress_cb(value)


def _log(log_cb: Callable[[str], None] | None, message: str) -> None:
    if log_cb is not None:
        log_cb(message)


# --- ffmpeg helpers -----------------------------------------------------------


def _ffmpeg_crop(
    input_path: str, output_path: str, cx: int, cy: int, cw: int, ch: int
) -> None:
    """Crop ``input_path`` to the given box (high quality, no audio)."""
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vf", f"crop={cw}:{ch}:{cx}:{cy}",
        "-c:v", "libx264", "-crf", "10", "-preset", "fast",
        "-an", output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg crop failed (exit code {result.returncode}). "
            f"Check that ffmpeg is installed.\n{result.stderr[-500:]}"
        )


def _ffmpeg_mux_audio(
    video_path: str,
    audio_source_path: str,
    output_path: str,
    log_cb: Callable[[str], None] | None = None,
) -> None:
    """Copy the video stream and mux audio from ``audio_source_path``.

    The audio stream is optional (``1:a:0?``) so silent sources still succeed.
    If ffmpeg fails outright or produces no output — e.g. a source with no audio
    on an ffmpeg build that chokes on the optional map — fall back to the
    video-only file so the user still gets a result.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path, "-i", audio_source_path,
        "-c:v", "copy", "-c:a", "aac",
        "-map", "0:v:0", "-map", "1:a:0?",
        "-shortest", output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(output_path):
        _log(log_cb, "No audio muxed (source may have no audio); saving video only.")
        shutil.copy2(video_path, output_path)


# --- Compositing loop ---------------------------------------------------------


def _composite_video(
    original_path: str,
    inpainted_path: str,
    output_path: str,
    cx: int,
    cy: int,
    alpha: np.ndarray,
    media_info: media_probe.MediaInfo,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Composite the inpainted crop back onto every frame of the original.

    Reads the source and the inpainted crop frame-by-frame, blends the masked
    region via :func:`compositor.composite_frame`, and writes the result. All
    capture/writer handles are released in ``finally`` blocks.
    """
    cap_orig = cv2.VideoCapture(original_path)
    cap_inp = cv2.VideoCapture(inpainted_path)
    try:
        fps = media_info.fps or cap_orig.get(cv2.CAP_PROP_FPS)
        fw, fh = media_info.width, media_info.height
        total = media_info.frame_count or int(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (fw, fh))
        try:
            n = 0
            while True:
                ret1, orig_frame = cap_orig.read()
                ret2, crop_frame = cap_inp.read()
                if not ret1 or not ret2:
                    break

                result = compositor.composite_frame(
                    orig_frame, crop_frame, cx, cy, alpha
                )
                writer.write(result)
                n += 1

                if progress_cb is not None and total > 0:
                    progress_cb(n / total)
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Processing cancelled by user.")
        finally:
            writer.release()
    finally:
        cap_orig.release()
        cap_inp.release()
