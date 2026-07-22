"""Media inspection: determine type and metadata for a video or photo file.

Pure Python (OpenCV + stdlib), no Qt — this is a core module and is tested
standalone. The UI calls :func:`probe` and renders the returned
:class:`MediaInfo`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".webm"})
PHOTO_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# Human-readable list for error messages, in the order the spec presents them.
_SUPPORTED_LABEL = "mp4, mov, webm, png, jpg, webp"


@dataclass
class MediaInfo:
    """Metadata for a probed media file.

    Video-only fields (``fps``, ``frame_count``, ``duration_sec``, ``codec``)
    are ``None`` for photos.
    """

    path: str
    media_type: str  # "video" | "photo"
    width: int
    height: int
    fps: float | None = None
    frame_count: int | None = None
    duration_sec: float | None = None
    codec: str | None = None


def _decode_fourcc(fourcc: float) -> str | None:
    """Decode a ``CAP_PROP_FOURCC`` value into a 4-char codec string."""
    value = int(fourcc)
    if value == 0:
        return None
    chars = bytes((value >> (8 * i)) & 0xFF for i in range(4))
    codec = chars.decode("ascii", errors="ignore").strip("\x00 ").strip()
    return codec or None


def probe(path: str) -> MediaInfo:
    """Inspect ``path`` and return its :class:`MediaInfo`.

    :raises ValueError: if the extension is unsupported or the file cannot be
        read, with a human-readable message suitable for showing to the user.
    """
    abs_path = os.path.abspath(os.path.expanduser(path))
    name = os.path.basename(abs_path)
    ext = os.path.splitext(abs_path)[1].lower()

    if ext in PHOTO_EXTENSIONS:
        return _probe_photo(abs_path, name)
    if ext in VIDEO_EXTENSIONS:
        return _probe_video(abs_path, name)

    raise ValueError(
        f"Cannot read '{name}' — unsupported format. "
        f"Supported: {_SUPPORTED_LABEL}."
    )


def _probe_photo(abs_path: str, name: str) -> MediaInfo:
    image = cv2.imread(abs_path)
    if image is None:
        raise ValueError(
            f"Cannot read '{name}' — the file is missing or corrupt."
        )
    height, width = image.shape[:2]
    return MediaInfo(
        path=abs_path,
        media_type="photo",
        width=int(width),
        height=int(height),
    )


def _probe_video(abs_path: str, name: str) -> MediaInfo:
    cap = cv2.VideoCapture(abs_path)
    try:
        if not cap.isOpened():
            raise ValueError(
                f"Cannot read '{name}' — the file is missing or corrupt."
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Cannot read '{name}' — no video stream found."
        )

    fps_value = fps if fps > 0 else None
    frame_value = frame_count if frame_count > 0 else None
    duration = (
        frame_value / fps_value
        if fps_value is not None and frame_value is not None
        else None
    )

    return MediaInfo(
        path=abs_path,
        media_type="video",
        width=width,
        height=height,
        fps=fps_value,
        frame_count=frame_value,
        duration_sec=duration,
        codec=codec,
    )
