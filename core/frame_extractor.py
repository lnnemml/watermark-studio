"""Random-access frame reading for video scrubbing (D13).

Pure OpenCV + numpy — no Qt, tested standalone. Keeps a single
:class:`cv2.VideoCapture` open for the object's lifetime so seeking to arbitrary
frames stays cheap during interactive scrubbing. No caching: cv2 seek is fast
enough at an 80ms debounce, and caching decoded frames would blow up memory on
long videos (a single 1080×1920 frame is ~6MB).
"""

from __future__ import annotations

import os

import cv2
import numpy as np


class FrameExtractor:
    """Random-access frame reader for a video file.

    Keeps the :class:`cv2.VideoCapture` open for the lifecycle of the object.
    All frames are returned as BGR ``uint8`` numpy arrays.
    """

    def __init__(self, video_path: str) -> None:
        """Open the video. Raises :class:`ValueError` if it cannot be opened."""
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            self._cap.release()
            name = os.path.basename(video_path)
            raise ValueError(
                f"Cannot open '{name}' — the file is missing or corrupt."
            )
        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS))

    @property
    def frame_count(self) -> int:
        """Total number of frames."""
        return self._frame_count

    @property
    def fps(self) -> float:
        """Frames per second."""
        return self._fps

    def get_frame(self, index: int) -> np.ndarray:
        """Extract frame at ``index`` (0-based) as a BGR ``uint8`` array.

        Clamps ``index`` to ``[0, frame_count - 1]``.

        :raises ValueError: if the capture is closed or the frame cannot be read.
        """
        if self._cap is None:
            raise ValueError("FrameExtractor is closed.")
        upper = max(0, self._frame_count - 1)
        index = max(0, min(index, upper))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self._cap.read()
        if not ret or frame is None:
            raise ValueError(f"Cannot read frame {index}.")
        return frame

    def close(self) -> None:
        """Release the VideoCapture. Safe to call multiple times."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __del__(self) -> None:
        self.close()
