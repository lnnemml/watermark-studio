"""Mean-frame computation for video preview.

Averaging evenly-spaced frames blurs moving content and leaves a static
watermark crisp, which makes the mean frame the best canvas for painting a mask
(see docs/wiki/learnings.md L3). Pure OpenCV + numpy — no Qt, tested standalone.

Ported from ``raw/prototypes/propainter_clean.py`` (``compute_mean_frame``),
with CLI ``sys.exit`` replaced by a raised :class:`ValueError` and a guaranteed
``cap.release()``.
"""

from __future__ import annotations

import os

import cv2
import numpy as np


def compute_mean_frame(video_path: str, max_samples: int = 120) -> np.ndarray:
    """Return the average of up to ``max_samples`` evenly-spaced frames.

    :param video_path: path to the video file.
    :param max_samples: maximum number of frames to sample and average.
    :returns: a BGR ``uint8`` image (the per-pixel mean of the sampled frames).
    :raises ValueError: if no frames could be read from the video.
    """
    cap = cv2.VideoCapture(video_path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // max_samples) if total > 0 else 1

        acc: np.ndarray | None = None
        count = 0
        for i in range(0, max(total, 1), step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                continue
            f = frame.astype(np.float64)
            acc = f if acc is None else acc + f
            count += 1
    finally:
        cap.release()

    if acc is None or count == 0:
        name = os.path.basename(video_path)
        raise ValueError(
            f"Cannot read frames from '{name}' — the video may be corrupt "
            "or use an unsupported codec."
        )

    return (acc / count).astype(np.uint8)
