"""OpenCVInpaintEngine — instant CPU-only inpainting for stills.

This is the photo pipeline's *fallback* engine (ADR-0004): when the LaMa engine
(which needs torch) is unavailable, we degrade to classical inpainting via a
single ``cv2.inpaint()`` call. No subprocess, no GPU, near-instant.

Quality caveat (learnings.md L5): classical inpainting fills only from same-frame
neighbours, so it has no temporal context to draw on the way ProPainter does and
is sensitive to mask generosity — an undersized mask leaves ghost halos, an
oversized one smears. This is an accepted limitation of the fallback role
(ADR-0004); we implement it cleanly rather than trying to compensate for it here.

Like every engine module in ``core/``, this is Qt-free: it depends only on
stdlib, numpy, and cv2. It receives an already-cropped image and returns the
inpainted crop; cropping and compositing are the photo pipeline's job (C10).
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

import cv2
import numpy as np

from core.engines.base import BaseEngine, CancelledError

_DEFAULT_INPAINT_RADIUS = 3


class OpenCVInpaintEngine(BaseEngine):
    """Fills a masked region of a still image with ``cv2.inpaint()``."""

    @property
    def name(self) -> str:
        return "OpenCV Inpaint"

    def process(
        self,
        media_path: str,
        mask: np.ndarray,
        options: dict[str, Any],
        progress_cb: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        # 1. Read the (already-cropped) image.
        image = cv2.imread(media_path)
        if image is None:
            raise RuntimeError(
                f"Cannot read image '{media_path}'. Check that the file exists "
                "and is a supported image format."
            )

        # 2. Honour cancellation before doing the (cheap but non-zero) work.
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Processing cancelled by user.")

        # 3. Classical inpaint. Telea is the default (better on larger areas);
        #    Navier-Stokes is the documented alternative.
        radius = options.get("inpaint_radius", _DEFAULT_INPAINT_RADIUS)
        method = options.get("inpaint_method", cv2.INPAINT_TELEA)
        result = cv2.inpaint(image, mask, radius, method)

        # 4. Save into the caller-managed work_dir.
        out_path = os.path.join(options["work_dir"], "opencv_inpainted.png")
        cv2.imwrite(out_path, result)

        # 5. Inpainting is a single near-instant call — no intermediate progress.
        if progress_cb is not None:
            progress_cb(1.0)

        return out_path


def _main() -> None:
    """CLI smoke test: run the full photo flow on one image without the UI."""
    import argparse
    import shutil
    import tempfile

    from core import compositor, crop_planner

    parser = argparse.ArgumentParser(
        description="Run OpenCV inpainting on a still (smoke test)."
    )
    parser.add_argument("image", help="Path to a test image.")
    parser.add_argument("mask_png", help="Path to a grayscale mask PNG.")
    parser.add_argument(
        "--method",
        default="telea",
        choices=("telea", "ns"),
        help="Inpaint method: 'telea' (default) or 'ns' (Navier-Stokes).",
    )
    parser.add_argument(
        "--radius", type=int, default=_DEFAULT_INPAINT_RADIUS, help="Inpaint radius."
    )
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"Cannot read image: {args.image}")

    mask = cv2.imread(args.mask_png, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        parser.error(f"Cannot read mask image: {args.mask_png}")

    method = cv2.INPAINT_NS if args.method == "ns" else cv2.INPAINT_TELEA

    frame_h, frame_w = image.shape[:2]
    cx, cy, cw, ch = crop_planner.compute_crop_box(mask, frame_w, frame_h)
    cropped_image = image[cy : cy + ch, cx : cx + cw]
    cropped_mask = crop_planner.crop_mask(mask, cx, cy, cw, ch)

    work_dir = tempfile.mkdtemp(prefix="opencv_smoke_")
    try:
        crop_path = os.path.join(work_dir, "crop.png")
        cv2.imwrite(crop_path, cropped_image)

        options = {
            "work_dir": work_dir,
            "inpaint_radius": args.radius,
            "inpaint_method": method,
        }

        def print_progress(p: float) -> None:
            print(f"\rProgress: {p:.0%}", end="", flush=True)

        inpainted_path = OpenCVInpaintEngine().process(
            crop_path, cropped_mask, options, progress_cb=print_progress
        )
        inpainted_crop = cv2.imread(inpainted_path)

        alpha = compositor.build_feathered_alpha(cropped_mask)
        result = compositor.composite_photo(image, inpainted_crop, cx, cy, alpha)

        out_path = os.path.join(work_dir, "opencv_result.png")
        cv2.imwrite(out_path, result)
        # Copy out of the temp dir so it survives cleanup.
        final_path = os.path.abspath("opencv_smoke_result.png")
        shutil.copyfile(out_path, final_path)
        print(f"\nResult: {final_path}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    _main()
