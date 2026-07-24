"""LamaEngine — LaMa inpainting for stills via the iopaint library.

LaMa is the strongest open-source object-removal model for photos
(Magic-Eraser-class). Per ADR-0004 we consume ``iopaint`` **as a library**, not
as its standalone app, so we keep our own UI and the masked-composite guarantee
(ADR-0003). iopaint is an *optional* dependency — it is deliberately absent from
``requirements.txt`` (it drags in a full torch stack). When it is missing the
engine raises a clear, actionable ``RuntimeError`` and the photo pipeline falls
back to :class:`~core.engines.opencv_inpaint.OpenCVInpaintEngine`
(see :func:`core.job_runner.select_photo_engine`).

iopaint's library surface (``iopaint.model_manager.ModelManager`` +
``iopaint.schema.InpaintRequest``) is clean enough that we use it directly rather
than shelling out the way ProPainterEngine does. The model manager takes an RGB
image and a grayscale mask (255 = remove) and returns a BGR result. iopaint
downloads the LaMa weights on first use and caches them. The loaded model is
cached per-device at module level so repeated photos don't reload it (L15).

Like every engine in ``core/`` this is Qt-free. iopaint (and torch) are imported
lazily inside :meth:`process` so importing this module never requires them.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

import cv2
import numpy as np

from core.engines.base import BaseEngine, CancelledError

_IOPAINT_MISSING_MSG = (
    "iopaint is not installed. Install it with: pip install iopaint\n"
    "Falling back to OpenCV inpainting for lower quality."
)

# Cache the loaded LaMa model per device string ("cpu"/"cuda") so processing a
# batch of photos in one session doesn't reload the weights each time (L15).
_MODEL_CACHE: dict[str, Any] = {}


class LamaEngine(BaseEngine):
    """Runs LaMa inpainting on a cropped still via the iopaint library."""

    @property
    def name(self) -> str:
        return "LaMa"

    @classmethod
    def check_available(cls) -> bool:
        """Return True if iopaint is importable (used by engine auto-selection).

        Best-effort: any import failure means "not available", never raises.
        """
        try:
            import importlib.util

            return importlib.util.find_spec("iopaint") is not None
        except (ImportError, ValueError):
            return False

    def process(
        self,
        media_path: str,
        mask: np.ndarray,
        options: dict[str, Any],
        progress_cb: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        # 1. iopaint is optional — import lazily and fail with guidance.
        try:
            from iopaint.model_manager import ModelManager
            from iopaint.schema import InpaintRequest
        except ImportError as exc:
            raise RuntimeError(_IOPAINT_MISSING_MSG) from exc

        # 2. Read the (already-cropped) image.
        image = cv2.imread(media_path)
        if image is None:
            raise RuntimeError(
                f"Cannot read image '{media_path}'. Check that the file exists "
                "and is a supported image format."
            )

        # 3. Honour cancellation before the (slow) model load / inference.
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Processing cancelled by user.")

        # 4. Load (or reuse) the LaMa model on the requested device. iopaint
        #    downloads weights on first use and caches them on disk; we cache the
        #    loaded model in-process per device (L15).
        device = options.get("device", "cpu")
        model = _get_model(ModelManager, device)

        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Processing cancelled by user.")

        # 5. Run inference. iopaint expects an RGB image (H, W, 3) and a
        #    grayscale mask (H, W), 255 = inpaint; it returns a BGR image.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        request = InpaintRequest()  # LaMa ignores the SD-specific fields
        result = model(rgb, mask, request)
        result = np.asarray(result, dtype=np.uint8)

        # 6. Save into the caller-managed work_dir.
        out_path = os.path.join(options["work_dir"], "lama_inpainted.png")
        cv2.imwrite(out_path, result)

        # 7. Single inference call — report completion.
        if progress_cb is not None:
            progress_cb(1.0)

        return out_path


def _get_model(model_manager_cls: Any, device: str) -> Any:
    """Return a cached LaMa ModelManager for ``device`` (loading it if needed)."""
    cached = _MODEL_CACHE.get(device)
    if cached is None:
        import torch

        cached = model_manager_cls(name="lama", device=torch.device(device))
        _MODEL_CACHE[device] = cached
    return cached


def _main() -> None:
    """CLI smoke test: run the full photo flow on one image without the UI."""
    import argparse
    import shutil
    import tempfile

    from core import compositor, crop_planner

    parser = argparse.ArgumentParser(
        description="Run LaMa inpainting on a still (smoke test)."
    )
    parser.add_argument("image", help="Path to a test image.")
    parser.add_argument("mask_png", help="Path to a grayscale mask PNG.")
    parser.add_argument(
        "--device", default="cpu", help="Torch device: 'cpu' (default) or 'cuda'."
    )
    args = parser.parse_args()

    if not LamaEngine.check_available():
        parser.error(
            "iopaint is not installed — install it with 'pip install iopaint' "
            "to run this smoke test."
        )

    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"Cannot read image: {args.image}")

    mask = cv2.imread(args.mask_png, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        parser.error(f"Cannot read mask image: {args.mask_png}")

    frame_h, frame_w = image.shape[:2]
    cx, cy, cw, ch = crop_planner.compute_crop_box(mask, frame_w, frame_h)
    cropped_image = image[cy : cy + ch, cx : cx + cw]
    cropped_mask = crop_planner.crop_mask(mask, cx, cy, cw, ch)

    work_dir = tempfile.mkdtemp(prefix="lama_smoke_")
    try:
        crop_path = os.path.join(work_dir, "crop.png")
        cv2.imwrite(crop_path, cropped_image)

        options = {"work_dir": work_dir, "device": args.device}

        def print_progress(p: float) -> None:
            print(f"\rProgress: {p:.0%}", end="", flush=True)

        inpainted_path = LamaEngine().process(
            crop_path, cropped_mask, options, progress_cb=print_progress
        )
        inpainted_crop = cv2.imread(inpainted_path)

        alpha = compositor.build_feathered_alpha(cropped_mask)
        result = compositor.composite_photo(image, inpainted_crop, cx, cy, alpha)

        final_path = os.path.abspath("lama_smoke_result.png")
        cv2.imwrite(final_path, result)
        print(f"\nResult: {final_path}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    _main()
