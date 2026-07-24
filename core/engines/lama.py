"""LamaEngine — LaMa inpainting for stills, loaded directly via ``torch.jit``.

LaMa is the strongest open-source object-removal model for photos
(Magic-Eraser-class). The model itself is a single ~300 MB ``torch.jit``
ScriptModule (``big-lama.pt``); running it needs nothing more than torch. We load
it directly rather than through iopaint (archived Aug 2025, which dragged in ~2 GB
of unrelated deps — gradio, fastapi, diffusers, Stable Diffusion — just to run
this one JIT model; see L15).

Per ADR-0004 LaMa is the *preferred* photo engine and the OpenCV inpainter is the
fallback: when torch is unavailable, :func:`core.job_runner.select_photo_engine`
degrades to :class:`~core.engines.opencv_inpaint.OpenCVInpaintEngine`.

The weights are downloaded once on first use to ``~/.cache/watermark-studio/`` and
verified by MD5 — never vendored into the repo. The loaded model is cached
per-device at module level so a batch of photos in one session doesn't reload it.

Like every engine in ``core/`` this is Qt-free, and torch is imported lazily
inside :meth:`process` / :meth:`check_available` so importing this module never
requires torch (the fallback logic must work without it).
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.engines.base import BaseEngine, CancelledError

# Prebuilt big-lama JIT model (same artifact iopaint downloaded).
_LAMA_MODEL_URL = (
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
)
_LAMA_MODEL_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"
_CACHE_DIR = Path.home() / ".cache" / "watermark-studio"
_MODEL_PATH = _CACHE_DIR / "big-lama.pt"

# Cache the loaded LaMa model per device string ("cpu"/"cuda") so processing a
# batch of photos in one session doesn't reload the weights each time.
_MODEL_CACHE: dict[str, Any] = {}


class LamaEngine(BaseEngine):
    """Runs LaMa inpainting on a cropped still via a direct ``torch.jit`` model."""

    @property
    def name(self) -> str:
        return "LaMa"

    @classmethod
    def check_available(cls) -> bool:
        """Return True if torch is importable (the gate for auto-selection).

        Best-effort: any import failure means "not available", never raises. The
        model weights are downloaded lazily on first :meth:`process`, so their
        presence is not part of availability.
        """
        try:
            import importlib.util

            return importlib.util.find_spec("torch") is not None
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
        # torch is optional — import lazily and fail with guidance.
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed, so the LaMa engine is unavailable. "
                "Install it with: pip install torch\n"
                "Falling back to OpenCV inpainting for lower quality."
            ) from exc

        # 1. Read the (already-cropped) image.
        image = cv2.imread(media_path)
        if image is None:
            raise RuntimeError(
                f"Cannot read image '{media_path}'. Check that the file exists "
                "and is a supported image format."
            )

        # 2. Honour cancellation before the (slow) model load / inference.
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Processing cancelled by user.")

        # 3. Load (or reuse) the JIT model on the requested device. First call
        #    downloads and MD5-verifies the weights into our own cache dir.
        device = options.get("device", "cpu")
        log_cb = options.get("log_cb")
        model = _get_model(device, log_cb)

        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Processing cancelled by user.")

        # 4. Run inference. Ported verbatim from iopaint's LaMa.forward():
        #    image is RGB (H, W, 3), mask is grayscale (H, W) with 255 = remove;
        #    the returned image is BGR.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        norm_image = _norm_img(rgb)  # CHW float32 [0..1]
        norm_mask = _norm_img(mask)  # 1HW float32 [0..1]
        norm_mask = (norm_mask > 0) * 1  # binarize

        img_t = torch.from_numpy(norm_image).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(norm_mask).float().unsqueeze(0).to(device)

        with torch.no_grad():
            inpainted = model(img_t, mask_t)

        cur_res = inpainted[0].permute(1, 2, 0).detach().cpu().numpy()
        cur_res = np.clip(cur_res * 255, 0, 255).astype("uint8")
        result = cv2.cvtColor(cur_res, cv2.COLOR_RGB2BGR)

        # 5. Save into the caller-managed work_dir.
        out_path = os.path.join(options["work_dir"], "lama_inpainted.png")
        cv2.imwrite(out_path, result)

        # 6. Single inference call — report completion.
        if progress_cb is not None:
            progress_cb(1.0)

        return out_path


def _norm_img(np_img: np.ndarray) -> np.ndarray:
    """Normalise an image for LaMa: HWC (or HW) uint8 → CHW float32 in [0, 1].

    Ported from iopaint's ``helper.norm_img``.
    """
    if len(np_img.shape) == 2:
        np_img = np_img[:, :, np.newaxis]
    np_img = np.transpose(np_img, (2, 0, 1))  # HWC -> CHW
    return np_img.astype("float32") / 255


def _get_model(device: str, log_cb: Callable[[str], None] | None = None) -> Any:
    """Return a cached LaMa JIT model for ``device`` (loading it if needed).

    Downloads and verifies the weights on first use, then loads them with
    ``torch.jit.load`` and caches the module in-process per device.
    """
    cached = _MODEL_CACHE.get(device)
    if cached is None:
        import torch

        if not _MODEL_PATH.exists():
            _download_model(_MODEL_PATH, log_cb)
        model = torch.jit.load(str(_MODEL_PATH), map_location=device)
        model.eval()
        cached = model
        _MODEL_CACHE[device] = cached
    return cached


def _download_model(
    target_path: Path, log_cb: Callable[[str], None] | None = None
) -> None:
    """Download the big-lama weights to ``target_path`` and verify the MD5.

    Uses ``torch.hub.download_url_to_file`` (progress bar, already available via
    torch). On MD5 mismatch the partial file is deleted and a ``RuntimeError`` is
    raised so a corrupt download can't be silently cached.
    """
    import torch

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if log_cb is not None:
        log_cb("Downloading LaMa model (~300 MB, first time only)...")

    try:
        torch.hub.download_url_to_file(_LAMA_MODEL_URL, str(target_path))
    except Exception as exc:  # noqa: BLE001 - network/IO failure → human message
        target_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download the LaMa model from {_LAMA_MODEL_URL}: {exc}"
        ) from exc

    actual_md5 = _md5(target_path)
    if actual_md5 != _LAMA_MODEL_MD5:
        target_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Downloaded LaMa model is corrupt "
            f"(MD5 {actual_md5}, expected {_LAMA_MODEL_MD5}). "
            "The download was deleted — please try again."
        )


def _md5(path: Path) -> str:
    """Return the hex MD5 of a file, read in chunks to bound memory."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
            "PyTorch is not installed — install it with 'pip install torch' "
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

        options = {
            "work_dir": work_dir,
            "device": args.device,
            "log_cb": lambda m: print(m),
        }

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
