# ADR-0004: LaMa (via iopaint) for photos, OpenCV as fallback

**Date:** 2026-07-13 · **Status:** accepted

## Context
ProPainter is video-only (needs temporal neighbors). Photos need their own engine. LaMa is the strongest open-source object-removal model for stills (Magic-Eraser-class); classical OpenCV inpainting is weak but dependency-free.

## Decision
LamaEngine uses the `iopaint` package as a library (optional dependency). If absent or GPU unavailable, fall back to OpenCVEngine with an honest quality warning.

## Consequences
- Photo quality matches the video pipeline's bar when LaMa is available.
- App must degrade gracefully: engine selection is capability-aware, not hardcoded.

## Superseded detail (2026-07-24)
The original plan was to consume **iopaint** as a library for LaMa. This was
replaced with a **direct `torch.jit.load`** of `big-lama.pt`:
- iopaint was archived (Aug 2025) and pulled in ~2 GB of unrelated dependencies
  (gradio, fastapi, diffusers, Stable Diffusion) just to run one JIT model.
- We already ship torch (ProPainter needs it), so LaMa needs no extra deps.
- `LamaEngine` now downloads `big-lama.pt` once to `~/.cache/watermark-studio/`
  (MD5-verified) and runs inference directly (see L15). The capability gate is
  now "is torch importable", not "is iopaint importable".
The decision itself (LaMa preferred, OpenCV fallback, graceful degradation) is
unchanged — only the delivery mechanism. The "one unified UI + masked-composite
guarantee" rationale still holds, now trivially since we call the model directly.
