# ADR-0004: LaMa (via iopaint) for photos, OpenCV as fallback

**Date:** 2026-07-13 · **Status:** accepted

## Context
ProPainter is video-only (needs temporal neighbors). Photos need their own engine. LaMa is the strongest open-source object-removal model for stills (Magic-Eraser-class); classical OpenCV inpainting is weak but dependency-free.

## Decision
LamaEngine uses the `iopaint` package as a library (optional dependency). If absent or GPU unavailable, fall back to OpenCVEngine with an honest quality warning.

## Consequences
- Photo quality matches the video pipeline's bar when iopaint is installed.
- App must degrade gracefully: engine selection is capability-aware, not hardcoded.
- Note: IOPaint also exists as a standalone app; we deliberately consume it as a library to keep one unified UI and the masked-composite guarantee (ADR-0003).
