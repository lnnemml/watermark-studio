# ADR-0002: Process a small crop, not the full frame

**Date:** 2026-07-13 · **Status:** accepted

## Context
ProPainter on full 1080×1920 frames does not fit in 4GB VRAM (RTX 3050 Laptop) and degrades untouched regions through re-encoding.

## Decision
Crop a square around the mask (divisible by 16, ~320px typical, clamped to frame), run ProPainter on the crop only, composite back. Proven in `raw/prototypes/propainter_clean.py`.

## Consequences
- 4GB VRAM is comfortably sufficient; processing is seconds not minutes.
- Full-quality passthrough of everything outside the crop.
- CropPlanner must handle masks near frame edges and (later) multiple disjoint masks → multiple crops or one bounding crop; decide at D-stage if needed.
