# ADR-0003: Composite only masked pixels, feathered

**Date:** 2026-07-13 · **Status:** accepted

## Context
Overlaying the entire processed crop back onto the original shifted colors on surrounding content (laptop lid tone visibly changed) — ProPainter/encode round-trip alters even "untouched" pixels.

## Decision
Blend back only pixels under the user mask with a feathered alpha (~12px, dilate + gaussian). Everything outside the mask remains byte-identical to source.

## Consequences
- Zero color drift outside the mask; artifacts confined to the repaired zone.
- Feather radius is a setting (default 12px).
- Applies to all engines (video and photo) — implemented once in core/compositor.
