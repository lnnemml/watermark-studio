# ADR-0005: Manual brush mask; auto-detection retired

**Date:** 2026-07-13 · **Status:** accepted

## Context
Three auto-detection attempts failed in prototyping: brightness threshold grabbed the wrong blob (a hand brighter than the sparkle), largest-connected-component picked non-watermark regions, edge-sharpness suggestion was unreliable on textured backgrounds. Each failure cost a full processing round.

## Decision
The user paints the mask manually over the mean-frame preview. No auto-detection in the product. Repeatability comes from mask presets (roadmap D11) instead — deterministic, zero false positives.

## Consequences
- One-time ~20s of manual work per new watermark layout; near-zero for repeated layouts via presets.
- Mask editor UX (brush, zoom, undo) is a first-class investment (step A4).
- Revisit only if a reliably better detector appears; supersede this ADR explicitly.
