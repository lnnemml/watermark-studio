# Wiki Index — Watermark Studio

Catalog of all wiki pages. Update this file whenever a page is added or significantly changed.

## Core pages
- [roadmap.md](roadmap.md) — 22 atomic implementation steps across stages A–H, with status checkboxes, plus a Future ideas section carrying the gated assisted-masking cluster and the SaaS direction. The single source of "what's next".
- [architecture.md](architecture.md) — system layers, module map, data flow for video and photo pipelines, VRAM presets.
- [learnings.md](learnings.md) — accumulated non-obvious lessons from CLI prototyping; read before touching the core pipeline.
- [conventions.md](conventions.md) — code style, commit format, testing approach, session workflow.
- [log.md](log.md) — append-only chronological record of steps, fixes, decisions.

## Decisions (ADRs)
- [decisions/0001-pyside6-over-web-ui.md](decisions/0001-pyside6-over-web-ui.md) — desktop Qt over Gradio/web.
- [decisions/0002-crop-pipeline-for-propainter.md](decisions/0002-crop-pipeline-for-propainter.md) — process a small crop, not the full frame.
- [decisions/0003-masked-composite-only.md](decisions/0003-masked-composite-only.md) — composite only masked pixels back, feathered.
- [decisions/0004-lama-for-photos.md](decisions/0004-lama-for-photos.md) — LaMa for stills (loaded directly via torch.jit, iopaint dropped); OpenCV as fallback.
- [decisions/0005-manual-mask-no-autodetect.md](decisions/0005-manual-mask-no-autodetect.md) — manual brush editor; auto-detection retired.

## Raw sources (immutable, in /raw)
- `raw/research/initial-plan.md` — the full initial implementation plan (2026-07-13).
- `raw/prototypes/remove_watermark.py` — CLI prototype: classical OpenCV pipeline (mean-frame mask, tight inpaint, temporal plate).
- `raw/prototypes/propainter_clean.py` — CLI prototype: ProPainter crop pipeline with manual mask editor and masked composite. **Reference implementation for the core pipeline.**
