# Roadmap

15 atomic steps. One step = one focused commit. Statuses: `[ ]` todo · `[~]` in progress · `[x]` done.
Detailed rationale for each step: `raw/research/initial-plan.md` §8.

## Stage A — Skeleton
- [x] **A1. Project scaffold** — app.py with empty MainWindow, requirements.txt, config.py with defaults (paths, VRAM presets), package structure wired.
- [x] **A2. DropZone + MediaProbe** — drag&drop and file dialog (mp4/mov/webm/png/jpg/webp), probe type/resolution/fps/duration, show metadata.
- [x] **A3. PreviewCanvas** — display image or mean-frame of video (port `compute_mean_frame` from prototype), zoom/pan.
- [x] **A4. MaskCanvas** — brush/eraser over preview, size control, undo/redo (numpy snapshots per stroke).

## Stage B — Pipeline
- [x] **B5. Port core functions** — crop_planner, compositor (feathered masked blend) from `raw/prototypes/propainter_clean.py` into `core/`, standalone tests.
- [x] **B6. ProPainterEngine** — subprocess wrapper, stdout progress parsing, cancel, VRAM presets, free-VRAM preflight check.
- [x] **B7. JobRunner** — QThread worker with progress/log/finished/error signals, wired to UI progress bar + Cancel.
- [x] **B8. End-to-end happy path** — drop video → mask → Process → clean file in output folder. **Milestone: daily-usable tool.**
  *Was single-file-per-session; fixed in D14 (File→Open + window-wide drag-and-drop).*

## Stage C — Photos
- [x] **C9. OpenCVEngine** — instant CPU inpainting for stills (fallback path).
- [x] **C10. LamaEngine** — LaMa (direct torch.jit.load), engine auto-selection by media type, graceful degradation if torch absent.

## Stage D — Production features
- [x] **D11. Mask presets** — save/load/apply masks keyed to resolution ("Gemini sparkle 1080×1920"). One-click repeat workflow.
- [x] **D12. Batch queue** — enqueue N files with a preset, sequential processing, per-item status.
- [x] **D13. Before/after + timeline** — split-slider comparison of result; scrub source video to verify mask against motion.
- [x] **D14. Polish** — File→Open (Ctrl+O) + window-wide drag-and-drop re-open (fixes single-file-per-session), Settings dialog, output name templates.

## Stage E — Distribution
- [ ] **E15. Packaging** — PyInstaller build, .desktop entry for Linux Mint, install README (incl. ProPainter setup).

## Future ideas (post-E)
- **Timeline-based multi-mask editing** — different masks for different time ranges within a video. Currently the app applies one mask to the entire video; this would allow marking different zones at different timestamps (e.g. a watermark moves, or different objects need removal at different points). Requires a timeline UI with segment markers, per-segment mask storage, and segmented ProPainter invocations. Builds on D13's timeline scrubbing.
