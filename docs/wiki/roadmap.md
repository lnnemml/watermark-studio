# Roadmap

22 atomic steps across stages A–H. One step = one focused commit. Statuses: `[ ]` todo · `[~]` in progress · `[x]` done.
Detailed rationale for steps 1–15: `raw/research/initial-plan.md` §8. Stages F–H were planned later
(after Stage D shipped) and their rationale lives in this file, not in §8.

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
  *Deliberately deferred: PyInstaller freezes the build and adds a rebuild cycle to every change, and a torch + CUDA + PySide6 bundle is large and fragile. Revisit when features stabilize or the tool goes to external users. Meanwhile a `.desktop` entry pointing at `.venv/bin/python app.py` covers launch convenience.*

## Stage F — Multi-document

Tabs let Anton keep several files open and switch between them, and are a prerequisite for
per-document state (timeline masks in Stage G need the same foundation).

- [ ] **F16. Document model** — extract per-file state (`_current_info`, `_first_frame`,
  `_mean_frame`, `_frame_extractor`, `_last_result_path`, mask model) out of `MainWindow` into a
  `Document` object. **No user-visible change** — pure refactor with tests proving state
  isolation. Needs an ADR (document/tab model). Everything in F–G depends on this; doing tabs
  before it would scatter per-document state across MainWindow.
- [ ] **F17. Tabs** — `QTabWidget` with `+` and closable tabs, one Document per tab.
  Includes an **app-level job queue**: N tabs must not each spawn a ProPainter subprocess
  (3 concurrent runs = OOM on 4 GB, L6). Tabs enqueue; the queue runs one job at a time and
  reuses the sequential pattern already proven in `BatchWorker`. A queued tab shows its
  position; the active one shows progress.
- [ ] **F18. Result view in-tab** — Source/Result switch inside a tab after processing, so the
  result is inspectable without the Compare dialog. Result view is read-only (mask hidden).
  Plus "Open result in new tab" for chained edits — a natural fit for the tab model.

## Stage G — Timeline-based masks

Closes a real capability gap: a watermark or object that **moves** cannot be handled at all
today, because one mask is applied to the whole video.

- [ ] **G19. Spike: ProPainter mask input** — determine whether ProPainter accepts a
  *directory* of per-frame masks (and if so, whether it requires exactly `frame_count` files).
  Write the finding as an ADR. **This gates the whole stage**: per-frame masks mean union-crop
  plus a single ProPainter run; if only a single mask is accepted, the fallback is temporal
  segmentation with N runs and concatenation, which risks visible seams. See `fix(B6)` in
  log.md — a directory was tried once and reverted, so start from that commit's findings.
- [ ] **G20. Segment model (core)** — Qt-free segment list `(start_frame, end_frame, mask)`
  with serialization, a union-crop planner across all segments, and per-frame mask generation.
  Standalone tests. Pipeline before UI, as B5 preceded B8. **Known risk:** spatially distant
  segments inflate the union box past `max_crop` → OOM on 4 GB; needs a warning or a fallback.
- [ ] **G21. Segment UI** — segment markers on the D13 timeline, add/remove/edit a segment,
  paint a mask per segment. **v1 semantics: step functions** — a mask is constant within its
  segment. Interpolating masks between keyframes is close to tracking and stays out of scope.

## Stage H — Quality & engine routing

- [ ] **H22. Quality modes + engine auto-selection** — Fast / Balanced / Best as a per-job
  choice, plus engine routing by task type (extending `select_photo_engine()`).
  **Design constraint:** quality modes and VRAM presets are orthogonal axes and must not be
  conflated. A VRAM preset is a hardware ceiling set once in Settings; quality is a per-job
  choice. "Best" must be **clamped** by the active VRAM preset, or a 4 GB user picks Best and
  gets an OOM.

## Future ideas (unscheduled)

- **Timeline-based multi-mask editing** — now scheduled as **Stage G**.

### Assisted masking — gated on dogfooding data

Deliberately unscheduled. This cluster is the only research-risk work in the plan: no
prototype exists, no learnings are recorded for it, and "is this mask good enough?" has no
passing test. Its value depends on measurements Anton does not have yet.

**The gate:** use the tool on real NORA work for ~2 weeks after Stage G ships, then check
whether these are needed at all:
- If the watermarks in the real workload are **static** (the Gemini sparkle case), Stage G's
  timeline masks already cover them and tracking is unnecessary.
- **Click-to-select** saves seconds per file, but D11 presets already save those seconds on
  repeat work — the marginal gain may be near zero for this workflow.
- **Automatic detection** only pays off on heterogeneous content, not on 20 files sharing one
  overlay position.

Items, cheapest-first (build in this order *if* the gate opens):
- **Cheap object tracking** — CSRT / template matching on the mask bounding box, generating
  segments automatically. No new dependencies. Try this before reaching for SAM.
- **AI click-to-select (SAM 2)** — needs a spike first: which model variant, how much VRAM,
  whether it coexists with ProPainter on 4 GB.
- **Automatic static-overlay detection** — via **temporal variance** (low per-pixel variance
  where the rest of the frame moves), not the brightness threshold that failed in prototyping.

**Both AI items must supersede ADR-0005 explicitly.** That ADR retired auto-detection after a
brightness-threshold approach over the mean frame failed. SAM and temporal-variance analysis
are different techniques, not a retry of the same one — but per CLAUDE.md an existing ADR is
never silently contradicted. Frame them as **"propose a mask, user confirms"**, never
auto-apply; that keeps the spirit of 0005 intact.

### Cloud / SaaS

A **separate repository** that imports `core/` as a library — not a stage of this project.
`core/` is already Qt-free with path-based pipelines, progress callbacks and a threaded
cancel event, which is close to a usable worker shape; that discipline is what makes this
possible later. Positioned as **AI object removal** (the category Adobe Generative Fill,
Runway and Canva Magic Eraser occupy), not as a watermark remover.

Prerequisites before any cloud code:
- **Unit economics measured, not assumed.** The app's own logs already record processing time
  per resolution — dogfooding produces the real GPU-minute cost.
- **ToS + abuse policy + retention policy.** Standard SaaS hygiene for a hosted processing
  service, regardless of category framing.
- **A validated use case from external users**, per the GTM sequence: internal dogfooding →
  5–10 external users → find the sharpest use case → cloud MVP.

## Pace note

Stages A–E landed in ~3 days part-time (18 commits). That velocity came from properties that
**do not hold for F onward**:

- The CLI prototypes had already proven the pipeline, and L1–L16 were recorded *before* the app
  existed — implementation was translation, not discovery.
- No step carried research risk ("will this even work?").
- Every step was **additive**. The core pipeline (B5–B8) was never restructured, and existing
  tests kept passing untouched.
- Small blast radius: one or two files per step, new tests rather than rewritten ones.

From F onward: F16 refactors the file everything depends on, G19 is a spike whose answer can
invalidate its stage's design, and the assisted-masking cluster is research with a real chance
of "not good enough". Manual verification also costs wall-clock time now — testing timeline
masks means processing real video and inspecting seams.

Working estimate: **F 4–6 sessions, G 6–8, H 1** (~1.5–2 weeks part-time), with G doubling if
the G19 spike comes back negative. The assisted-masking cluster is not estimable in these
units, which is exactly why it is gated rather than scheduled.
