# Log — append-only

## [2026-07-13] note | Project initialized
Repo skeleton created: llm-wiki structure (raw/ + docs/wiki/ + CLAUDE.md schema), empty code dirs (ui/, core/, presets/, tests/). CLI prototypes and initial plan filed into raw/ as immutable sources. Five ADRs recorded from prototyping phase. No implementation yet — next action is roadmap step A1.

## [2026-07-22] step | A1 project scaffold
Added entry point `app.py` (QApplication → empty `MainWindow`, 900×600 min, title "Watermark Studio"), `ui/main_window.py`, and `requirements.txt` (PySide6/opencv-headless/numpy only). Added top-level `config.py`: JSON settings in `~/.config/watermark-studio/settings.json` with load/save/get/set, first-run defaults, and the fixed VRAM presets table (`4gb_safe`/`8gb_plus`/`cpu_only`) from architecture.md. Wired package `__init__.py` files for `core/`, `core/engines/`, `ui/`; removed their `.gitkeep`s. config.py smoke-tested standalone; UI modules byte-compiled (PySide6 not installed in this env, GUI not launched).

## [2026-07-22] step | A2 DropZone + MediaProbe
Added `core/media_probe.py` (Qt-free): `probe(path) -> MediaInfo` dataclass via OpenCV, extension-based type detection (video: mp4/mov/webm; photo: png/jpg/jpeg/webp), FOURCC codec decode, duration = frames/fps; `ValueError` with human messages for unsupported/corrupt files. Added `ui/drop_zone.py` (`DropZone(QWidget)`: drag-drop + QFileDialog, dashed-border drop target with hover highlight, `file_dropped(str)` signal, takes first file on multi-drop). Wired `ui/main_window.py`: DropZone as central widget, probe on drop → one-line metadata in status bar (`_format_media_info`), `QMessageBox.warning` on probe error. media_probe tested standalone (photo/video/unsupported/corrupt all pass); formatter output matches spec; UI byte-compiled (PySide6 absent in env, GUI not launched).

## [2026-07-22] step | A3 PreviewCanvas
Added `core/mean_frame.py` (Qt-free): ported `compute_mean_frame` from the ProPainter prototype — samples up to `max_samples` evenly-spaced frames, accumulates in float64, returns uint8 mean; `cap.release()` in a `finally`, `ValueError` (not `sys.exit`) when no frames read (L3: mean frame is the mask canvas). Added `ui/preview_canvas.py` (`PreviewCanvas(QGraphicsView)`): QGraphicsScene + named `self._image_item` (A4 will layer the mask on top), `set_image(bgr)` stores `self._source_image` and BGR→RGB→QPixmap, `fit_to_view` on load; cursor-anchored wheel zoom (0.1×–10×), middle-drag pan via scrollbars, crosshair cursor otherwise, Ctrl+0 / double-click reset. Rewired `ui/main_window.py` to a `QStackedWidget` (DropZone page 0 / PreviewCanvas page 1): on drop, probe → build preview (`cv2.imread` for photos, `compute_mean_frame` for video, under a `WaitCursor`) → show canvas + status summary; `QMessageBox.warning` and stay on DropZone on error. mean_frame tested standalone (mean correctness + moving block averaging out + error path); all modules byte-compiled (PySide6 absent in env, GUI not launched).

## [2026-07-22] fix | UX: first-frame default + tool modes
After manual testing Stage A: (1) video preview now shows the first frame by
default; mean frame available via toolbar toggle (computed lazily, cached).
(2) Tool modes (Navigate/Paint/Erase) replace the old LMB=paint/RMB=erase
scheme — Navigate is the default, LMB always does the active tool's action,
MMB pan remains as a shortcut in all modes. Toolbar with keyboard shortcuts
V/B/E/M added. Files: ui/main_window.py, ui/mask_canvas.py.

## [2026-07-22] step | A4 MaskCanvas
Split across the core/ui boundary. `core/mask_model.py` (Qt-free): `MaskModel(width,height)` owns a uint8 (H,W) mask (255=masked), `apply_stroke` ports the prototype `_stroke` (cv2.line thickness `radius*2` + end circle → no gaps, **L10**); stroke-granular undo/redo (`begin_stroke` snapshots on mouse-down and clears redo), 50-step cap, `is_empty`/`clear`/`get_mask` (returns a copy). `ui/mask_canvas.py` (`MaskCanvas(PreviewCanvas)`): translucent-red RGBA overlay item above the image layer, brush painting LMB=paint/RMB=erase delegating to the model, zoom-aware yellow brush-outline cursor (cosmetic pen), Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z undo/redo. Middle-drag pan and non-Ctrl wheel zoom still fall through to `PreviewCanvas` untouched. **L9**: mouse-move paints only while `event.buttons()` still holds the button (ends stroke otherwise — no ghost-painting). **L11**: brush size via `+`/`=`/`]` and `-`/`_`/`[` (±2, clamp 1–60) plus Ctrl+wheel; **L5** eased by a generous default radius (12) and quick resize. `ui/main_window.py` now hosts MaskCanvas (page 1), calls `set_media`, and shows `... | Brush: Npx  LMB=paint RMB=erase` via a `brush_size_changed` signal. MaskModel tested standalone (dot/line-gap/copy-isolation/undo-redo granularity/erase/redo-clear/clear-undo/50-cap all pass); RGBA overlay mapping verified; UI byte-compiled (PySide6 absent in env, GUI not launched).

## [2026-07-23] step | B5 port core functions
Added `core/crop_planner.py` (compute_crop_box from mask array, div-16 square crop clamped to frame; crop_mask helper) and `core/compositor.py` (build_feathered_alpha with dilate+gaussian, composite_frame for per-frame masked blend, composite_photo alias). Both Qt-free, pure numpy/cv2. Standalone pytest suite: tests/test_crop_planner.py (8 cases) + tests/test_compositor.py (8 cases), all pass. Note: cover-the-bbox step rounds side *up* to /16 (spec's round-down applies only to the frame-fit clamp) so the crop never clips the mask (test_basic_center).

## [2026-07-23] step | B6 ProPainterEngine
Added `core/engines/base.py` (BaseEngine ABC: process/name interface, CancelledError) and `core/engines/propainter.py` (ProPainterEngine: subprocess wrapper for inference_propainter.py, stdout progress parsing via fraction regex, cancel via terminate/kill, VRAM-preset-aware command builder, OOM/dependency/generic error detection with human messages; check_vram() nvidia-smi preflight; check_installation() path validator; CLI smoke test via __main__). Unit tests with mocked subprocess: tests/test_propainter_engine.py (10 cases), all pass.

## [2026-07-23] step | B7 JobRunner
Added `core/job_runner.py` (Qt-free pipeline orchestrator: compute crop → ffmpeg crop → engine.process → frame-by-frame composite_video → ffmpeg mux audio; progress weighting across 4 stages; cancel_event checked between stages and per-frame; temp work_dir in try/finally; check_ffmpeg utility). Added `ui/job_worker.py` (JobWorker QThread wrapper: translates progress/log/finished/error callbacks into Qt signals; mask snapshot on creation; cancel via threading.Event). Updated `ui/main_window.py`: progress bar and cancel button in status bar (hidden when idle), log dock panel, _set_processing state toggle, _start_worker wiring method for B8 to call. Tests: tests/test_job_runner.py (11 cases), all pass; headless MainWindow smoke test of the idle/processing toggles passes (PySide6 6.11.1).

## [2026-07-23] step | B8 end-to-end happy path
Wired the Process trigger in `ui/main_window.py`: toolbar action (Ctrl+Enter), pre-flight validation chain (video-only guard, empty mask, ffmpeg on PATH, ProPainter installation, VRAM <2560 MiB warning), output path construction ({stem}_clean.mp4 in output_dir, numeric suffix on collision), ProPainterEngine + JobWorker creation from live settings, success dialog on completion. Stage B complete — the app is a daily-usable video watermark removal tool. Verified headlessly (offscreen Qt): Process action disabled at init, empty-mask/photo guards fire, processing-state toggle enables/disables the action, and a full happy-path run (external checks mocked) constructs a JobWorker with the correct settings and a clip_clean_2.mp4 collision suffix.

## [2026-07-23] fix | fix(B6): resolve ProPainter interpreter
Manual testing B8 hit ModuleNotFoundError for torch — sys.executable pointed
at the app's venv (PySide6, no torch) instead of ProPainter's venv (torch, no
PySide6). Added resolve_python() to core/engines/propainter.py: checks
{propainter_path}/venv/bin/python and .venv variant, falls back to
sys.executable, overridable via propainter_python setting. Threaded through
job_runner → job_worker → main_window. L7 amended, L13 added.

## [2026-07-23] fix | fix(B6): pass mask as file not directory
Manual testing B8 revealed ProPainter filled the mask with black instead of
inpainting. Cause: engine passed `--mask propainter_mask/` (directory with one
file) instead of `--mask mask.png` (single file). ProPainter applied the mask
only to frame 0; remaining frames got no mask → black fill, near-instant
completion. Fixed by writing the mask as `work_dir/mask.png` and passing the
file path. Also restored the temp-dir cleanup line in job_runner.py (a debug
print had replaced it). L14 added.

## [2026-07-23] fix | fix(B5,B6): crop floor + mask as file
Manual testing B8: ProPainter produced black fill instead of inpainting.
Two causes: (1) crop_planner treated max_crop as a ceiling only — a 20×40px
watermark bbox produced a 64×64 crop, giving ProPainter no surrounding context.
Fixed by adding max_crop as a floor: `max(bbox, max_crop)`. (2) Engine passed
`--mask propainter_mask/` (directory) instead of `--mask mask.png` (file) —
already fixed in the prior commit; L14 amended to cover both. New test
test_small_mask_gets_max_crop guards the crop floor.

## [2026-07-23] note | B8 manual test passed
Full happy-path verified on the target machine (Linux Mint, RTX 3050 4GB,
ProPainter in ~/Documents/ProPainter, torch in ~/watermark-env). Drop video →
paint mask → Process → ProPainter runs ~23s on 240 frames (GPU active, progress
bar fills) → clean output in ~/Videos/watermark-studio/{stem}_clean.mp4 →
watermark removed, surrounding video untouched. Three fix commits were required
before the happy path worked: (1) fix(B6) interpreter resolution — app venv ≠
ProPainter venv (L13), (2) fix(B6) mask as file not directory (L14),
(3) fix(B5,B6) crop floor — max_crop as minimum viable crop size (L14).
Known limitation: after processing, the user must restart the app to process
another file (no re-drop or File→Open yet; planned for D14 Polish).

## [2026-07-24] step | C9 OpenCVInpaintEngine
Added `core/engines/opencv_inpaint.py`: OpenCVInpaintEngine implementing BaseEngine
via cv2.inpaint (Telea default, Navier-Stokes option). Instant CPU-only inpainting
for stills — quality fallback when iopaint/LaMa unavailable (ADR-0004, L5). CLI smoke
test (crop → engine → composite) + 9 standalone tests. No UI integration yet (C10).

## [2026-07-24] step | C10 LamaEngine + photo pipeline
Added `core/engines/lama.py` (LamaEngine via iopaint, optional dep — graceful
RuntimeError if absent, ADR-0004; RGB-in/BGR-out per L15). Added
`run_photo_pipeline()` to `core/job_runner.py`: read → crop → engine → composite
→ save (no ffmpeg). Added `select_photo_engine()` for auto-selection (LaMa if
available, OpenCV fallback). Split `ui/job_worker.py` into VideoJobWorker +
PhotoJobWorker (JobWorker kept as alias). Updated `ui/main_window.py`: removed
the video-only guard, `_on_process` now dispatches by media_type into
`_start_video_job`/`_start_photo_job`; photo output preserves the original
extension (jpg/jpeg → png). iopaint noted optional in requirements.txt. Tests:
test_lama_engine.py + test_photo_pipeline.py (64 passed, 3 skipped w/o iopaint).
Stage C complete — photos are now supported.

## [2026-07-24] fix | C10 LamaEngine — drop iopaint, direct torch.jit.load
Rewrote `core/engines/lama.py` to load `big-lama.pt` directly via
`torch.jit.load` instead of iopaint (archived Aug 2025, ~2 GB of unneeded deps).
Weights download once to `~/.cache/watermark-studio/big-lama.pt`, MD5-verified;
inference ported verbatim from iopaint's LaMa.forward (norm_img → tensor →
model(image, mask) → clip → uint8, RGB-in/BGR-out). `check_available()` now
gates on torch, not iopaint. Verified end-to-end on CPU (torch 2.7.1): red block
filled with background tone. requirements.txt, ADR-0004 (superseded detail),
L15, architecture.md updated. Tests updated (torch-gated, weights-gated to avoid
download in CI).

## [2026-07-24] note | Single venv consolidation
Consolidated from two Python environments (.venv + ~/watermark-env) into
one .venv. All deps coexist: PySide6, torch, torchvision, ProPainter deps
(av, einops, scipy, timm, etc.), LaMa (direct torch.jit.load). Deleted
~/watermark-env. Updated L13 (no longer recommends split), added L16
(ProPainter deps compatibility). propainter_python config set to empty
string (= sys.executable).

## [2026-07-24] step | D11 mask presets
Added `core/preset_manager.py`: save/load/delete mask presets as JSON+PNG in
~/.config/watermark-studio/presets/, keyed to resolution. `MaskModel.load_mask()`
makes preset application undoable. UI: Save Preset (Ctrl+S), Load Preset (Ctrl+L),
Manage Presets dialog. Tests: test_preset_manager.py (13 cases). Presets enable
one-click repeat workflow for recurring watermark positions.

## [2026-07-24] step | D12 batch queue
Added batch processing: `ui/batch_dialog.py` (BatchDialog with file list, preset
selector, per-item status table, progress bar, cancel), `ui/batch_worker.py`
(BatchWorker QThread — sequential pipeline calls with per-item signals). Menu bar
added (File → Batch Process, Ctrl+B). Extracted `build_output_path` for reuse.
Combined with D11 presets, this unlocks: add files → pick preset → Process All.

## [2026-07-25] fix | D12 per-item preset assignment
Replaced the global preset combo in BatchDialog with per-row preset combos
(QComboBox per table row, filtered to each file's resolution). Each file can
use a different preset, enabling mixed-resolution batches in a single run.
Auto-assigns the first matching preset when files are added. BatchItem now
carries its own mask; BatchWorker no longer takes a single shared mask.

## [2026-07-25] step | D13 before/after + timeline
Added `core/frame_extractor.py` for random-access video frame reading.
Timeline slider below canvas (video only): scrub frames to verify mask
coverage at any point, debounced at 80ms. Interacts with Mean Frame toggle
(mean frame overrides scrub display; untoggling restores slider position).
Compare dialog (`ui/compare_dialog.py` + `ui/compare_widget.py`): split-
slider before/after view, enabled after processing. Video compare has its
own timeline for frame-by-frame inspection. Tests: test_frame_extractor.py.

## [2026-07-25] step | D14 polish
Fixed single-file-per-session: File → Open (Ctrl+O) and drag-and-drop on the
main window (not just the DropZone) now work at any time. Guard prevents
loading during processing. Added SettingsDialog (ProPainter path, output dir,
VRAM preset, feather px, output template). File menu: Open, Batch Process,
Settings, Quit. Output naming uses a configurable template ({stem}_clean
default, supports {date} and {time}).

## [2026-07-25] decision | plan stages F–H, gate assisted masking
Recorded Stage F (F16 Document model → F17 tabs + app-level job queue → F18 in-tab result
view), Stage G (G19 ProPainter mask-input spike → G20 segment core → G21 segment UI) and
Stage H (H22 quality modes, clamped by VRAM preset). Object tracking, SAM click-to-select and
automatic overlay detection moved to Future ideas behind a dogfooding gate — research risk,
and their value depends on unmeasured real-workload data. E15 packaging deliberately deferred.
SaaS recorded as a separate repo importing core/, positioned as AI object removal.
See roadmap.md (incl. new Pace note).
