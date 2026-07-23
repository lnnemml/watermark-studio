# Learnings

Hard-won lessons from the CLI prototyping phase (2026-07-13). Read before touching the core pipeline. Each entry: problem → cause → rule.

## Pipeline / quality

**L1. Per-frame inpainting smears moving objects.**
Classical inpainting fills from same-frame neighbors; when a hand crosses the masked zone it blends hand+background into mush. Rule: temporal methods (ProPainter) for anything that moves through the mask; classical inpaint acceptable only for tiny masks.

**L2. A "clean reference frame" does not exist for watermarks.**
Reference-plate patching failed because the watermark is present in *every* frame — every candidate patch already contains it. Rule: never build background plates from raw frames for the watermarked region itself.

**L3. Mean-frame is the best mask canvas.**
Averaging ~120 frames blurs out motion and leaves the static watermark crisp. Used for preview + masking. (Brightness-threshold auto-detection over it still failed — see ADR-0005.)

**L4. Composite back only masked pixels.**
Overlaying the whole processed crop shifted colors on surrounding areas (laptop lid visibly changed tone). Rule: feathered mask-only blend (~12px feather); everything outside the mask stays byte-original. See ADR-0003.

**L5. Undermasking leaves ghosts.**
Semi-transparent glow extends beyond the visible glyph. A mask that hugs the sparkle leaves a halo trace. Rule: mask with margin — ProPainter tolerates generous masks (fills from other frames), classical inpaint does not.

## GPU / environment

**L6. 4GB VRAM works only with discipline.**
RTX 3050 Laptop OOM'd at defaults. Working recipe: crop pipeline (never full-frame), fp16, subvideo_length 30, neighbor_length 8, ref_stride 15, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Desktop+browser consumed ~400MB VRAM — preflight check and "close the browser" guidance are features.

**L7. The venv/system-python split bites via subprocess.**
ProPainter deps lived in the venv; the script was launched with system python3 → ModuleNotFoundError deep in the child process. Rule: launch children with `sys.executable` **unless** the child has its own environment (e.g. ProPainter's venv with torch) — in that case, resolve the child's interpreter via auto-detection or a config setting (see L13). Always surface the interpreter path in error messages.

**L8. Ubuntu 24 pip is externally managed.**
Either venv or `--break-system-packages`. The app must not assume global pip works.

## UI

**L9. OpenCV mouse callbacks lose BUTTONUP events.**
Caused "ghost erasing" (stuck erase mode) in the CLI editor. Rule: derive press state from live `flags` on every event, never from stored down/up booleans. Qt is more reliable but keep the same defensive principle.

**L10. Fast strokes need line-connected segments.**
Circle-per-event leaves gaps; draw thick line segments between consecutive points (round cap).

**L11. Keyboard layout breaks single-key bindings.**
`-` may not arrive under UA layout. Rule: every hotkey has an alternative (`-`/`[`), and mouse-reachable UI for everything.

**L12. Navigate-first tool modes beat LMB/RMB split.**
The CLI prototype used LMB=paint, RMB=erase because OpenCV callbacks offered no other option. In the desktop app this led to accidental painting when the user just wanted to move around. Tool modes (Navigate as default, explicit Paint/Erase activation) match user expectations from Photoshop/GIMP and prevent unwanted strokes.

## GPU / environment (continued)

**L13. App venv ≠ ProPainter venv.**
The desktop app needs PySide6 + opencv; ProPainter needs torch + torchvision. These don't belong in the same venv (conflicting deps, heavy install). L7's `sys.executable` assumed a single environment. Rule: resolve ProPainter's interpreter separately — auto-detect `{propainter_path}/venv/bin/python`, fall back to `sys.executable`, allow explicit override in settings.

**L14. Pass mask as a file to ProPainter, not a directory.**
ProPainter's `--mask` accepts both a single PNG (same mask for every frame) and a directory (one mask per frame). The engine originally passed a directory with a single `00000.png` inside — ProPainter applied it to frame 0 only and left the rest unmasked, producing black fill and near-instant "processing". The prototype always used a single file. Rule: `--mask mask.png` for whole-video masks; a directory is only needed for per-frame masks (future timeline feature).
