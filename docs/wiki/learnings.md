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

**L13. One venv for everything works — separate envs were premature.**
Originally split into app venv (PySide6) and watermark-env (torch + ProPainter deps) assuming they'd conflict. They don't — PySide6, torch, torchvision, and all ProPainter deps (av, einops, scipy, scikit-image, timm, etc.) coexist fine in one venv. Rule: start with one venv; split only if you hit an actual conflict, not a hypothetical one. Empty `propainter_python` config = use `sys.executable` = the app's own interpreter.

**L14. max_crop is a floor AND a ceiling; mask is a file not a directory.**
Two bugs from porting the prototype, both producing black fill instead of inpainting. (a) `crop_planner` treated `max_crop` as a ceiling only — a 40px watermark produced a 64px crop, giving ProPainter no context to reconstruct the background. The prototype uses 320 as a fixed starting point. Rule: `crop_size = max(bbox, max_crop)` then cap at `max_crop`. (b) The engine passed `--mask propainter_mask/` (directory with one `00000.png`). ProPainter interprets a directory as per-frame masks; with one file for a whole video, only frame 0 got a mask. Rule: `--mask mask.png` for whole-video masks; per-frame directories are only for the future timeline feature.

**L15. LaMa is a JIT model — load directly, skip iopaint.**
iopaint (archived Aug 2025) drags in ~2 GB of unneeded dependencies (gradio, fastapi, diffusers, Stable Diffusion) just to run one `torch.jit` model. The actual LaMa inference is: `norm_img` (HWC uint8 → CHW float32 [0..1]) → torch tensor → `model(image, mask)` → clip → uint8. The **input image is RGB** `(H,W,3)`, the mask is binarized `(mask > 0)`, and the **returned image is BGR** — so convert BGR→RGB in, write straight out. Rule: download `big-lama.pt` once, load with `torch.jit.load`, run inference directly. No iopaint needed. Model cached in `~/.cache/watermark-studio/big-lama.pt` (MD5-verified on download). torch is imported lazily in `process()`/`check_available()`, so importing the module works without torch and a missing torch degrades to the OpenCV fallback (ADR-0004).

**L16. ProPainter deps are lightweight — no conflicts with the app stack.**
ProPainter's requirements (av, addict, einops, future, scipy, matplotlib, scikit-image, imageio-ffmpeg, pyyaml, requests, timm, yapf) all install cleanly alongside PySide6 and torch. The only opencv conflict to watch: ProPainter wants `opencv-python`, app uses `opencv-python-headless`. Stick with headless — it provides the same cv2 module without X11/GTK deps.
