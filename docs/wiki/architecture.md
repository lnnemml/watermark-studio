# Architecture

## Layers

```
UI (PySide6)  →  never does heavy work; signals/slots only
  MainWindow (menu bar: File → Batch Process) / DropZone / PreviewCanvas+MaskCanvas / BatchDialog+BatchWorker / Timeline / SettingsDialog
        │
Core (pure Python, no Qt imports — testable standalone)
  MediaProbe · MaskModel (undo stack) · CropPlanner · Compositor · PresetManager (mask presets) · JobRunner (QThread lives in ui-adjacent wrapper)
  engines/: base.py interface · ProPainterEngine (propainter.py) · LamaEngine (lama.py, direct torch.jit) · OpenCVInpaintEngine (opencv_inpaint.py)
```

Engine interface: `process(media_path, mask, options, progress_cb, cancel_event) -> result_path`.

## Video pipeline (from prototype, proven)

1. MediaProbe → resolution/fps/frames
2. Mean-frame preview (moving content blurs, static watermark stays sharp — best canvas for masking)
3. User paints mask (or applies preset)
4. CropPlanner: minimal square around mask, divisible by 16, clamped to frame (~320px typical)
5. ffmpeg crop (CRF 10, no audio) → temp
6. ProPainterEngine on the crop (subprocess, env `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
7. Compositor: paste back **only masked pixels**, feathered alpha (~12px); everything else stays byte-original
8. ffmpeg mux original audio → output folder

## Photo pipeline

Same shape as video minus ffmpeg, audio, and the frame loop (`core.job_runner.run_photo_pipeline`):

1. MediaProbe → resolution (photos have no fps/mean-frame; preview is the image itself)
2. User paints mask (or applies preset)
3. CropPlanner: minimal square around mask, divisible by 16, clamped (same planner as video; `max_crop` 320)
4. Engine on the crop — auto-selected by `select_photo_engine()`: **LaMa** (`big-lama.pt` loaded directly with `torch.jit.load`) if torch is available, else **OpenCV** fallback (ADR-0004). No VRAM preflight (OpenCV is CPU; LaMa self-manages GPU).
5. Compositor: paste back **only masked pixels**, feathered alpha (~12px); everything else stays byte-original (ADR-0003)
6. Write to output folder — original extension preserved, except jpg/jpeg → png (avoid a second lossy round-trip)

torch is an optional dependency (not in `requirements.txt`); absent it, `LamaEngine.check_available()` returns False and auto-selection degrades to OpenCV. LaMa's weights download once to `~/.cache/watermark-studio/big-lama.pt` (MD5-verified) — loaded directly with `torch.jit.load`, no vendored model. Everything runs in one venv (PySide6, torch, opencv, ProPainter deps — L13).

## VRAM presets

| Preset | subvideo_length | fp16 | neighbor_length | ref_stride | max crop |
|---|---|---|---|---|---|
| 4GB safe (default) | 30 | on | 8 | 15 | 320 |
| 8GB+ | 80 | on | 10 | 10 | 512 |
| CPU only | 30 | off | 8 | 15 | 320 |

Preflight: query `nvidia-smi --query-gpu=memory.free`; warn below 2.5 GB free (desktop/browser eat VRAM — observed in prototyping).

## Key paths
- ProPainter repo path: user setting (default `~/Documents/ProPainter`), invoked via subprocess with the app's Python.
- Temp workdir: managed, cleaned on finish/cancel/error.
- Output folder: user setting, persisted.
- Mask presets dir: user setting (default `~/.config/watermark-studio/presets`), each preset a `{slug}.json` (name/width/height/created) + `{slug}.png` (full-res grayscale mask). Resolution-keyed: only presets matching the loaded media's `(width, height)` are offered on load. The repo's `presets/` folder is reserved for future bundled examples, not user presets.
