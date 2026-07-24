# Architecture

## Layers

```
UI (PySide6)  →  never does heavy work; signals/slots only
  MainWindow / DropZone / PreviewCanvas+MaskCanvas / Timeline / JobQueuePanel / SettingsDialog
        │
Core (pure Python, no Qt imports — testable standalone)
  MediaProbe · MaskModel (undo stack) · CropPlanner · Compositor · JobRunner (QThread lives in ui-adjacent wrapper)
  engines/: base.py interface · ProPainterEngine · LamaEngine · OpenCVInpaintEngine (opencv_inpaint.py)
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

Same minus ffmpeg/timeline: LaMa (or OpenCV fallback) takes image+mask directly; same masked composite.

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
