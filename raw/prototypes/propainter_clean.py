#!/usr/bin/env python3
"""
propainter_clean.py — High-quality watermark removal using ProPainter
(deep video inpainting) on a small crop around the watermark.

Pipeline:
  1. Select region around watermark (two clicks)
  2. Crop a square patch around it with ffmpeg (full quality preserved)
  3. PAINT the mask manually in a zoomed editor (auto-suggestion optional)
  4. Run ProPainter on the small crop (fits easily in 4GB VRAM)
  5. Composite the inpainted crop back onto the original + original audio

Prerequisites:
  git clone https://github.com/sczhou/ProPainter.git
  # torch with CUDA + ProPainter requirements

Usage:
  python propainter_clean.py video_1.mp4 --propainter ~/Documents/ProPainter
"""

import cv2
import numpy as np
import argparse
import subprocess
import shutil
import sys
import os
import glob
import tempfile
from pathlib import Path

# ── two-click region selection ──
click_points = []
selection_done = False


def mouse_callback(event, x, y, flags, param):
    global click_points, selection_done
    if event == cv2.EVENT_LBUTTONDOWN:
        click_points.append((x, y))
        if len(click_points) == 2:
            selection_done = True


def interactive_select(frame: np.ndarray) -> tuple:
    global click_points, selection_done
    click_points = []
    selection_done = False

    max_disp = 900
    h, w = frame.shape[:2]
    scale = min(max_disp / h, max_disp / w, 1.0)
    display = cv2.resize(frame, (int(w * scale), int(h * scale)))

    win = "Click TOP-LEFT then BOTTOM-RIGHT around watermark | Q = quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, mouse_callback)

    while not selection_done:
        show = display.copy()
        msg = ("Now click BOTTOM-RIGHT corner" if len(click_points) == 1
               else "Click TOP-LEFT corner (rough box around sparkle)")
        if click_points:
            cv2.circle(show, click_points[0], 5, (0, 255, 0), -1)
        cv2.putText(show, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.imshow(win, show)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            sys.exit(0)

    p1, p2 = click_points
    cv2.destroyAllWindows()

    x1 = int(min(p1[0], p2[0]) / scale)
    y1 = int(min(p1[1], p2[1]) / scale)
    x2 = int(max(p1[0], p2[0]) / scale)
    y2 = int(max(p1[1], p2[1]) / scale)
    return (x1, y1, x2 - x1, y2 - y1)


# ── mask paint editor ──
paint_state = {
    "mask": None, "zoom": 1, "brush": 12,
    "last_pos": (0, 0), "prev_paint": None,
}


def _stroke(mask, p_from, p_to, brush, value):
    """Draw a thick line segment so fast mouse moves leave no gaps."""
    if p_from is None:
        p_from = p_to
    cv2.line(mask, p_from, p_to, value, brush * 2)
    cv2.circle(mask, p_to, brush, value, -1)


def paint_callback(event, x, y, flags, param):
    """
    Uses live button state from `flags` on every event — immune to
    lost BUTTONUP events (the cause of 'ghost erasing' bugs).
    """
    s = paint_state
    ox, oy = int(x / s["zoom"]), int(y / s["zoom"])
    s["last_pos"] = (ox, oy)

    lmb = (event == cv2.EVENT_LBUTTONDOWN) or \
          (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON)
    rmb = (event == cv2.EVENT_RBUTTONDOWN) or \
          (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_RBUTTON)

    if lmb:
        _stroke(s["mask"], s["prev_paint"], (ox, oy), s["brush"], 255)
        s["prev_paint"] = (ox, oy)
    elif rmb:
        _stroke(s["mask"], s["prev_paint"], (ox, oy), s["brush"], 0)
        s["prev_paint"] = (ox, oy)
    else:
        s["prev_paint"] = None


def paint_mask_editor(mean_crop: np.ndarray,
                      init_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Manual mask painting over the (zoomed) averaged crop.
      LMB drag  = paint mask (red)
      RMB drag  = erase
      + / -     = brush size
      r         = clear all
      Enter / Space = confirm
      q         = quit
    """
    s = paint_state
    h, w = mean_crop.shape[:2]
    zoom = max(1, min(3, 800 // max(h, w)))
    s["zoom"] = zoom
    s["mask"] = (init_mask.copy() if init_mask is not None
                 else np.zeros((h, w), dtype=np.uint8))
    s["last_pos"] = (w // 2, h // 2)
    s["prev_paint"] = None

    base = cv2.resize(mean_crop, (w * zoom, h * zoom),
                      interpolation=cv2.INTER_NEAREST)

    win = "Paint mask: LMB=paint RMB=erase +/-=brush r=reset Enter=OK q=quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, paint_callback)

    print("\n── Mask editor ──")
    print("  LMB drag  — paint (cover the whole sparkle + glow)")
    print("  RMB drag  — erase")
    print("  + / - (or ] / [) — brush size")
    print("  r         — clear")
    print("  Enter     — confirm and start\n")

    while True:
        mask_big = cv2.resize(s["mask"], (w * zoom, h * zoom),
                              interpolation=cv2.INTER_NEAREST)
        show = base.copy()
        red = show.copy()
        red[mask_big > 0] = [0, 0, 255]
        show = cv2.addWeighted(show, 0.45, red, 0.55, 0)

        # brush cursor preview
        lx, ly = s["last_pos"]
        cv2.circle(show, (lx * zoom, ly * zoom),
                   s["brush"] * zoom, (0, 255, 255), 1)
        cv2.putText(show, f"brush: {s['brush']}px", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow(win, show)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):        # Enter / Space
            break
        elif key == ord('q'):
            cv2.destroyAllWindows()
            sys.exit(0)
        elif key == ord('r'):
            s["mask"][:] = 0
        elif key in (ord('+'), ord('='), ord(']')):
            s["brush"] = min(60, s["brush"] + 2)
        elif key in (ord('-'), ord('_'), ord('[')):
            s["brush"] = max(1, s["brush"] - 2)

    cv2.destroyAllWindows()

    if int(np.count_nonzero(s["mask"])) == 0:
        print("Empty mask — nothing to remove. Exiting.")
        sys.exit(1)

    print(f"Mask painted: {int(np.count_nonzero(s['mask']))} px")
    return s["mask"]


def compute_crop_box(x, y, w, h, fw, fh, crop_size=320):
    crop_size = min(crop_size, fw, fh)
    crop_size -= crop_size % 16
    cx, cy = x + w // 2, y + h // 2
    cx1 = max(0, min(cx - crop_size // 2, fw - crop_size))
    cy1 = max(0, min(cy - crop_size // 2, fh - crop_size))
    return int(cx1), int(cy1), crop_size, crop_size


def ffmpeg_crop(input_path, out_path, cx, cy, cw, ch):
    cmd = ["ffmpeg", "-y", "-i", input_path,
           "-vf", f"crop={cw}:{ch}:{cx}:{cy}",
           "-c:v", "libx264", "-crf", "10", "-preset", "fast",
           "-an", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ffmpeg crop failed:")
        print(r.stderr[-500:])
        sys.exit(1)


def compute_mean_frame(path, max_samples=120):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_samples)
    acc, count = None, 0
    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        f = frame.astype(np.float64)
        acc = f if acc is None else acc + f
        count += 1
    cap.release()
    if acc is None:
        sys.exit("Error: cannot read cropped video.")
    return (acc / count).astype(np.uint8)


def run_propainter(propainter_dir, video_path, mask_path, out_dir,
                   fp16=True, subvideo_length=30, mask_dilation=4,
                   neighbor_length=8, ref_stride=15):
    script = os.path.join(propainter_dir, "inference_propainter.py")
    if not os.path.isfile(script):
        sys.exit(f"Error: {script} not found. Check --propainter path.")

    cmd = [sys.executable, script,
           "--video", video_path,
           "--mask", mask_path,
           "--output", out_dir,
           "--mask_dilation", str(mask_dilation),
           "--neighbor_length", str(neighbor_length),
           "--ref_stride", str(ref_stride),
           "--subvideo_length", str(subvideo_length)]
    if fp16:
        cmd.append("--fp16")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    print("\nRunning ProPainter (first run downloads weights ~500MB)...")
    r = subprocess.run(cmd, cwd=propainter_dir, env=env)
    if r.returncode != 0:
        sys.exit("ProPainter failed — see output above.")

    candidates = glob.glob(os.path.join(out_dir, "**", "*inpaint*.mp4"),
                           recursive=True)
    if not candidates:
        candidates = [c for c in glob.glob(
            os.path.join(out_dir, "**", "*.mp4"), recursive=True)
            if "mask" not in c.lower()]
    if not candidates:
        sys.exit("Error: cannot find ProPainter output video.")
    return max(candidates, key=os.path.getmtime)


def composite_back(original, inpainted_crop, cx, cy, output,
                   mask_png=None, feather_px=12):
    """
    Composite only the MASKED pixels from the inpainted crop back onto the
    original video. Everything outside the feathered mask stays 100% original
    — no color shift on surrounding areas like the laptop lid.
    """
    cap_orig = cv2.VideoCapture(original)
    cap_crop = cv2.VideoCapture(inpainted_crop)

    fps = cap_orig.get(cv2.CAP_PROP_FPS)
    fw = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT))

    cw = int(cap_crop.get(cv2.CAP_PROP_FRAME_WIDTH))
    ch = int(cap_crop.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Build feathered alpha from the mask
    if mask_png and os.path.isfile(mask_png):
        raw_mask = cv2.imread(mask_png, cv2.IMREAD_GRAYSCALE)
        if raw_mask.shape[:2] != (ch, cw):
            raw_mask = cv2.resize(raw_mask, (cw, ch))
    else:
        raw_mask = np.ones((ch, cw), dtype=np.uint8) * 255

    # Dilate a bit then gaussian blur for soft feathered edge
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (feather_px * 2 + 1, feather_px * 2 + 1))
    dilated = cv2.dilate(raw_mask, kern, iterations=1)
    ksize = feather_px * 4 + 1
    if ksize % 2 == 0:
        ksize += 1
    alpha = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0,
                             (ksize, ksize), 0)
    alpha3 = alpha[:, :, np.newaxis]  # (ch, cw, 1)

    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (fw, fh))

    print(f"Compositing (mask-only blend, feather={feather_px}px)...")
    n = 0
    while True:
        ret1, orig_frame = cap_orig.read()
        ret2, crop_frame = cap_crop.read()
        if not ret1 or not ret2:
            break

        # Blend only within the crop region, only where mask is active
        roi = orig_frame[cy:cy+ch, cx:cx+cw].astype(np.float32)
        inp = crop_frame.astype(np.float32)
        blended = inp * alpha3 + roi * (1 - alpha3)
        orig_frame[cy:cy+ch, cx:cx+cw] = blended.astype(np.uint8)

        writer.write(orig_frame)
        n += 1
        if n % 30 == 0 or n == total:
            pct = n / max(total, 1) * 100
            print(f"\r  Compositing: {n}/{total} ({pct:.0f}%)",
                  end="", flush=True)

    print()
    cap_orig.release()
    cap_crop.release()
    writer.release()

    # Mux audio from original
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        final_cmd = [ffmpeg, "-y",
                     "-i", tmp_video, "-i", original,
                     "-c:v", "copy", "-c:a", "aac",
                     "-map", "0:v:0", "-map", "1:a:0?",
                     "-shortest", output]
        subprocess.run(final_cmd, capture_output=True, text=True)
    if not os.path.exists(output):
        shutil.move(tmp_video, output)
    else:
        try:
            os.unlink(tmp_video)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--propainter", required=True)
    parser.add_argument("-o", "--output")
    parser.add_argument("-r", "--region", nargs=4, type=int,
                        metavar=("X", "Y", "W", "H"))
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--subvideo-length", type=int, default=30,
                        help="Frames per GPU chunk (lower = less VRAM)")
    parser.add_argument("--neighbor-length", type=int, default=8)
    parser.add_argument("--ref-stride", type=int, default=15)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"Error: '{args.input}' not found.")
    if not shutil.which("ffmpeg"):
        sys.exit("Error: ffmpeg is required.")

    propainter_dir = os.path.expanduser(args.propainter)
    p = Path(args.input)
    out_path = args.output or str(p.with_name(f"{p.stem}_propainter{p.suffix}"))

    cap = cv2.VideoCapture(args.input)
    ret, first_frame = cap.read()
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not ret:
        sys.exit("Error: cannot read video.")

    if args.region:
        x, y, w, h = args.region
    else:
        x, y, w, h = interactive_select(first_frame)
    print(f"Watermark region: ({x},{y}) {w}×{h}")

    cx, cy, cw, ch = compute_crop_box(x, y, w, h, fw, fh, args.crop_size)
    print(f"Crop box: ({cx},{cy}) {cw}×{ch}")

    workdir = tempfile.mkdtemp(prefix="propainter_")
    crop_video = os.path.join(workdir, "crop.mp4")
    mask_png = os.path.join(workdir, "mask.png")
    results_dir = os.path.join(workdir, "results")

    print("Cropping...")
    ffmpeg_crop(args.input, crop_video, cx, cy, cw, ch)

    print("Averaging crop frames...")
    mean_crop = compute_mean_frame(crop_video)

    mask = paint_mask_editor(mean_crop, None)
    cv2.imwrite(mask_png, mask)

    inpainted = run_propainter(propainter_dir, crop_video, mask_png,
                               results_dir,
                               fp16=not args.no_fp16,
                               subvideo_length=args.subvideo_length,
                               neighbor_length=args.neighbor_length,
                               ref_stride=args.ref_stride)
    print(f"ProPainter output: {inpainted}")

    print("Compositing back onto original...")
    composite_back(args.input, inpainted, cx, cy, out_path,
                   mask_png=mask_png)

    shutil.rmtree(workdir, ignore_errors=True)
    print(f"\nDone! Saved: {out_path}")


if __name__ == "__main__":
    main()
