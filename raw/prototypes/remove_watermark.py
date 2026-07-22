#!/usr/bin/env python3
"""
remove_watermark.py — Remove a static semi-transparent watermark (e.g. the
Gemini sparkle) from video, with temporal-aware processing.

Pipeline:
  1. Select a rough region around the watermark (two clicks)
  2. Frames are averaged -> static watermark stands out -> tight mask built
     around just the sparkle glyph
  3. A stable BACKGROUND PLATE is computed once: the cleanest unoccluded
     frames are averaged and inpainted a single time
  4. Per frame, the script decides:
       - region unoccluded (background visible) -> paste the identical
         plate pixels => perfectly stable, zero flicker
       - region occluded (hand/object passing)  -> per-frame inpainting
         from immediate surroundings
     Transitions are alpha-blended over a few frames to avoid popping.

Usage:
  python remove_watermark.py input.mp4
  python remove_watermark.py input.mp4 --thresh 25 --dilate 4
"""

import cv2
import numpy as np
import argparse
import subprocess
import shutil
import sys
import os
import tempfile
from pathlib import Path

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


def compute_mean_frame(input_path: str, max_samples: int = 120) -> np.ndarray:
    cap = cv2.VideoCapture(input_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_samples)

    acc, count = None, 0
    print(f"Averaging ~{min(max_samples, total)} frames to isolate watermark...")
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
        print("Error: could not read frames.")
        sys.exit(1)
    return (acc / count).astype(np.uint8)


def build_tight_mask(mean_frame: np.ndarray,
                     x: int, y: int, w: int, h: int,
                     thresh_offset: int = 35,
                     dilate_px: int = 3) -> np.ndarray:
    fh, fw = mean_frame.shape[:2]
    roi = mean_frame[y:y+h, x:x+w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    med = float(np.median(gray))
    thr = min(250.0, med + thresh_offset)
    _, roi_mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)

    if int(np.count_nonzero(roi_mask)) < 15:
        print("  (few pixels above threshold — falling back to Otsu)")
        _, roi_mask = cv2.threshold(gray, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(roi_mask)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        roi_mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (dilate_px * 2 + 1, dilate_px * 2 + 1))
    roi_mask = cv2.dilate(roi_mask, kernel, iterations=1)

    mask = np.zeros((fh, fw), dtype=np.uint8)
    mask[y:y+h, x:x+w] = roi_mask
    print(f"Tight mask: {int(np.count_nonzero(mask))} px to fix per frame")
    return mask


def get_ring(mask_roi: np.ndarray, ring_px: int = 12) -> np.ndarray:
    """Ring of pixels AROUND the mask (context zone, never watermarked)."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (ring_px * 2 + 1, ring_px * 2 + 1))
    dilated = cv2.dilate(mask_roi, kernel, iterations=1)
    ring = cv2.subtract(dilated, mask_roi)
    return ring


def build_background_plate(input_path: str,
                           x: int, y: int, w: int, h: int,
                           mask: np.ndarray,
                           max_samples: int = 120,
                           keep_fraction: float = 0.3) -> tuple:
    """
    Find the most 'typical' (unoccluded) frames via ring-pixel similarity to
    the temporal median, average them, inpaint ONCE -> stable plate.
    Returns (plate_roi, ring_reference, ring_indices).
    """
    cap = cv2.VideoCapture(input_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_samples)

    mask_roi = mask[y:y+h, x:x+w]
    ring = get_ring(mask_roi)
    ring_idx = ring > 0

    rois, ring_vecs = [], []
    print("Building stable background plate...")
    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        roi = frame[y:y+h, x:x+w]
        rois.append(roi.astype(np.float32))
        ring_vecs.append(roi[ring_idx].astype(np.float32))
    cap.release()

    if not rois:
        print("Error: no frames read.")
        sys.exit(1)

    # Temporal median of ring pixels = the dominant (background) appearance
    ring_stack = np.stack(ring_vecs)              # (N, P, 3)
    ring_median = np.median(ring_stack, axis=0)   # (P, 3)

    # Distance of each frame's ring to the median
    dists = np.array([float(np.mean(np.abs(v - ring_median)))
                      for v in ring_vecs])

    # Keep the closest fraction (definitely-unoccluded frames), average them
    keep_n = max(3, int(len(rois) * keep_fraction))
    best = np.argsort(dists)[:keep_n]
    plate = np.mean([rois[i] for i in best], axis=0).astype(np.uint8)

    # Single high-quality inpaint on the plate
    plate = cv2.inpaint(plate, mask_roi, 5, cv2.INPAINT_NS)

    # Occlusion threshold: robust stat of unoccluded distances
    occl_thresh = float(np.percentile(dists[best], 95)) * 1.8 + 4.0
    print(f"Plate ready (from {keep_n} clean frames, "
          f"occlusion threshold={occl_thresh:.1f})")

    return plate, ring_median, ring_idx, occl_thresh


def preview_mask(frame: np.ndarray, mask: np.ndarray,
                 x: int, y: int, w: int, h: int) -> None:
    pad = 40
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(fw, x + w + pad), min(fh, y + h + pad)
    crop = frame[y1:y2, x1:x2].copy()
    crop[mask[y1:y2, x1:x2] > 0] = [0, 0, 255]
    crop = cv2.resize(crop, None, fx=4, fy=4,
                      interpolation=cv2.INTER_NEAREST)
    cv2.imshow("Detected watermark (red) — any key: start | Q: quit", crop)
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()
    if key == ord('q'):
        sys.exit(0)


def process_video(input_path: str, output_path: str,
                  x: int, y: int, w: int, h: int,
                  mask: np.ndarray,
                  plate: np.ndarray,
                  ring_median: np.ndarray,
                  ring_idx: np.ndarray,
                  occl_thresh: float,
                  blend_frames: int = 4) -> None:
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (fw, fh))

    mask_roi = mask[y:y+h, x:x+w]
    mask_bool = mask_roi > 0

    # Feathered alpha for plate paste (soft 2px edge)
    alpha = cv2.GaussianBlur(mask_roi.astype(np.float32) / 255.0, (5, 5), 0)
    alpha3 = alpha[:, :, np.newaxis]
    plate_f = plate.astype(np.float32)

    print(f"\nProcessing {total} frames ({fw}×{fh} @ {fps:.1f} fps)")
    print("Mode per frame: plate paste (stable) / inpaint (occluded)\n")

    # occlusion smoothing: 0.0 = background, 1.0 = occluded
    occl_state = 0.0
    occl_step = 1.0 / max(1, blend_frames)
    stats = {"plate": 0, "inpaint": 0, "blend": 0}

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi = frame[y:y+h, x:x+w]
        ring_now = roi[ring_idx].astype(np.float32)
        dist = float(np.mean(np.abs(ring_now - ring_median)))
        occluded_now = dist > occl_thresh

        # Smooth the mode transition over a few frames
        target = 1.0 if occluded_now else 0.0
        if occl_state < target:
            occl_state = min(1.0, occl_state + occl_step)
        elif occl_state > target:
            occl_state = max(0.0, occl_state - occl_step)

        # Plate result (stable pixels)
        roi_f = roi.astype(np.float32)
        plate_result = plate_f * alpha3 + roi_f * (1 - alpha3)

        if occl_state <= 0.0:
            out_roi = plate_result
            stats["plate"] += 1
        else:
            inp = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
            inpaint_result = inp[y:y+h, x:x+w].astype(np.float32)
            if occl_state >= 1.0:
                out_roi = inpaint_result
                stats["inpaint"] += 1
            else:
                out_roi = (inpaint_result * occl_state
                           + plate_result * (1 - occl_state))
                stats["blend"] += 1

        frame[y:y+h, x:x+w] = out_roi.astype(np.uint8)
        writer.write(frame)

        frame_num += 1
        if frame_num % 30 == 0 or frame_num == total:
            pct = frame_num / total * 100
            filled = int(30 * frame_num / total)
            bar = "█" * filled + "░" * (30 - filled)
            print(f"\r  [{bar}] {frame_num}/{total} ({pct:.0f}%)",
                  end="", flush=True)

    print()
    print(f"  Frames: {stats['plate']} stable plate, "
          f"{stats['inpaint']} inpainted, {stats['blend']} blended")
    cap.release()
    writer.release()
    mux_audio(input_path, tmp_video, output_path)
    try:
        os.unlink(tmp_video)
    except OSError:
        pass


def mux_audio(original: str, video_only: str, output: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.move(video_only, output)
        return
    print("Muxing audio...")
    cmd = [ffmpeg, "-y", "-i", video_only, "-i", original,
           "-c:v", "copy", "-c:a", "aac",
           "-map", "0:v:0", "-map", "1:a:0?", "-shortest", output]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and not os.path.exists(output):
        shutil.move(video_only, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("-o", "--output")
    parser.add_argument("-r", "--region", nargs=4, type=int,
                        metavar=("X", "Y", "W", "H"))
    parser.add_argument("--thresh", type=int, default=35)
    parser.add_argument("--dilate", type=int, default=3)
    parser.add_argument("--blend-frames", type=int, default=4,
                        help="Transition smoothing length (default 4)")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: '{args.input}' not found.")
        sys.exit(1)

    p = Path(args.input)
    out_path = args.output or str(p.with_name(f"{p.stem}_clean{p.suffix}"))

    cap = cv2.VideoCapture(args.input)
    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        sys.exit("Error: cannot read video.")

    if args.region:
        x, y, w, h = args.region
    else:
        x, y, w, h = interactive_select(first_frame)
    print(f"ROI: ({x},{y}) {w}×{h}")

    mean_frame = compute_mean_frame(args.input)
    mask = build_tight_mask(mean_frame, x, y, w, h,
                            args.thresh, args.dilate)

    if not args.no_preview:
        preview_mask(mean_frame, mask, x, y, w, h)

    plate, ring_median, ring_idx, occl_thresh = build_background_plate(
        args.input, x, y, w, h, mask)

    process_video(args.input, out_path, x, y, w, h, mask,
                  plate, ring_median, ring_idx, occl_thresh,
                  args.blend_frames)
    print(f"\nDone! Saved: {out_path}")


if __name__ == "__main__":
    main()
