import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class IDs -> Paper Eq. (1) 4-class projection:
# 1 = road (background / uncovered pixels), 2 = vehicle, 3 = pedestrian, 4 = other
VEHICLE_IDS = {1, 2, 3, 5, 6, 7}  # bicycle, car, motorcycle, bus, train, truck
PEDESTRIAN_IDS = {0}              # person


def masks_to_4class(result, height: int, width: int) -> np.ndarray:
    label_map = np.ones((height, width), dtype=np.uint8)  # default 1 = road
    if result.masks is None or result.boxes is None:
        return label_map

    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    masks = result.masks.data.cpu().numpy()  # (N, Hm, Wm)
    for idx, cls_id in enumerate(cls_ids):
        m = cv2.resize(masks[idx], (width, height), interpolation=cv2.INTER_NEAREST) > 0.5
        if cls_id in VEHICLE_IDS:
            label_map[m] = 2
        elif cls_id in PEDESTRIAN_IDS:
            label_map[m] = 3
        else:
            label_map[m] = 4
    return label_map


def main():
    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/00a0f008-3c67908e.mov")
    out_bin = Path("build/masks.bin")
    out_json = Path("build/qualitative_real.json")
    out_bin.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {video_path.name} ({orig_w}x{orig_h}, {fps:.1f} fps, {total_frames} frames)")

    # Sample up to 60 consecutive frames (or full clip if <= 60)
    max_frames = min(60, total_frames) if total_frames > 0 else 60
    model = YOLO("yolo11n-seg.pt")

    frames_rgb = []
    masks_4c = []
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, verbose=False)[0]
        m = masks_to_4class(res, frame.shape[0], frame.shape[1])
        frames_rgb.append(frame)
        masks_4c.append(m)
    cap.release()

    num_frames = len(masks_4c)
    H, W = masks_4c[0].shape
    print(f"Extracted {num_frames} semantic masks at {W}x{H}")

    # Write binary masks for C++ real_clip.exe
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<III", num_frames, H, W))
        for m in masks_4c:
            f.write(m.tobytes())

    # Export 12 consecutive pairs at compact 160x90 preview resolution for the inline UI widget
    import base64
    pw, ph = 160, 90
    preview_count = min(13, num_frames)
    preview_frames = []
    for i in range(preview_count):
        thumb = cv2.resize(frames_rgb[i], (pw, ph), interpolation=cv2.INTER_AREA)
        _, jpg = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
        m_small = cv2.resize(masks_4c[i], (pw, ph), interpolation=cv2.INTER_NEAREST)
        preview_frames.append({
            "rgb_b64": b64,
            "mask": m_small.flatten().tolist(),
            "full_mask_shape": [H, W],
        })

    # Compute exact CARLE stats on the full-resolution masks for the first 12 pairs
    b_trip = int(np.ceil(np.log2(H * W)) * 2 + 2)
    raw_bits = H * W * 8
    pairs_stats = []
    for t in range(preview_count - 1):
        prev = masks_4c[t].reshape(-1)
        curr = masks_4c[t + 1].reshape(-1)
        diff_mask = curr != prev
        changed = int(np.sum(diff_mask))
        # Count runs in C++ style
        k_t = 0
        i = 0
        n = prev.size
        while i < n:
            if not diff_mask[i]:
                i += 1
                continue
            val = curr[i]
            k_t += 1
            i += 1
            while i < n and diff_mask[i] and curr[i] == val:
                i += 1
        carle_bits = k_t * b_trip
        pairs_stats.append({
            "t": t,
            "k_t": k_t,
            "delta_pix_pct": (changed / n) * 100.0,
            "carle_kb": carle_bits / 1024.0,
            "cr": (raw_bits / carle_bits) if carle_bits > 0 else float("inf"),
        })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "video": video_path.name,
            "full_w": W,
            "full_h": H,
            "preview_w": pw,
            "preview_h": ph,
            "frames": preview_frames,
            "pairs_stats": pairs_stats,
        }, f)
    print(f"Wrote {out_bin} and {out_json}")


if __name__ == "__main__":
    main()
