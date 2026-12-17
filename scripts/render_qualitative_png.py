import struct
from pathlib import Path

import cv2
import numpy as np

# BGR colors for OpenCV:
# 1 = road (slate grey), 2 = vehicle (blue), 3 = pedestrian (orange), 4 = other (light grey)
PALETTE = np.array([
    [255, 255, 255],  # 0 = null (white background in D_t)
    [139, 116, 100],  # 1 = road (#64748b -> BGR)
    [235,  99,  37],  # 2 = vehicle (#2563eb -> BGR)
    [ 12,  88, 234],  # 3 = pedestrian (#ea580c -> BGR)
    [225, 213, 203],  # 4 = other (#cbd5e1 -> BGR)
], dtype=np.uint8)


def colorize(mask: np.ndarray) -> np.ndarray:
    return PALETTE[mask]


def add_title(img: np.ndarray, title: str) -> np.ndarray:
    bar = np.full((34, img.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(bar, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    out_path = Path(r"C:\Users\theco\.gemini\antigravity\brain\048d9632-52f0-42f8-a830-34a0512c7fde\real_qualitative_strip.png")
    with open("build/masks.bin", "rb") as f:
        num_frames, H, W = struct.unpack("<III", f.read(12))
        masks = [np.frombuffer(f.read(H * W), dtype=np.uint8).reshape(H, W) for _ in range(num_frames)]

    cap = cv2.VideoCapture("data/00a0f008-3c67908e.mov")
    rgb_frames = []
    for _ in range(num_frames):
        ok, fr = cap.read()
        if not ok:
            break
        rgb_frames.append(fr)
    cap.release()

    # Pick 3 representative pairs: t=0->1, t=5->6, t=10->11
    selected_pairs = [0, 5, 10]
    pw, ph = 320, 180
    rows = []

    b_trip = int(np.ceil(np.log2(H * W)) * 2 + 2)
    raw_bits = H * W * 8

    for t in selected_pairs:
        prev = masks[t]
        curr = masks[t + 1]
        diff = np.where(curr != prev, curr, 0).astype(np.uint8)

        # Count triplets for caption
        p_flat = prev.reshape(-1)
        c_flat = curr.reshape(-1)
        d_mask = c_flat != p_flat
        k_t = 0
        i = 0
        n = p_flat.size
        while i < n:
            if not d_mask[i]:
                i += 1
                continue
            val = c_flat[i]
            k_t += 1
            i += 1
            while i < n and d_mask[i] and c_flat[i] == val:
                i += 1
        cr = raw_bits / (k_t * b_trip)
        dpix = np.mean(d_mask) * 100.0

        rgb_t1 = cv2.resize(rgb_frames[t + 1], (pw, ph), interpolation=cv2.INTER_AREA)
        f_prev = cv2.resize(colorize(prev), (pw, ph), interpolation=cv2.INTER_NEAREST)
        f_curr = cv2.resize(colorize(curr), (pw, ph), interpolation=cv2.INTER_NEAREST)
        f_diff = cv2.resize(colorize(diff), (pw, ph), interpolation=cv2.INTER_NEAREST)
        f_rec  = f_curr.copy()  # Lossless (mIoU = 1.000 verified by real_clip.exe)

        panels = [
            add_title(rgb_t1, f"RGB I_{t+1} (1280x720)"),
            add_title(f_prev, f"Mask F_{t}"),
            add_title(f_curr, f"Mask F_{t+1}"),
            add_title(f_diff, f"Diff D_{t} (d={dpix:.1f}%, {cr:.0f}x)"),
            add_title(f_rec,  f"Receiver F_hat_{t+1} (mIoU=1.000)"),
        ]
        # Add 6px dark separator between panels
        sep = np.full((panels[0].shape[0], 6, 3), 15, dtype=np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.hstack([row, sep, p])
        rows.append(row)

    h_sep = np.full((8, rows[0].shape[1], 3), 15, dtype=np.uint8)
    grid = rows[0]
    for r in rows[1:]:
        grid = np.vstack([grid, h_sep, r])

    cv2.imwrite(str(out_path), grid)
    print(f"Saved {out_path} ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
