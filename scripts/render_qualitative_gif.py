import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# BGR colors for OpenCV:
# 0 = null (white), 1 = road (slate), 2 = vehicle (blue), 3 = pedestrian (orange), 4 = other (light grey)
PALETTE = np.array([
    [255, 255, 255],
    [139, 116, 100],
    [235,  99,  37],
    [ 12,  88, 234],
    [225, 213, 203],
], dtype=np.uint8)


def add_title(img: np.ndarray, title: str) -> np.ndarray:
    bar = np.full((28, img.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(bar, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    out_gif = Path(r"C:\Users\theco\.gemini\antigravity\brain\048d9632-52f0-42f8-a830-34a0512c7fde\real_qualitative.gif")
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

    pw, ph = 256, 144
    b_trip = int(np.ceil(np.log2(H * W)) * 2 + 2)
    raw_bits = H * W * 8

    pil_frames = []
    for t in range(len(masks) - 1):
        prev = masks[t]
        curr = masks[t + 1]
        diff = np.where(curr != prev, curr, 0).astype(np.uint8)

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
        cr = (raw_bits / (k_t * b_trip)) if k_t > 0 else 999.9
        dpix = np.mean(d_mask) * 100.0

        rgb_t1 = cv2.resize(rgb_frames[t + 1], (pw, ph), interpolation=cv2.INTER_AREA)
        f_prev = cv2.resize(PALETTE[prev], (pw, ph), interpolation=cv2.INTER_NEAREST)
        f_curr = cv2.resize(PALETTE[curr], (pw, ph), interpolation=cv2.INTER_NEAREST)
        f_diff = cv2.resize(PALETTE[diff], (pw, ph), interpolation=cv2.INTER_NEAREST)
        f_rec  = f_curr.copy()

        panels = [
            add_title(rgb_t1, f"RGB I_{t+1}"),
            add_title(f_prev, f"Mask F_{t}"),
            add_title(f_curr, f"Mask F_{t+1}"),
            add_title(f_diff, f"Diff D_{t} ({dpix:.1f}%, {cr:.0f}x)"),
            add_title(f_rec,  f"Receiver F_hat_{t+1} (mIoU=1)"),
        ]
        sep = np.full((panels[0].shape[0], 4, 3), 15, dtype=np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.hstack([row, sep, p])

        rgb_row = cv2.cvtColor(row, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb_row).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=100,  # 10 fps playback for clear visual inspection
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_gif} ({len(pil_frames)} frames, {out_gif.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
