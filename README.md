# Semantic-Domain Differential Compression for Real-Time V2X Communication

C++20 reference implementation of **CARLE (Class-Aware Run-Length Encoding)**, the **Frame-wise RLE** intra baseline, and the **Hybrid Keyframe/Differential Synchronisation Protocol** from:

> **Semantic-Domain Differential Compression for Real-Time V2X Communication**  
> Pritam Chakraborty and Anjan Bandyopadhyay  
> *Distributed Computing and Intelligent Technology (ICDCIT 2027)*, LNCS 17428, pp. 1–7, 2027.

---

## Overview

Sharing raw semantic segmentation masks across Vehicle-to-Everything (V2X) links is bandwidth-prohibitive (e.g., a $900 \times 1600$ 8-bit mask is $11,250\text{ Kb}$ per frame, and six cameras require $67,500\text{ Kb}$ per time step). **CARLE** exploits temporal sparsity in consecutive semantic label maps using a deterministic, training-free, lossless pipeline:

1. **4-Class Scene Simplification (Eq. 1):**  
   Projects raw segmentation labels onto four semantic classes:
   $$C = \{c_1 = \text{road},\; c_2 = \text{vehicle},\; c_3 = \text{pedestrian},\; c_4 = \text{other}\}$$
   with `0` reserved as the **null symbol**.
2. **Class-Preserving Differential Map (Eq. 2):**  
   $$D_t(i,j) = \begin{cases} F_{t+1}(i,j), & F_{t+1}(i,j) \neq F_t(i,j), \\ 0, & \text{otherwise.} \end{cases}$$
3. **CARLE Triplet Coding & Decoder-Free Receiver Update (Section 2.2):**  
   Flattens $D_t$ row-wise and encodes each maximal non-zero same-class run as a fixed-width triplet $\mathcal{R}_k = (s_k, l_k, c_k)$ of start index, run length, and class label, using:
   $$b_{\text{trip}} = \lceil \log_2 HW \rceil + \lceil \log_2 L_{\max} \rceil + \lceil \log_2 C \rceil$$
   The receiver maintains a persistent semantic map $\hat{F}_t$ and writes each triplet directly in place without a separate decoding stage.
4. **Hybrid Keyframe/Differential Mode (Section 2.3):**  
   Combines periodic `Intra` (frame-wise RLE) keyframes, adaptive $\min(b_I, b_\Delta)$ fallback when intra coding is cheaper, and sequence-number tracking to recover from packet loss, reordering, and late-joining vehicles.

---

## Repository Structure

```text
├── include/carle/
│   ├── types.hpp        # SemanticClass, Triplet, IntraRun, CodecConfig, BitWidths, HybridPacket
│   ├── codec.hpp        # Class projection, diff map, CARLE encode/apply, intra RLE, mIoU/metrics
│   ├── bitstream.hpp    # Exact fixed-width MSB-first bit packing/unpacking (Eq. 3)
│   └── hybrid.hpp       # HybridTransmitter & HybridReceiver (Section 2.3 sync protocol)
├── src/
│   ├── codec.cpp
│   ├── bitstream.cpp
│   ├── hybrid.cpp
│   ├── benchmark.cpp    # Synthetic V2X benchmark across nuScenes & field-test resolutions
│   ├── qualitative.cpp  # Synthetic qualitative JSON exporter
│   └── real_clip.cpp    # C++ CARLE runner for real YOLO11n-seg mask sequences (masks.bin)
├── scripts/
│   ├── extract_yolo_masks.py     # Extracts 4-class YOLO11n-seg masks from driving video
│   ├── render_qualitative_png.py # Renders multi-row qualitative comparison strip
│   └── render_qualitative_gif.py # Renders animated qualitative GIF
├── assets/
│   ├── real_qualitative.gif      # Animated real-clip qualitative output
│   └── real_qualitative_strip.png
├── tests/
│   └── test_carle.cpp   # Unit & property tests (lossless round-trip, Eq. 4, packet loss/join)
├── CMakeLists.txt
└── build.ps1            # One-command Windows PowerShell build, test, and benchmark script
```

---

## Build & Run

### Prerequisites
- C++20 compiler (`g++` / MinGW-w64, Clang, or MSVC)
- Optional: CMake $\ge 3.20$

### Quick Start (PowerShell / MinGW `g++`)
```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

### CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/carle_benchmark
```

---

## Benchmark & Verification

All unit tests (`test_carle`) verify exact Eq. (3) bit-widths, Eq. (4) compression-ratio identity, $L_{\max}$ run splitting, lossless `mIoU == 1.000`, and Section 2.3 hybrid recovery under packet loss, reordering, and late vehicle join.

Sample output from `carle_benchmark` (synthetic V2X sequences, $1\text{ Kb} = 1024\text{ bits}$, lossless `mIoU = 1.000`):

| Scenario | Raw (Kb) | CARLE (Kb / CR) | Intra-RLE (Kb / CR) | Hybrid (Kb / CR) | $\delta_{\text{pix}}$ | Encode (ms) | Update (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| nuScenes (`900x1600`) sparse | 11250.0 | 30.3 (371.1x) | 15.8 (710.3x) | 15.9 (707.8x) | 0.152% | 0.36 | 0.00 |
| nuScenes (`900x1600`) dense  | 11250.0 | 100.8 (111.6x) | 52.7 (213.5x) | 52.8 (213.0x) | 0.884% | 0.34 | 0.01 |
| Field (`848x478`) mixed      | 3166.8  | 15.2 (207.7x) | 8.0 (393.6x) | 8.1 (391.8x) | 0.234% | 0.09 | 0.00 |
| Field (`848x478`) dense      | 3166.8  | 41.0 (77.2x)  | 21.6 (146.7x) | 21.6 (146.4x) | 1.134% | 0.11 | 0.00 |

---

## Qualitative Results (Real Driving Clip, `YOLO11n-seg`)

Evaluated on 60 consecutive `1280×720` frames of a real driving clip (`00a0f008-3c67908e.mov`) using `YOLO11n-seg` 4-class projection + the C++ CARLE codec:

![Animated CARLE Qualitative Results](assets/real_qualitative.gif)

- **Raw 8-bit mask**: `7,200.0 Kb/frame`
- **CARLE**: `33.80 Kb/frame` (**213.0×** aggregate CR)
- **Intra-RLE**: `20.73 Kb/frame` (**347.4×** aggregate CR)
- **Hybrid (N=30, adaptive)**: `20.82 Kb/frame` (**345.8×** aggregate CR)
- **Mean $\delta_{\text{pix}}$**: `2.963%` | **Min `mIoU`**: `1.000` (lossless)
- **Encode / Receiver Update Latency**: `0.25 ms` / `0.01 ms` per frame

---

## Citation

```bibtex
@inproceedings{chakraborty2027carle,
  title     = {Semantic-Domain Differential Compression for Real-Time V2X Communication},
  author    = {Chakraborty, Pritam and Bandyopadhyay, Anjan},
  booktitle = {Distributed Computing and Intelligent Technology (ICDCIT 2027)},
  series    = {Lecture Notes in Computer Science},
  volume    = {17428},
  pages     = {1--7},
  year      = {2027},
  publisher = {Springer}
}
```
