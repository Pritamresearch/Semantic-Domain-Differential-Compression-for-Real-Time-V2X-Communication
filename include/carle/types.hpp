#pragma once

#include <cstdint>
#include <vector>

namespace carle {

/// Semantic classes after 4-class projection (Eq. 1).
/// 0 is reserved as the null symbol for unchanged pixels in D_t (Eq. 2).
enum class SemanticClass : uint8_t {
    Null       = 0,
    Road       = 1,
    Vehicle    = 2,
    Pedestrian = 3,
    Other      = 4,
};

/// Payload mode for Hybrid Keyframe/Differential transmission (Section 2.3).
enum class FrameMode : uint8_t {
    Intra = 0, // Frame-wise RLE keyframe of full mask F_{t+1}
    Delta = 1, // CARLE differential stream R_{t+1}
};

/// A single CARLE triplet R_k = (s_k, l_k, c_k) (Section 2.2).
struct Triplet {
    uint32_t start_index = 0; // Flat row-major index s_k in [0, H*W - 1]
    uint32_t length      = 0; // Run length l_k in [1, L_max]
    uint8_t  label       = 0; // Class label c_k in [1, num_classes]

    bool operator==(const Triplet& other) const = default;
};

/// A single contiguous run (l_k, c_k) for frame-wise RLE (intra mode).
struct IntraRun {
    uint32_t length = 0;
    uint8_t  label  = 0;

    bool operator==(const IntraRun& other) const = default;
};

/// Codec configuration parameters.
struct CodecConfig {
    uint32_t height      = 900;
    uint32_t width       = 1600;
    uint8_t  num_classes = 4;   // C = 4 by default (Eq. 1)
    uint8_t  raw_bpp     = 8;   // b_raw = 8 bits/pixel in paper experiments
    uint32_t max_run_len = 0;   // L_max; 0 means H * W

    uint32_t num_pixels() const { return height * width; }
    uint32_t effective_max_run_len() const {
        return max_run_len > 0 ? max_run_len : num_pixels();
    }
};

/// Bit-width breakdown from Section 2.4 (Eq. 3).
struct BitWidths {
    uint8_t start_bits = 0; // ceil(log2(H * W))
    uint8_t len_bits   = 0; // ceil(log2(L_max))
    uint8_t class_bits = 0; // ceil(log2(C))

    uint8_t triplet_bits() const { return start_bits + len_bits + class_bits; }
    uint8_t intra_run_bits() const { return len_bits + class_bits; }
};

/// Wire packet for Section 2.3 Hybrid Mode.
struct HybridPacket {
    uint32_t             seq  = 0;
    FrameMode            mode = FrameMode::Delta;
    std::vector<uint8_t> payload_bytes;
    uint64_t             payload_bits = 0; // Exact bit count before byte-padding
};

/// Per-frame compression metrics (Section 2.4 & Section 3.1).
struct FrameMetrics {
    uint64_t raw_bits         = 0;
    uint64_t carle_bits       = 0;
    uint64_t intra_bits       = 0;
    uint64_t changed_pixels   = 0; // N_t
    uint64_t num_triplets     = 0; // K_t
    uint64_t num_intra_runs   = 0;
    double   delta_pix        = 0.0; // N_t / (H * W)
    double   mean_run_length  = 0.0; // N_t / K_t
    double   encode_ms        = 0.0;
    double   update_ms        = 0.0;
};

} // namespace carle
