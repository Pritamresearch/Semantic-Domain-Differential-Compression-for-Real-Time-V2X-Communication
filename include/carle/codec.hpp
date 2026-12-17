#pragma once

#include "carle/types.hpp"

#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace carle {

/// Returns ceil(log2(n)) for n >= 1 (returns 1 when n <= 1).
uint8_t ceil_log2(uint32_t n);

/// Computes fixed-width field sizes from Eq. (3).
BitWidths compute_bit_widths(const CodecConfig& cfg);

/// Projects arbitrary class IDs (e.g., COCO) onto the 4 semantic classes of Eq. (1).
/// Background / 0 is mapped to Road (1) as described in Section 2.1.
void project_classes(
    std::span<const uint8_t> raw_labels,
    std::vector<uint8_t>& out_labels,
    const std::unordered_map<uint8_t, SemanticClass>& class_map);

/// Computes the semantic difference map D_t (Eq. 2) in row-major order.
/// Unchanged pixels are set to 0 (null); changed pixels carry F_{t+1}(i,j).
void compute_diff_map(
    std::span<const uint8_t> prev_frame,
    std::span<const uint8_t> curr_frame,
    std::vector<uint8_t>& out_diff);

/// Encodes consecutive frames (prev_frame -> curr_frame) directly into CARLE triplets
/// in a single O(HW) pass without allocating an intermediate difference map.
void carle_encode(
    std::span<const uint8_t> prev_frame,
    std::span<const uint8_t> curr_frame,
    const CodecConfig& cfg,
    std::vector<Triplet>& out_triplets);

/// Encodes a pre-computed difference map D_t into CARLE triplets.
void carle_encode_diff(
    std::span<const uint8_t> diff_map,
    const CodecConfig& cfg,
    std::vector<Triplet>& out_triplets);

/// Receiver-side persistent semantic map update (Section 2.2).
/// Writes each triplet (s_k, l_k, c_k) directly into persistent_map without a decoder.
void carle_apply_update(
    std::span<uint8_t> persistent_map,
    std::span<const Triplet> triplets);

/// Frame-wise RLE (intra mode / keyframe baseline) over a full semantic mask.
void intra_rle_encode(
    std::span<const uint8_t> frame,
    const CodecConfig& cfg,
    std::vector<IntraRun>& out_runs);

/// Reconstructs a full semantic mask from frame-wise RLE runs.
void intra_rle_decode(
    std::span<const IntraRun> runs,
    std::span<uint8_t> out_frame);

/// Computes per-frame size and sparsity metrics (Section 2.4).
FrameMetrics compute_frame_metrics(
    std::span<const uint8_t> prev_frame,
    std::span<const uint8_t> curr_frame,
    std::span<const Triplet> triplets,
    std::span<const IntraRun> intra_runs,
    const CodecConfig& cfg);

/// Computes mean Intersection-over-Union (mIoU) across classes 1..num_classes.
/// Returns 1.0 when frames are identical (lossless).
double compute_miou(
    std::span<const uint8_t> pred_frame,
    std::span<const uint8_t> gt_frame,
    uint8_t num_classes);

} // namespace carle
