#include "carle/codec.hpp"

#include <algorithm>
#include <stdexcept>

namespace carle {

uint8_t ceil_log2(uint32_t n) {
    if (n <= 1) {
        return 1;
    }
    uint8_t bits = 0;
    uint32_t v = n - 1;
    while (v > 0) {
        v >>= 1;
        ++bits;
    }
    return bits;
}

BitWidths compute_bit_widths(const CodecConfig& cfg) {
    BitWidths bw;
    bw.start_bits = ceil_log2(cfg.num_pixels());
    bw.len_bits   = ceil_log2(cfg.effective_max_run_len());
    bw.class_bits = ceil_log2(cfg.num_classes);
    return bw;
}

void project_classes(
    std::span<const uint8_t> raw_labels,
    std::vector<uint8_t>& out_labels,
    const std::unordered_map<uint8_t, SemanticClass>& class_map) {
    out_labels.resize(raw_labels.size());
    for (size_t i = 0; i < raw_labels.size(); ++i) {
        const uint8_t raw = raw_labels[i];
        if (raw == 0) {
            out_labels[i] = static_cast<uint8_t>(SemanticClass::Road);
            continue;
        }
        auto it = class_map.find(raw);
        if (it != class_map.end()) {
            out_labels[i] = static_cast<uint8_t>(it->second);
        } else {
            out_labels[i] = static_cast<uint8_t>(SemanticClass::Other);
        }
    }
}

void compute_diff_map(
    std::span<const uint8_t> prev_frame,
    std::span<const uint8_t> curr_frame,
    std::vector<uint8_t>& out_diff) {
    if (prev_frame.size() != curr_frame.size()) {
        throw std::invalid_argument("Frame sizes must match in compute_diff_map");
    }
    const size_t n = curr_frame.size();
    out_diff.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out_diff[i] = (curr_frame[i] != prev_frame[i]) ? curr_frame[i] : 0;
    }
}

void carle_encode(
    std::span<const uint8_t> prev_frame,
    std::span<const uint8_t> curr_frame,
    const CodecConfig& cfg,
    std::vector<Triplet>& out_triplets) {
    const uint32_t total = cfg.num_pixels();
    if (prev_frame.size() != total || curr_frame.size() != total) {
        throw std::invalid_argument("Frame size does not match CodecConfig dimensions");
    }

    const uint32_t max_len = cfg.effective_max_run_len();
    out_triplets.clear();

    uint32_t i = 0;
    while (i < total) {
        const uint8_t curr_val = curr_frame[i];
        if (curr_val == prev_frame[i]) {
            ++i;
            continue;
        }
        // Found start of a non-zero changed run with class curr_val
        const uint32_t run_start = i;
        uint32_t run_len = 1;
        ++i;
        while (i < total && run_len < max_len &&
               curr_frame[i] == curr_val && curr_frame[i] != prev_frame[i]) {
            ++run_len;
            ++i;
        }
        out_triplets.push_back(Triplet{run_start, run_len, curr_val});
    }
}

void carle_encode_diff(
    std::span<const uint8_t> diff_map,
    const CodecConfig& cfg,
    std::vector<Triplet>& out_triplets) {
    const uint32_t total = cfg.num_pixels();
    if (diff_map.size() != total) {
        throw std::invalid_argument("Difference map size does not match CodecConfig dimensions");
    }

    const uint32_t max_len = cfg.effective_max_run_len();
    out_triplets.clear();

    uint32_t i = 0;
    while (i < total) {
        const uint8_t val = diff_map[i];
        if (val == 0) {
            ++i;
            continue;
        }
        const uint32_t run_start = i;
        uint32_t run_len = 1;
        ++i;
        while (i < total && run_len < max_len && diff_map[i] == val) {
            ++run_len;
            ++i;
        }
        out_triplets.push_back(Triplet{run_start, run_len, val});
    }
}

void carle_apply_update(
    std::span<uint8_t> persistent_map,
    std::span<const Triplet> triplets) {
    const size_t total = persistent_map.size();
    for (const auto& t : triplets) {
        if (static_cast<size_t>(t.start_index) + t.length > total) {
            throw std::out_of_range("CARLE triplet exceeds persistent_map bounds");
        }
        std::fill_n(persistent_map.data() + t.start_index, t.length, t.label);
    }
}

void intra_rle_encode(
    std::span<const uint8_t> frame,
    const CodecConfig& cfg,
    std::vector<IntraRun>& out_runs) {
    const uint32_t total = cfg.num_pixels();
    if (frame.size() != total) {
        throw std::invalid_argument("Frame size does not match CodecConfig dimensions");
    }

    const uint32_t max_len = cfg.effective_max_run_len();
    out_runs.clear();

    uint32_t i = 0;
    while (i < total) {
        const uint8_t val = frame[i];
        uint32_t run_len = 1;
        ++i;
        while (i < total && run_len < max_len && frame[i] == val) {
            ++run_len;
            ++i;
        }
        out_runs.push_back(IntraRun{run_len, val});
    }
}

void intra_rle_decode(
    std::span<const IntraRun> runs,
    std::span<uint8_t> out_frame) {
    size_t pos = 0;
    const size_t total = out_frame.size();
    for (const auto& r : runs) {
        if (pos + r.length > total) {
            throw std::out_of_range("IntraRun exceeds output frame bounds");
        }
        std::fill_n(out_frame.data() + pos, r.length, r.label);
        pos += r.length;
    }
    if (pos != total) {
        throw std::invalid_argument("IntraRuns did not cover full frame");
    }
}

FrameMetrics compute_frame_metrics(
    std::span<const uint8_t> prev_frame,
    std::span<const uint8_t> curr_frame,
    std::span<const Triplet> triplets,
    std::span<const IntraRun> intra_runs,
    const CodecConfig& cfg) {
    const uint32_t total = cfg.num_pixels();
    const BitWidths bw = compute_bit_widths(cfg);

    uint64_t changed = 0;
    for (const auto& t : triplets) {
        changed += t.length;
    }

    FrameMetrics m;
    m.raw_bits       = static_cast<uint64_t>(total) * cfg.raw_bpp;
    m.carle_bits     = static_cast<uint64_t>(triplets.size()) * bw.triplet_bits();
    m.intra_bits     = static_cast<uint64_t>(intra_runs.size()) * bw.intra_run_bits();
    m.changed_pixels = changed;
    m.num_triplets   = triplets.size();
    m.num_intra_runs = intra_runs.size();
    m.delta_pix      = static_cast<double>(changed) / static_cast<double>(total);
    m.mean_run_length = triplets.empty()
        ? 0.0
        : static_cast<double>(changed) / static_cast<double>(triplets.size());

    (void)prev_frame;
    (void)curr_frame;
    return m;
}

double compute_miou(
    std::span<const uint8_t> pred_frame,
    std::span<const uint8_t> gt_frame,
    uint8_t num_classes) {
    if (pred_frame.size() != gt_frame.size()) {
        throw std::invalid_argument("Frame sizes must match in compute_miou");
    }

    std::vector<uint64_t> intersection(num_classes + 1, 0);
    std::vector<uint64_t> union_cnt(num_classes + 1, 0);

    for (size_t i = 0; i < pred_frame.size(); ++i) {
        const uint8_t p = pred_frame[i];
        const uint8_t g = gt_frame[i];
        if (p == g) {
            if (p >= 1 && p <= num_classes) {
                ++intersection[p];
                ++union_cnt[p];
            }
        } else {
            if (p >= 1 && p <= num_classes) {
                ++union_cnt[p];
            }
            if (g >= 1 && g <= num_classes) {
                ++union_cnt[g];
            }
        }
    }

    double sum_iou = 0.0;
    int active_classes = 0;
    for (uint8_t c = 1; c <= num_classes; ++c) {
        if (union_cnt[c] > 0) {
            sum_iou += static_cast<double>(intersection[c]) / static_cast<double>(union_cnt[c]);
            ++active_classes;
        }
    }
    return active_classes == 0 ? 1.0 : (sum_iou / active_classes);
}

} // namespace carle
