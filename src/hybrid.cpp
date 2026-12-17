#include "carle/hybrid.hpp"
#include "carle/bitstream.hpp"
#include "carle/codec.hpp"

#include <stdexcept>

namespace carle {

HybridTransmitter::HybridTransmitter(HybridConfig cfg)
    : cfg_(cfg) {}

HybridPacket HybridTransmitter::encode_next(std::span<const uint8_t> curr_frame, bool force_intra) {
    const uint32_t total = cfg_.codec.num_pixels();
    if (curr_frame.size() != total) {
        throw std::invalid_argument("Frame size does not match HybridConfig dimensions");
    }

    const bool periodic_intra =
        (cfg_.keyframe_interval > 0) && ((seq_ % cfg_.keyframe_interval) == 0);
    const bool must_intra = !has_prev_ || force_intra || resync_requested_ || periodic_intra;

    HybridPacket pkt;
    pkt.seq = seq_;

    if (must_intra) {
        std::vector<IntraRun> runs;
        intra_rle_encode(curr_frame, cfg_.codec, runs);
        auto [bytes, bits] = pack_intra_runs(runs, cfg_.codec);
        pkt.mode          = FrameMode::Intra;
        pkt.payload_bytes = std::move(bytes);
        pkt.payload_bits  = bits;
        resync_requested_ = false;
    } else {
        std::vector<Triplet> triplets;
        carle_encode(prev_frame_, curr_frame, cfg_.codec, triplets);
        const BitWidths bw = compute_bit_widths(cfg_.codec);
        const uint64_t delta_bits = static_cast<uint64_t>(triplets.size()) * bw.triplet_bits();

        bool use_intra = false;
        std::vector<IntraRun> runs;
        if (cfg_.adaptive_intra_fallback) {
            intra_rle_encode(curr_frame, cfg_.codec, runs);
            const uint64_t intra_bits = static_cast<uint64_t>(runs.size()) * bw.intra_run_bits();
            if (intra_bits <= delta_bits) {
                use_intra = true;
            }
        }

        if (use_intra) {
            auto [bytes, bits] = pack_intra_runs(runs, cfg_.codec);
            pkt.mode          = FrameMode::Intra;
            pkt.payload_bytes = std::move(bytes);
            pkt.payload_bits  = bits;
        } else {
            auto [bytes, bits] = pack_carle_triplets(triplets, cfg_.codec);
            pkt.mode          = FrameMode::Delta;
            pkt.payload_bytes = std::move(bytes);
            pkt.payload_bits  = bits;
        }
    }

    prev_frame_.assign(curr_frame.begin(), curr_frame.end());
    has_prev_ = true;
    ++seq_;
    return pkt;
}

HybridReceiver::HybridReceiver(CodecConfig cfg)
    : cfg_(cfg), persistent_map_(cfg.num_pixels(), 0) {}

bool HybridReceiver::receive(const HybridPacket& pkt, bool& out_needs_resync) {
    out_needs_resync = false;

    if (!initialized_) {
        if (pkt.mode != FrameMode::Intra) {
            // Newly joining vehicle has no reference map yet
            out_needs_resync = true;
            return false;
        }
        auto runs = unpack_intra_runs(pkt.payload_bytes, pkt.payload_bits, cfg_);
        intra_rle_decode(runs, persistent_map_);
        expected_seq_ = pkt.seq + 1;
        initialized_  = true;
        desynced_     = false;
        return true;
    }

    // Stale or reordered packet
    if (pkt.seq < expected_seq_) {
        return false;
    }

    // Sequence gap detected (packet loss)
    if (pkt.seq > expected_seq_) {
        if (pkt.mode == FrameMode::Intra) {
            // Keyframe self-heals the sequence gap
            auto runs = unpack_intra_runs(pkt.payload_bytes, pkt.payload_bits, cfg_);
            intra_rle_decode(runs, persistent_map_);
            expected_seq_ = pkt.seq + 1;
            desynced_     = false;
            return true;
        }
        desynced_        = true;
        out_needs_resync = true;
        return false;
    }

    // pkt.seq == expected_seq_
    if (pkt.mode == FrameMode::Intra) {
        auto runs = unpack_intra_runs(pkt.payload_bytes, pkt.payload_bits, cfg_);
        intra_rle_decode(runs, persistent_map_);
        expected_seq_ = pkt.seq + 1;
        desynced_     = false;
        return true;
    }

    if (desynced_) {
        // Still waiting for an Intra keyframe to repair prior loss
        out_needs_resync = true;
        return false;
    }

    auto triplets = unpack_carle_triplets(pkt.payload_bytes, pkt.payload_bits, cfg_);
    carle_apply_update(persistent_map_, triplets);
    expected_seq_ = pkt.seq + 1;
    return true;
}

} // namespace carle
