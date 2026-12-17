#pragma once

#include "carle/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace carle {

struct HybridConfig {
    CodecConfig codec;
    uint32_t keyframe_interval       = 30;   // Intra every N frames (0 = only on resync/cheaper)
    bool     adaptive_intra_fallback = true; // Choose min(b_I, b_Delta) per frame (Section 2.3)
};

/// Sender for Section 2.3 Hybrid Keyframe/Differential Mode.
class HybridTransmitter {
public:
    explicit HybridTransmitter(HybridConfig cfg);

    /// Encodes the next semantic frame into a HybridPacket (Intra or Delta).
    HybridPacket encode_next(std::span<const uint8_t> curr_frame, bool force_intra = false);

    /// Triggers an Intra keyframe on the next encode_next call (e.g., on receiver NACK).
    void request_resync() { resync_requested_ = true; }

    uint32_t next_seq() const { return seq_; }
    const HybridConfig& config() const { return cfg_; }

private:
    HybridConfig         cfg_;
    std::vector<uint8_t> prev_frame_;
    uint32_t             seq_              = 0;
    bool                 has_prev_         = false;
    bool                 resync_requested_ = false;
};

/// Receiver for Section 2.3 Hybrid Keyframe/Differential Mode.
/// Maintains a persistent semantic map and detects sequence gaps / missing reference.
class HybridReceiver {
public:
    explicit HybridReceiver(CodecConfig cfg);

    /// Processes an incoming HybridPacket.
    /// Returns true if the persistent map was updated to a valid synchronized state.
    /// Sets out_needs_resync = true when a sequence gap or missing reference is detected.
    bool receive(const HybridPacket& pkt, bool& out_needs_resync);

    bool is_synchronized() const { return initialized_ && !desynced_; }
    uint32_t expected_seq() const { return expected_seq_; }
    const std::vector<uint8_t>& persistent_map() const { return persistent_map_; }

private:
    CodecConfig          cfg_;
    std::vector<uint8_t> persistent_map_;
    uint32_t             expected_seq_ = 0;
    bool                 initialized_  = false;
    bool                 desynced_     = false;
};

} // namespace carle
