#pragma once

#include "carle/types.hpp"

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace carle {

/// MSB-first bit writer for fixed-width triplet/intra-run serialization.
class BitWriter {
public:
    void write_bits(uint64_t value, uint8_t num_bits);
    uint64_t bit_size() const { return total_bits_; }
    const std::vector<uint8_t>& bytes() const { return buffer_; }
    std::vector<uint8_t> take_bytes() { return std::move(buffer_); }

private:
    std::vector<uint8_t> buffer_;
    uint64_t total_bits_ = 0;
};

/// MSB-first bit reader matching BitWriter.
class BitReader {
public:
    BitReader(std::span<const uint8_t> data, uint64_t total_bits);

    uint64_t read_bits(uint8_t num_bits);
    uint64_t bits_remaining() const { return total_bits_ - bit_pos_; }

private:
    std::span<const uint8_t> data_;
    uint64_t total_bits_ = 0;
    uint64_t bit_pos_    = 0;
};

/// Packs CARLE triplets using exact Eq. (3) bit-widths:
///   b_trip = ceil(log2(H*W)) + ceil(log2(L_max)) + ceil(log2(C)).
/// Returns {packed_bytes, exact_bit_count}.
std::pair<std::vector<uint8_t>, uint64_t> pack_carle_triplets(
    std::span<const Triplet> triplets,
    const CodecConfig& cfg);

/// Unpacks CARLE triplets from packed_bytes given exact_bit_count.
std::vector<Triplet> unpack_carle_triplets(
    std::span<const uint8_t> packed_bytes,
    uint64_t exact_bit_count,
    const CodecConfig& cfg);

/// Packs frame-wise RLE (intra) runs using (len_bits + class_bits) per run.
std::pair<std::vector<uint8_t>, uint64_t> pack_intra_runs(
    std::span<const IntraRun> runs,
    const CodecConfig& cfg);

/// Unpacks frame-wise RLE (intra) runs from packed_bytes given exact_bit_count.
std::vector<IntraRun> unpack_intra_runs(
    std::span<const uint8_t> packed_bytes,
    uint64_t exact_bit_count,
    const CodecConfig& cfg);

} // namespace carle
