#include "carle/bitstream.hpp"
#include "carle/codec.hpp"

#include <stdexcept>

namespace carle {

void BitWriter::write_bits(uint64_t value, uint8_t num_bits) {
    if (num_bits == 0 || num_bits > 64) {
        throw std::invalid_argument("num_bits must be in [1, 64]");
    }
    for (int i = static_cast<int>(num_bits) - 1; i >= 0; --i) {
        const uint64_t bit_index = total_bits_;
        const size_t byte_idx = static_cast<size_t>(bit_index >> 3);
        const uint8_t bit_in_byte = static_cast<uint8_t>(7 - (bit_index & 7));
        if (byte_idx >= buffer_.size()) {
            buffer_.push_back(0);
        }
        if ((value >> i) & 1ULL) {
            buffer_[byte_idx] |= static_cast<uint8_t>(1U << bit_in_byte);
        }
        ++total_bits_;
    }
}

BitReader::BitReader(std::span<const uint8_t> data, uint64_t total_bits)
    : data_(data), total_bits_(total_bits) {
    if (total_bits > static_cast<uint64_t>(data.size()) * 8ULL) {
        throw std::invalid_argument("total_bits exceeds data buffer size");
    }
}

uint64_t BitReader::read_bits(uint8_t num_bits) {
    if (num_bits == 0 || num_bits > 64) {
        throw std::invalid_argument("num_bits must be in [1, 64]");
    }
    if (bit_pos_ + num_bits > total_bits_) {
        throw std::out_of_range("BitReader read past end of stream");
    }
    uint64_t result = 0;
    for (uint8_t i = 0; i < num_bits; ++i) {
        const size_t byte_idx = static_cast<size_t>(bit_pos_ >> 3);
        const uint8_t bit_in_byte = static_cast<uint8_t>(7 - (bit_pos_ & 7));
        const uint64_t bit = (data_[byte_idx] >> bit_in_byte) & 1U;
        result = (result << 1) | bit;
        ++bit_pos_;
    }
    return result;
}

std::pair<std::vector<uint8_t>, uint64_t> pack_carle_triplets(
    std::span<const Triplet> triplets,
    const CodecConfig& cfg) {
    const BitWidths bw = compute_bit_widths(cfg);
    BitWriter writer;

    for (const auto& t : triplets) {
        if (t.length == 0 || t.length > cfg.effective_max_run_len()) {
            throw std::invalid_argument("Triplet length out of valid range [1, L_max]");
        }
        if (t.label == 0 || t.label > cfg.num_classes) {
            throw std::invalid_argument("Triplet label out of valid range [1, C]");
        }
        writer.write_bits(t.start_index, bw.start_bits);
        writer.write_bits(t.length - 1, bw.len_bits);
        writer.write_bits(t.label - 1, bw.class_bits);
    }

    const uint64_t bits = writer.bit_size();
    return {writer.take_bytes(), bits};
}

std::vector<Triplet> unpack_carle_triplets(
    std::span<const uint8_t> packed_bytes,
    uint64_t exact_bit_count,
    const CodecConfig& cfg) {
    const BitWidths bw = compute_bit_widths(cfg);
    const uint8_t b_trip = bw.triplet_bits();
    if (exact_bit_count % b_trip != 0) {
        throw std::invalid_argument("CARLE bit count is not a multiple of b_trip");
    }

    const uint64_t count = exact_bit_count / b_trip;
    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<size_t>(count));

    BitReader reader(packed_bytes, exact_bit_count);
    for (uint64_t i = 0; i < count; ++i) {
        Triplet t;
        t.start_index = static_cast<uint32_t>(reader.read_bits(bw.start_bits));
        t.length      = static_cast<uint32_t>(reader.read_bits(bw.len_bits)) + 1;
        t.label       = static_cast<uint8_t>(reader.read_bits(bw.class_bits)) + 1;
        triplets.push_back(t);
    }
    return triplets;
}

std::pair<std::vector<uint8_t>, uint64_t> pack_intra_runs(
    std::span<const IntraRun> runs,
    const CodecConfig& cfg) {
    const BitWidths bw = compute_bit_widths(cfg);
    BitWriter writer;

    for (const auto& r : runs) {
        if (r.length == 0 || r.length > cfg.effective_max_run_len()) {
            throw std::invalid_argument("IntraRun length out of valid range [1, L_max]");
        }
        if (r.label == 0 || r.label > cfg.num_classes) {
            throw std::invalid_argument("IntraRun label out of valid range [1, C]");
        }
        writer.write_bits(r.length - 1, bw.len_bits);
        writer.write_bits(r.label - 1, bw.class_bits);
    }

    const uint64_t bits = writer.bit_size();
    return {writer.take_bytes(), bits};
}

std::vector<IntraRun> unpack_intra_runs(
    std::span<const uint8_t> packed_bytes,
    uint64_t exact_bit_count,
    const CodecConfig& cfg) {
    const BitWidths bw = compute_bit_widths(cfg);
    const uint8_t b_run = bw.intra_run_bits();
    if (exact_bit_count % b_run != 0) {
        throw std::invalid_argument("Intra RLE bit count is not a multiple of b_run");
    }

    const uint64_t count = exact_bit_count / b_run;
    std::vector<IntraRun> runs;
    runs.reserve(static_cast<size_t>(count));

    BitReader reader(packed_bytes, exact_bit_count);
    for (uint64_t i = 0; i < count; ++i) {
        IntraRun r;
        r.length = static_cast<uint32_t>(reader.read_bits(bw.len_bits)) + 1;
        r.label  = static_cast<uint8_t>(reader.read_bits(bw.class_bits)) + 1;
        runs.push_back(r);
    }
    return runs;
}

} // namespace carle
