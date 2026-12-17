#include "carle/bitstream.hpp"
#include "carle/codec.hpp"
#include "carle/hybrid.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <unordered_map>
#include <vector>

using namespace carle;

static void test_bit_widths() {
    // nuScenes: 900 x 1600 = 1,440,000 pixels; ceil(log2(1,440,000)) = 21
    CodecConfig nuscenes{900, 1600, 4, 8, 0};
    auto bw = compute_bit_widths(nuscenes);
    assert(bw.start_bits == 21);
    assert(bw.len_bits == 21);
    assert(bw.class_bits == 2);
    assert(bw.triplet_bits() == 44);
    assert(bw.intra_run_bits() == 23);

    // Field test: 848 x 478 = 405,344 pixels; ceil(log2(405,344)) = 19
    CodecConfig field{848, 478, 4, 8, 0};
    auto fbw = compute_bit_widths(field);
    assert(fbw.start_bits == 19);
    assert(fbw.len_bits == 19);
    assert(fbw.class_bits == 2);
    assert(fbw.triplet_bits() == 40);
}

static void test_class_projection_and_diff_map() {
    // Raw COCO-like IDs: 0 (bg), 2 (car), 1 (person), 10 (traffic light)
    std::vector<uint8_t> raw = {0, 0, 2, 2, 1, 10};
    std::unordered_map<uint8_t, SemanticClass> map = {
        {1, SemanticClass::Pedestrian},
        {2, SemanticClass::Vehicle},
    };
    std::vector<uint8_t> projected;
    project_classes(raw, projected, map);
    assert((projected == std::vector<uint8_t>{1, 1, 2, 2, 3, 4}));

    // Fig. 1 example: vehicle (2) moves right, vacating road (1)
    std::vector<uint8_t> prev = {1, 2, 2, 1, 1};
    std::vector<uint8_t> curr = {1, 1, 2, 2, 1};
    std::vector<uint8_t> diff;
    compute_diff_map(prev, curr, diff);
    assert((diff == std::vector<uint8_t>{0, 1, 0, 2, 0}));
}

static void test_carle_encode_apply_and_bitstream_roundtrip() {
    CodecConfig cfg{8, 12, 4, 8, 0};
    const uint32_t N = cfg.num_pixels();

    std::vector<uint8_t> f0(N, 1); // all road
    // Place a vehicle block in rows 2..4, cols 3..7
    for (uint32_t r = 2; r < 5; ++r) {
        for (uint32_t c = 3; c < 8; ++c) {
            f0[r * cfg.width + c] = 2;
        }
    }

    // Move vehicle right by 1 column and add a pedestrian
    std::vector<uint8_t> f1(N, 1);
    for (uint32_t r = 2; r < 5; ++r) {
        for (uint32_t c = 4; c < 9; ++c) {
            f1[r * cfg.width + c] = 2;
        }
    }
    f1[6 * cfg.width + 1] = 3;
    f1[6 * cfg.width + 2] = 3;

    // Encode via direct comparison and via diff map — must be identical
    std::vector<Triplet> t_direct, t_diff;
    std::vector<uint8_t> diff;
    compute_diff_map(f0, f1, diff);
    carle_encode(f0, f1, cfg, t_direct);
    carle_encode_diff(diff, cfg, t_diff);
    assert(t_direct == t_diff);

    // Pack and unpack bitstream
    auto [packed, bits] = pack_carle_triplets(t_direct, cfg);
    auto unpacked = unpack_carle_triplets(packed, bits, cfg);
    assert(unpacked == t_direct);

    // Apply update to receiver persistent map
    std::vector<uint8_t> rx_map = f0;
    carle_apply_update(rx_map, unpacked);
    assert(rx_map == f1);
    assert(compute_miou(rx_map, f1, cfg.num_classes) == 1.0);
}

static void test_max_run_length_splitting() {
    CodecConfig cfg{1, 20, 4, 8, 6}; // L_max = 6
    std::vector<uint8_t> prev(20, 1);
    std::vector<uint8_t> curr(20, 2); // 20 changed pixels -> runs of 6, 6, 6, 2

    std::vector<Triplet> triplets;
    carle_encode(prev, curr, cfg, triplets);
    assert(triplets.size() == 4);
    assert(triplets[0] == (Triplet{0, 6, 2}));
    assert(triplets[1] == (Triplet{6, 6, 2}));
    assert(triplets[2] == (Triplet{12, 6, 2}));
    assert(triplets[3] == (Triplet{18, 2, 2}));

    auto [packed, bits] = pack_carle_triplets(triplets, cfg);
    auto unpacked = unpack_carle_triplets(packed, bits, cfg);
    assert(unpacked == triplets);

    std::vector<uint8_t> rx = prev;
    carle_apply_update(rx, unpacked);
    assert(rx == curr);
}

static void test_intra_rle_roundtrip() {
    CodecConfig cfg{16, 24, 4, 8, 0};
    std::mt19937 rng(42);
    std::vector<uint8_t> frame(cfg.num_pixels());
    for (uint32_t i = 0; i < cfg.num_pixels(); ++i) {
        frame[i] = static_cast<uint8_t>(1 + (rng() % 4));
    }

    std::vector<IntraRun> runs;
    intra_rle_encode(frame, cfg, runs);
    auto [packed, bits] = pack_intra_runs(runs, cfg);
    auto unpacked = unpack_intra_runs(packed, bits, cfg);
    assert(unpacked == runs);

    std::vector<uint8_t> decoded(cfg.num_pixels(), 0);
    intra_rle_decode(unpacked, decoded);
    assert(decoded == frame);
}

static void test_eq4_compression_ratio_identity() {
    CodecConfig cfg{60, 80, 4, 8, 0};
    std::vector<uint8_t> f0(cfg.num_pixels(), 1);
    std::vector<uint8_t> f1 = f0;
    // Change a contiguous 120-pixel run
    for (uint32_t i = 500; i < 620; ++i) {
        f1[i] = 2;
    }

    std::vector<Triplet> triplets;
    std::vector<IntraRun> runs;
    carle_encode(f0, f1, cfg, triplets);
    intra_rle_encode(f1, cfg, runs);

    auto m = compute_frame_metrics(f0, f1, triplets, runs, cfg);
    const BitWidths bw = compute_bit_widths(cfg);

    const double cr_direct = static_cast<double>(m.raw_bits) / static_cast<double>(m.carle_bits);
    const double cr_eq4 = (cfg.raw_bpp * m.mean_run_length) / (m.delta_pix * bw.triplet_bits());
    assert(std::abs(cr_direct - cr_eq4) < 1e-9);
}

static void test_hybrid_sync_loss_reorder_and_join() {
    CodecConfig cfg{16, 16, 4, 8, 0};
    HybridConfig hcfg{cfg, /*keyframe_interval=*/5, /*adaptive_intra_fallback=*/true};

    HybridTransmitter tx(hcfg);
    HybridReceiver rx_main(cfg);
    HybridReceiver rx_late_join(cfg);

    std::vector<std::vector<uint8_t>> frames(12, std::vector<uint8_t>(cfg.num_pixels(), 1));
    for (size_t t = 1; t < frames.size(); ++t) {
        frames[t] = frames[t - 1];
        // Move a small 4-pixel vehicle
        for (size_t c = t; c < t + 4; ++c) {
            frames[t][3 * 16 + (c % 16)] = 2;
        }
    }

    for (size_t t = 0; t < frames.size(); ++t) {
        auto pkt = tx.encode_next(frames[t]);

        // Simulate packet #2 being dropped on rx_main
        if (t == 2) {
            continue;
        }

        bool needs_resync = false;
        bool ok = rx_main.receive(pkt, needs_resync);
        if (t == 3) {
            // Packet #3 is Delta and detects gap after missing #2
            assert(!ok);
            assert(needs_resync);
            tx.request_resync();
        } else if (t == 4) {
            // Next frame is forced Intra due to resync -> self-heals!
            assert(pkt.mode == FrameMode::Intra);
            assert(ok);
            assert(!needs_resync);
            assert(rx_main.persistent_map() == frames[t]);
        } else {
            assert(ok);
            assert(!needs_resync);
            assert(rx_main.persistent_map() == frames[t]);
        }

        // Late-joining vehicle starts listening at t = 6 (Delta) -> requests resync,
        // then catches the next Intra keyframe
        if (t >= 6) {
            bool join_resync = false;
            bool join_ok = rx_late_join.receive(pkt, join_resync);
            if (t == 6 && pkt.mode == FrameMode::Delta) {
                assert(!join_ok);
                assert(join_resync);
                tx.request_resync();
            } else if (t >= 7) {
                assert(join_ok);
                assert(rx_late_join.persistent_map() == frames[t]);
            }
        }
    }

    // Reordered / stale packet must be ignored without corrupting state
    HybridPacket stale;
    stale.seq  = 1;
    stale.mode = FrameMode::Delta;
    bool resync = false;
    assert(!rx_main.receive(stale, resync));
    assert(!resync);
    assert(rx_main.persistent_map() == frames.back());
}

int main() {
    test_bit_widths();
    test_class_projection_and_diff_map();
    test_carle_encode_apply_and_bitstream_roundtrip();
    test_max_run_length_splitting();
    test_intra_rle_roundtrip();
    test_eq4_compression_ratio_identity();
    test_hybrid_sync_loss_reorder_and_join();

    std::cout << "All CARLE unit tests passed!" << std::endl;
    return 0;
}
