#include "carle/bitstream.hpp"
#include "carle/codec.hpp"
#include "carle/hybrid.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace carle;

struct ScenarioSpec {
    std::string name;
    uint32_t    height;
    uint32_t    width;
    uint32_t    num_frames;
    int         num_vehicles;
    int         num_pedestrians;
    int         velocity_px;
    double      noise_flip_prob;
};

static std::vector<std::vector<uint8_t>> generate_v2x_sequence(const ScenarioSpec& spec, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const uint32_t H = spec.height;
    const uint32_t W = spec.width;
    std::vector<std::vector<uint8_t>> frames(spec.num_frames, std::vector<uint8_t>(H * W, 1));

    struct Box { int r, c, h, w, dr, dc; uint8_t label; };
    std::vector<Box> objects;

    for (int i = 0; i < spec.num_vehicles; ++i) {
        int bh = static_cast<int>(H * 0.08);
        int bw = static_cast<int>(W * 0.07);
        int r  = static_cast<int>(H * 0.45) + (i * 23) % static_cast<int>(H * 0.35);
        int c  = (i * (W / std::max(1, spec.num_vehicles))) % (W - bw);
        int dc = (i % 2 == 0) ? spec.velocity_px : -spec.velocity_px;
        objects.push_back({r, c, bh, bw, 0, dc, static_cast<uint8_t>(SemanticClass::Vehicle)});
    }
    for (int i = 0; i < spec.num_pedestrians; ++i) {
        int bh = static_cast<int>(H * 0.06);
        int bw = static_cast<int>(W * 0.015);
        int r  = static_cast<int>(H * 0.50) + (i * 17) % static_cast<int>(H * 0.30);
        int c  = (i * 137) % (W - bw);
        int dc = (i % 2 == 0) ? 1 : -1;
        objects.push_back({r, c, bh, bw, 0, dc, static_cast<uint8_t>(SemanticClass::Pedestrian)});
    }

    for (uint32_t t = 0; t < spec.num_frames; ++t) {
        auto& f = frames[t];
        // Static background ("other" sky/buildings in top 35% of frame)
        for (uint32_t r = 0; r < H * 35 / 100; ++r) {
            std::fill_n(f.data() + r * W, W, static_cast<uint8_t>(SemanticClass::Other));
        }

        // Draw moving objects
        for (auto& obj : objects) {
            int r0 = std::max(0, obj.r);
            int r1 = std::min(static_cast<int>(H), obj.r + obj.h);
            int c0 = std::max(0, obj.c);
            int c1 = std::min(static_cast<int>(W), obj.c + obj.w);
            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    f[static_cast<size_t>(r) * W + c] = obj.label;
                }
            }
            obj.c += obj.dc;
            if (obj.c <= 0 || obj.c + obj.w >= static_cast<int>(W)) {
                obj.dc = -obj.dc;
                obj.c = std::clamp(obj.c, 0, static_cast<int>(W) - obj.w);
            }
        }

        // Optional boundary jitter / noise
        if (spec.noise_flip_prob > 0.0) {
            for (uint32_t i = 0; i < H * W; ++i) {
                if (uni(rng) < spec.noise_flip_prob) {
                    f[i] = static_cast<uint8_t>(1 + (rng() % 4));
                }
            }
        }
    }
    return frames;
}

static void run_scenario(const ScenarioSpec& spec) {
    CodecConfig cfg{spec.height, spec.width, 4, 8, 0};
    auto frames = generate_v2x_sequence(spec, 12345);

    uint64_t total_raw_bits   = 0;
    uint64_t total_carle_bits = 0;
    uint64_t total_intra_bits = 0;
    uint64_t total_hybrid_bits = 0;
    double   sum_delta_pix    = 0.0;
    double   sum_encode_ms    = 0.0;
    double   sum_update_ms    = 0.0;

    HybridTransmitter tx(HybridConfig{cfg, 30, true});
    HybridReceiver rx(cfg);

    std::vector<uint8_t> persistent_carle = frames[0];
    std::vector<Triplet> triplets;
    std::vector<IntraRun> intra_runs;

    // Frame 0 through Hybrid
    {
        auto pkt0 = tx.encode_next(frames[0]);
        bool resync = false;
        rx.receive(pkt0, resync);
        total_hybrid_bits += pkt0.payload_bits + 33; // 1-bit mode + 32-bit seq
    }

    const size_t pairs = frames.size() - 1;
    for (size_t t = 0; t < pairs; ++t) {
        const auto& prev = frames[t];
        const auto& curr = frames[t + 1];

        auto t0 = std::chrono::steady_clock::now();
        carle_encode(prev, curr, cfg, triplets);
        auto t1 = std::chrono::steady_clock::now();

        carle_apply_update(persistent_carle, triplets);
        auto t2 = std::chrono::steady_clock::now();

        intra_rle_encode(curr, cfg, intra_runs);

        auto m = compute_frame_metrics(prev, curr, triplets, intra_runs, cfg);
        total_raw_bits   += m.raw_bits;
        total_carle_bits += m.carle_bits;
        total_intra_bits += m.intra_bits;
        sum_delta_pix    += m.delta_pix;
        sum_encode_ms    += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sum_update_ms    += std::chrono::duration<double, std::milli>(t2 - t1).count();

        // Hybrid encode + receive
        auto pkt = tx.encode_next(curr);
        bool resync = false;
        if (!rx.receive(pkt, resync) || rx.persistent_map() != curr || persistent_carle != curr) {
            std::cerr << "Lossless check failed at frame " << (t + 1) << "\n";
            std::exit(1);
        }
        total_hybrid_bits += pkt.payload_bits + 33;
    }

    const double raw_kb         = (static_cast<double>(total_raw_bits) / pairs) / 1024.0;
    const double carle_bpf_kb   = (static_cast<double>(total_carle_bits) / pairs) / 1024.0;
    const double intra_bpf_kb   = (static_cast<double>(total_intra_bits) / pairs) / 1024.0;
    const double hybrid_bpf_kb  = (static_cast<double>(total_hybrid_bits) / frames.size()) / 1024.0;

    const double carle_cr  = raw_kb / carle_bpf_kb;
    const double intra_cr  = raw_kb / intra_bpf_kb;
    const double hybrid_cr = raw_kb / hybrid_bpf_kb;

    std::cout << std::left << std::setw(26) << spec.name
              << " | Raw: " << std::fixed << std::setprecision(1) << std::setw(7) << raw_kb << " Kb"
              << " | CARLE: " << std::setw(6) << carle_bpf_kb << " Kb (" << std::setw(6) << carle_cr << "x)"
              << " | Intra-RLE: " << std::setw(5) << intra_bpf_kb << " Kb (" << std::setw(6) << intra_cr << "x)"
              << " | Hybrid: " << std::setw(5) << hybrid_bpf_kb << " Kb (" << std::setw(6) << hybrid_cr << "x)"
              << " | d_pix: " << std::setprecision(3) << (sum_delta_pix / pairs * 100.0) << "%"
              << " | Enc: " << std::setprecision(2) << (sum_encode_ms / pairs) << " ms"
              << " | Upd: " << (sum_update_ms / pairs) << " ms\n";
}

int main() {
    std::cout << "CARLE V2X Semantic Compression Benchmark (1 Kb = 1024 bits, lossless mIoU = 1.000)\n";
    std::cout << std::string(132, '-') << "\n";

    std::vector<ScenarioSpec> scenarios = {
        {"nuScenes (900x1600) sparse", 900, 1600, 60, 4, 2, 4, 0.0},
        {"nuScenes (900x1600) dense",  900, 1600, 60, 12, 8, 8, 0.0},
        {"Field (848x478) static",     478,  848, 60, 0, 0, 0, 0.0},
        {"Field (848x478) mixed",      478,  848, 60, 4, 2, 3, 0.0},
        {"Field (848x478) dense",      478,  848, 60, 10, 6, 6, 0.0},
    };

    for (const auto& s : scenarios) {
        run_scenario(s);
    }

    return 0;
}
