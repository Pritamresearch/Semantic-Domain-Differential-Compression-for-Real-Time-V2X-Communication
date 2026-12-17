#include "carle/bitstream.hpp"
#include "carle/codec.hpp"
#include "carle/hybrid.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace carle;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: real_clip <masks.bin>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open " << argv[1] << "\n";
        return 1;
    }

    uint32_t num_frames = 0, H = 0, W = 0;
    in.read(reinterpret_cast<char*>(&num_frames), sizeof(num_frames));
    in.read(reinterpret_cast<char*>(&H), sizeof(H));
    in.read(reinterpret_cast<char*>(&W), sizeof(W));

    if (!in || num_frames < 2 || H == 0 || W == 0) {
        std::cerr << "Invalid masks.bin header\n";
        return 1;
    }

    const uint32_t N = H * W;
    std::vector<std::vector<uint8_t>> frames(num_frames, std::vector<uint8_t>(N));
    for (uint32_t t = 0; t < num_frames; ++t) {
        in.read(reinterpret_cast<char*>(frames[t].data()), N);
        if (!in) {
            std::cerr << "Unexpected EOF at frame " << t << "\n";
            return 1;
        }
    }

    CodecConfig cfg{H, W, 4, 8, 0};
    HybridTransmitter tx(HybridConfig{cfg, 30, true});
    HybridReceiver rx(cfg);

    std::vector<uint8_t> persistent_carle = frames[0];
    std::vector<Triplet> triplets;
    std::vector<IntraRun> intra_runs;

    uint64_t total_raw_bits    = 0;
    uint64_t total_carle_bits  = 0;
    uint64_t total_intra_bits  = 0;
    uint64_t total_hybrid_bits = 0;
    double   sum_delta_pix     = 0.0;
    double   sum_encode_ms     = 0.0;
    double   sum_update_ms     = 0.0;
    double   min_miou          = 1.0;

    {
        auto pkt0 = tx.encode_next(frames[0]);
        bool resync = false;
        rx.receive(pkt0, resync);
        total_hybrid_bits += pkt0.payload_bits + 33;
    }

    const uint32_t pairs = num_frames - 1;
    for (uint32_t t = 0; t < pairs; ++t) {
        const auto& prev = frames[t];
        const auto& curr = frames[t + 1];

        auto t0 = std::chrono::steady_clock::now();
        carle_encode(prev, curr, cfg, triplets);
        auto t1 = std::chrono::steady_clock::now();

        carle_apply_update(persistent_carle, triplets);
        auto t2 = std::chrono::steady_clock::now();

        intra_rle_encode(curr, cfg, intra_runs);

        double miou = compute_miou(persistent_carle, curr, cfg.num_classes);
        min_miou = std::min(min_miou, miou);

        auto m = compute_frame_metrics(prev, curr, triplets, intra_runs, cfg);
        total_raw_bits   += m.raw_bits;
        total_carle_bits += m.carle_bits;
        total_intra_bits += m.intra_bits;
        sum_delta_pix    += m.delta_pix;
        sum_encode_ms    += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sum_update_ms    += std::chrono::duration<double, std::milli>(t2 - t1).count();

        auto pkt = tx.encode_next(curr);
        bool resync = false;
        rx.receive(pkt, resync);
        total_hybrid_bits += pkt.payload_bits + 33;

        if (t < 15) {
            std::cout << "Pair " << std::setw(2) << t << "->" << std::setw(2) << (t + 1)
                      << " | K_t=" << std::setw(5) << m.num_triplets
                      << " | d_pix=" << std::fixed << std::setprecision(3) << std::setw(6) << (m.delta_pix * 100.0) << "%"
                      << " | CARLE=" << std::setprecision(2) << std::setw(7) << (m.carle_bits / 1024.0) << " Kb"
                      << " | CR=" << std::setprecision(1) << std::setw(6) << (static_cast<double>(m.raw_bits) / std::max<uint64_t>(1, m.carle_bits)) << "x"
                      << " | mIoU=" << std::setprecision(3) << miou << "\n";
        }
    }

    const double raw_kb        = (static_cast<double>(total_raw_bits) / pairs) / 1024.0;
    const double carle_bpf_kb  = (static_cast<double>(total_carle_bits) / pairs) / 1024.0;
    const double intra_bpf_kb  = (static_cast<double>(total_intra_bits) / pairs) / 1024.0;
    const double hybrid_bpf_kb = (static_cast<double>(total_hybrid_bits) / num_frames) / 1024.0;

    std::cout << std::string(78, '-') << "\n";
    std::cout << "Real Clip Summary (" << num_frames << " frames, " << W << "x" << H << "):\n";
    std::cout << "  Raw mask   : " << std::fixed << std::setprecision(1) << raw_kb << " Kb/frame\n";
    std::cout << "  CARLE      : " << std::setprecision(2) << carle_bpf_kb << " Kb/frame (" << std::setprecision(1) << (raw_kb / carle_bpf_kb) << "x)\n";
    std::cout << "  Intra-RLE  : " << std::setprecision(2) << intra_bpf_kb << " Kb/frame (" << std::setprecision(1) << (raw_kb / intra_bpf_kb) << "x)\n";
    std::cout << "  Hybrid     : " << std::setprecision(2) << hybrid_bpf_kb << " Kb/frame (" << std::setprecision(1) << (raw_kb / hybrid_bpf_kb) << "x)\n";
    std::cout << "  Mean d_pix : " << std::setprecision(3) << (sum_delta_pix / pairs * 100.0) << "%\n";
    std::cout << "  Min mIoU   : " << std::setprecision(3) << min_miou << "\n";
    std::cout << "  Encode/Upd : " << std::setprecision(2) << (sum_encode_ms / pairs) << " ms / " << (sum_update_ms / pairs) << " ms\n";
    return 0;
}
