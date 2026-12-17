#include "carle/bitstream.hpp"
#include "carle/codec.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

using namespace carle;

static void draw_rect(std::vector<uint8_t>& f, int H, int W, int r0, int c0, int h, int w, uint8_t label) {
    for (int r = std::max(0, r0); r < std::min(H, r0 + h); ++r) {
        for (int c = std::max(0, c0); c < std::min(W, c0 + w); ++c) {
            f[static_cast<size_t>(r) * W + c] = label;
        }
    }
}

int main() {
    // 60 x 100 aspect-matched V2X semantic view for crisp qualitative inspection
    const uint32_t H = 60;
    const uint32_t W = 100;
    CodecConfig cfg{H, W, 4, 8, 0};

    const int num_frames = 10;
    std::vector<std::vector<uint8_t>> frames(num_frames, std::vector<uint8_t>(H * W, 1));

    for (int t = 0; t < num_frames; ++t) {
        auto& f = frames[t];
        // Top 35%: Other (sky, buildings, trees)
        draw_rect(f, H, W, 0, 0, 21, W, 4);
        // Roadside buildings / poles on left & right
        draw_rect(f, H, W, 16, 0, 10, 12, 4);
        draw_rect(f, H, W, 16, 88, 10, 12, 4);

        // Ego-lane & oncoming vehicles moving across frames
        // Vehicle 1: moving right in foreground
        draw_rect(f, H, W, 36, 12 + t * 4, 10, 18, 2);
        // Vehicle 2: oncoming in mid-ground moving left
        draw_rect(f, H, W, 26, 70 - t * 3, 7, 12, 2);
        // Pedestrian: crossing near right sidewalk
        draw_rect(f, H, W, 32 + (t / 3), 82 - t, 8, 3, 3);
    }

    // Encode each consecutive pair with CARLE and verify lossless receiver update
    std::vector<uint8_t> rx_map = frames[0];
    std::cout << "{\n";
    std::cout << "  \"height\": " << H << ",\n";
    std::cout << "  \"width\": " << W << ",\n";
    std::cout << "  \"pairs\": [\n";

    for (int t = 0; t < num_frames - 1; ++t) {
        const auto& prev = frames[t];
        const auto& curr = frames[t + 1];

        std::vector<uint8_t> diff;
        compute_diff_map(prev, curr, diff);

        std::vector<Triplet> triplets;
        carle_encode(prev, curr, cfg, triplets);

        std::vector<IntraRun> runs;
        intra_rle_encode(curr, cfg, runs);

        carle_apply_update(rx_map, triplets);
        double miou = compute_miou(rx_map, curr, cfg.num_classes);

        auto m = compute_frame_metrics(prev, curr, triplets, runs, cfg);
        double cr = static_cast<double>(m.raw_bits) / static_cast<double>(m.carle_bits);

        std::cout << "    {\n";
        std::cout << "      \"t\": " << t << ",\n";
        std::cout << "      \"raw_bits\": " << m.raw_bits << ",\n";
        std::cout << "      \"carle_bits\": " << m.carle_bits << ",\n";
        std::cout << "      \"intra_bits\": " << m.intra_bits << ",\n";
        std::cout << "      \"triplets_count\": " << m.num_triplets << ",\n";
        std::cout << "      \"delta_pix_pct\": " << (m.delta_pix * 100.0) << ",\n";
        std::cout << "      \"mean_run\": " << m.mean_run_length << ",\n";
        std::cout << "      \"cr\": " << cr << ",\n";
        std::cout << "      \"miou\": " << miou << ",\n";

        auto print_vec = [](const char* name, const std::vector<uint8_t>& v, bool comma) {
            std::cout << "      \"" << name << "\": [";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << static_cast<int>(v[i]);
            }
            std::cout << "]" << (comma ? "," : "") << "\n";
        };
        print_vec("prev", prev, true);
        print_vec("curr", curr, true);
        print_vec("diff", diff, true);
        print_vec("recon", rx_map, true);

        std::cout << "      \"sample_triplets\": [";
        const size_t limit = std::min<size_t>(6, triplets.size());
        for (size_t k = 0; k < limit; ++k) {
            if (k > 0) std::cout << ",";
            std::cout << "[" << triplets[k].start_index << "," << triplets[k].length << "," << static_cast<int>(triplets[k].label) << "]";
        }
        std::cout << "]\n";
        std::cout << "    }" << (t + 1 < num_frames - 1 ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
