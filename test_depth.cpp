// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
// test_depth <depth.gguf> <input.f32> <output.bin> [iterations]
#include "depth.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char ** argv) try {
    if (argc != 4 && argc != 5) {
        throw std::runtime_error("Usage: test_depth depth.gguf input.f32 output.bin [iterations]");
    }
    Depth depth(argv[1]);
    const int iters = argc == 5 ? std::stoi(argv[4]) : 100;
    if (iters <= 0) {
        throw std::runtime_error("Iterations must be positive");
    }
    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    float x[8192], logits[8 * 2048];
    int codes[8];
    std::mt19937 rng(1234);
    int seen = 0;
    while (in.read(reinterpret_cast<char *>(x), sizeof(x))) {
        for (float temp : {0.0f, 0.8f}) {
            auto duplicate = rng;
            float u[8];
            for (auto & draw : u) {
                draw = std::generate_canonical<float, 24>(duplicate);
            }
            depth.step(x, x + 4096, codes, rng, temp);
            depth.last_logits(logits);
            out.write(reinterpret_cast<const char *>(codes), sizeof(codes));
            out.write(reinterpret_cast<const char *>(u), sizeof(u));
            out.write(reinterpret_cast<const char *>(logits), sizeof(logits));
        }
        ++seen;
    }
    if (!seen || in.gcount() != 0 || !out.flush()) {
        throw std::runtime_error("Invalid input or failed write");
    }

    using clock = std::chrono::steady_clock;
    std::vector<double> dt;
    double sum = 0;
    for (int i = 0; i < iters; ++i) {
        const auto start = clock::now();
        depth.step(x, x + 4096, codes, rng);
        dt.push_back(std::chrono::duration<double, std::milli>(clock::now() - start).count());
        sum += dt.back();
    }
    std::sort(dt.begin(), dt.end());
    std::cout << "Depth Metal frames=" << iters << " mean_ms=" << sum / iters
              << " p50_ms=" << dt[iters / 2] << " p95_ms=" << dt[iters * 95 / 100]
              << " max_ms=" << dt.back() << "\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
