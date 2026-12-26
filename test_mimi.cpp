// SPDX-License-Identifier: Apache-2.0
// Test driver for test_mimi.py. Input is row-major int32 codes, output F32 mono.
#include "mimi.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: test-mimi mimi.gguf codes.i32 audio.f32\n";
        return 1;
    }
    llama_backend_init();
    {
        Mimi mimi(argv[1]);
        std::ifstream input(argv[2], std::ios::binary);
        std::ofstream output(argv[3], std::ios::binary);
        std::array<int, 8> codes{}, first_codes{};
        std::array<float, 1920> pcm{}, first_pcm{};
        std::vector<double> ms;
        while (input.read(reinterpret_cast<char *>(codes.data()), sizeof(codes))) {
            auto start = std::chrono::steady_clock::now();
            mimi.step(codes.data(), pcm.data());
            auto elapsed = std::chrono::steady_clock::now() - start;
            ms.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
            if (ms.size() == 1) {
                first_codes = codes;
                first_pcm = pcm;
            }
            output.write(reinterpret_cast<const char *>(pcm.data()), sizeof(pcm));
        }
        if (!output || ms.size() < 2 || input.gcount() != 0) {
            return 2;
        }
        mimi.reset();
        mimi.step(first_codes.data(), pcm.data());
        for (size_t i = 0; i < pcm.size(); ++i) {
            if (!std::isfinite(pcm[i]) || std::abs(pcm[i] - first_pcm[i]) > 1e-5f) {
                std::cerr << "Mimi reset failed at " << i << ": " << pcm[i] << " vs " << first_pcm[i] << "\n";
                return 3;
            }
        }
        std::cout << "reset=ok frames=" << ms.size() << " cold_ms=" << ms.front();
        ms.erase(ms.begin());
        std::sort(ms.begin(), ms.end());
        std::cout << " mean_ms=" << std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size()
                  << " p50_ms=" << ms[ms.size()/2] << " p95_ms=" << ms[ms.size()*95/100]
                  << " max_ms=" << ms.back() << "\n";
    }
    llama_backend_free();
}
