// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#include "encoder.h"
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Input: float32 mono 16 kHz plus lookahead. Output: milliseconds + 4096 floats per frame.
int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: test_encoder encoder.gguf input.f32 output.f32\n";
        return 2;
    }
    Encoder encoder(argv[1]);
    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    std::array<float, 1480> pcm{};
    std::array<float, 4096> y{}, first{};
    if (!in || !out) return 2;
    bool wrote = false;
    while (in.read(reinterpret_cast<char *>(pcm.data()), sizeof(pcm))) {
        const auto start = std::chrono::steady_clock::now();
        encoder.step(pcm.data(), y.data());
        float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (!wrote) first = y;
        for (float v : y) {
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite encoder output");
        }
        out.write(reinterpret_cast<const char *>(&ms), sizeof(ms));
        out.write(reinterpret_cast<const char *>(y.data()), sizeof(y));
        wrote = true;
        in.seekg(-200 * std::streamoff(sizeof(float)), std::ios::cur);
    }
    if (!wrote || !out) return 1;
    in.clear();
    in.seekg(0);
    in.read(reinterpret_cast<char *>(pcm.data()), sizeof(pcm));
    encoder.reset();
    encoder.step(pcm.data(), y.data());
    for (size_t i = 0; i < y.size(); ++i) {
        if (std::abs(first[i] - y[i]) > 1e-5f) throw std::runtime_error("Encoder reset mismatch");
    }
}
