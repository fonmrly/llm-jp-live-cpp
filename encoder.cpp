// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#include "encoder.h"

#include <ggml-cpp.h>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
constexpr int hop = 1280, look = 200, piece = 375, overlap = 37;
constexpr int fft = 400, bins = 201, mels = 128;
constexpr int dim = 1280, heads = 20, dh = 64, layers = 32;
constexpr int cache_size = 1536;  // round 1500 positions up for Metal flash attention
using Tensor = ggml_tensor *;

// The graphs use the same KV cache. Ordinary steps decode one block, and the
// first step of each later piece prefills the overlap and decodes in one pass.
struct Graph {
    ggml_context_ptr storage;
    ggml_gallocr_ptr allocator;
    ggml_cgraph *gf = nullptr;
    Tensor features, conv_mask, positions, attn_mask, output;
    std::vector<ggml_fp16_t> mask;
    std::vector<int32_t> indices;
    std::vector<float> padding;
};

template <typename T>
void set_input(Tensor t, const std::vector<T> &data) {
    if (ggml_nbytes(t) != sizeof(T) * data.size()) {
        throw std::runtime_error("Incorrect streaming encoder input size");
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}
} // namespace

struct Encoder::Impl {
    ggml_backend_ptr gpu;
    ggml_context_ptr weights, kv;
    ggml_backend_buffer_ptr weight_buffer, kv_buffer;
    std::array<Tensor, layers> keys{}, values{};
    std::array<float, layers + 1> mix{};
    float scale;
    Graph step_graph, prefix_graph;

    // Audio retained for the current 30 s piece and the next piece's overlap.
    std::vector<float> pcm, spectra, filters, dft, mel, signal, power, features;
    int frame = 0, computed = 0;
    float running_max = -10.0f;

    Tensor weight(const std::string &name) const {
        Tensor t = ggml_get_tensor(weights.get(), name.c_str());
        if (!t) throw std::runtime_error("Missing encoder tensor " + name);
        return t;
    }

    void get_float(const std::string &name, float *data, size_t count) const {
        Tensor t = weight(name);
        if (t->type != GGML_TYPE_F32 || ggml_nbytes(t) != count * sizeof(float)) {
            throw std::runtime_error("Invalid encoder tensor " + name);
        }
        ggml_backend_tensor_get(t, data, 0, ggml_nbytes(t));
    }

    explicit Impl(const std::string &path) : pcm(piece * hop + look), filters(bins * mels),
                                            dft(2 * bins * fft), mel((piece * 8 + 3) * mels) {
        gpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
        if (!gpu) throw std::runtime_error("No GPU backend available for Whisper");
        ggml_context *ctx = nullptr;
        gguf_context_ptr meta(gguf_init_from_file(path.c_str(), {true, &ctx}));
        weights.reset(ctx);
        if (!meta || !weights) throw std::runtime_error("Cannot load " + path);
        weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), gpu.get()));
        if (!weight_buffer) throw std::runtime_error("Cannot allocate encoder weights");
        ggml_backend_buffer_set_usage(weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream file(path, std::ios::binary);
        std::vector<char> tmp;
        for (int i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
            Tensor t = weight(gguf_get_tensor_name(meta.get(), i));
            file.seekg(gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), i));
            tmp.resize(ggml_nbytes(t));
            if (!file.read(tmp.data(), tmp.size())) throw std::runtime_error("Short read in " + path);
            ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
        }
        get_float("mix", mix.data(), mix.size());
        get_float("scale", &scale, 1);
        get_float("filters", filters.data(), filters.size());
        std::array<float, fft> window{};
        get_float("window", window.data(), fft);
        // Windowed DFT basis for Accelerate. Only the real signal's nonnegative
        // frequencies are needed. Compute all hops of one call in a single GEMM.
        for (int k = 0; k < bins; ++k) {
            for (int s = 0; s < fft; ++s) {
                const double phase = (2.0 * std::acos(-1.0) / fft) * k * s;
                dft[k * fft + s] = std::cos(phase) * window[s];
                dft[(k + bins) * fft + s] = std::sin(phase) * window[s];
            }
        }

        kv.reset(ggml_init({2 * layers * ggml_tensor_overhead(), nullptr, true}));
        for (int i = 0; i < layers; ++i) {
            keys[i]   = ggml_new_tensor_2d(kv.get(), GGML_TYPE_F16, dim, cache_size);
            values[i] = ggml_new_tensor_2d(kv.get(), GGML_TYPE_F16, dim, cache_size);
        }
        kv_buffer.reset(ggml_backend_alloc_ctx_tensors(kv.get(), gpu.get()));
        if (!kv_buffer) throw std::runtime_error("Cannot allocate Whisper KV cache");
        ggml_backend_buffer_clear(kv_buffer.get(), 0);
        build(step_graph, 1);
        build(prefix_graph, overlap + 1);

        // Compile both kernel shapes before I/O. Otherwise the first rollover
        // at 30 s can stall audio for a full frame on a cold Metal cache.
        std::array<float, hop + look> silence{};
        std::array<float, 4096> discard{};
        frame = piece;
        step(silence.data(), discard.data());
        step(silence.data(), discard.data());
        reset();
    }

    void build(Graph &g, int blocks) {
        constexpr int nodes = 4096;
        const size_t budget = ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead();
        g.storage.reset(ggml_init({budget, nullptr, true}));
        auto *c = g.storage.get();
        g.gf = ggml_new_graph_custom(c, nodes, false);
        const int n = 4 * blocks;
        const int length = blocks == 1 ? cache_size : 256;
        auto input = [&](ggml_type type, int x, int y) {
            Tensor t = ggml_new_tensor_2d(c, type, x, y);
            ggml_set_input(t);
            return t;
        };
        auto norm = [&](Tensor h, const std::string &name) {
            Tensor x = ggml_norm(c, h, 1e-5f);
            return ggml_add(c, ggml_mul(c, x, weight(name + ".weight")), weight(name + ".bias"));
        };
        auto dense = [&](Tensor h, const std::string &name) {
            return ggml_add(c, ggml_mul_mat(c, weight(name + ".weight"), h), weight(name + ".bias"));
        };
        auto mix_last = [&](Tensor h, int layer) {
            auto *tail = ggml_view_1d(c, h, 4 * dim, (n - 4) * h->nb[1]);
            return ggml_scale(c, tail, mix[layer]);
        };

        g.features  = input(GGML_TYPE_F32, 3 * mels, n * 2 + 1);
        g.conv_mask = input(GGML_TYPE_F32, 1, n * 2 + 1);
        g.positions = input(GGML_TYPE_I32, n, 1);
        g.attn_mask = input(GGML_TYPE_F16, length, n);
        g.padding.resize(n * 2 + 1, 1.0f);
        g.indices.resize(n);
        g.mask.resize(n * length);
        // conv1 consumes one preceding sample to form the left side of conv2.
        // At piece start its missing activation is zero, including after bias.
        Tensor x = ggml_gelu_erf(c, dense(g.features, "conv1"));
        x = ggml_mul(c, x, g.conv_mask);
        x = ggml_cont(c, ggml_view_2d(c, x, 3 * dim, n, 2 * x->nb[1], 0));
        x = ggml_gelu_erf(c, dense(x, "conv2"));
        Tensor h = ggml_add(c, x, ggml_get_rows(c, weight("positions"), g.positions));
        Tensor sum = mix_last(h, 0);
        for (int i = 0; i < layers; ++i) {
            const std::string l = "layers." + std::to_string(i) + ".";
            x = norm(h, l + "self_attn_layer_norm");
            Tensor qkv = dense(x, l + "qkv");
            auto cached = [&](Tensor cache, int offset) {
                Tensor rows = ggml_view_2d(c, qkv, dim, n, qkv->nb[1], offset * dim * sizeof(float));
                Tensor stored = ggml_set_rows(c, cache, rows, g.positions);
                return ggml_view_3d(c, stored, dh, length, heads,
                                    stored->nb[1], dh * stored->nb[0], 0);
            };
            Tensor q = ggml_view_3d(c, qkv, dh, n, heads, qkv->nb[1], dh * qkv->nb[0], 0);
            Tensor k = cached(keys[i], 1), v = cached(values[i], 2);
            Tensor attn = ggml_flash_attn_ext(c, q, k, v, g.attn_mask, 1.0f / std::sqrt(float(dh)), 0, 0);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            Tensor joined = ggml_reshape_2d(c, attn, dim, n);
            h = ggml_add(c, dense(joined, l + "self_attn.out_proj"), h);
            x = norm(h, l + "final_layer_norm");
            x = ggml_gelu_erf(c, dense(x, l + "fc1"));
            h = ggml_add(c, dense(x, l + "fc2"), h);
            if (i == layers - 1) h = norm(h, "layer_norm");
            sum = ggml_add(c, sum, mix_last(h, i + 1));
            ggml_build_forward_expand(g.gf, sum);
        }
        x = norm(sum, "connector.in_norm");
        x = ggml_gelu_erf(c, dense(x, "connector.inp"));
        x = ggml_rms_norm(c, dense(x, "connector.out"), 1e-6f);
        g.output = ggml_sub(c, ggml_scale(c, x, scale), weight("ucenter"));
        ggml_set_output(g.output);
        ggml_build_forward_expand(g.gf, g.output);
        g.allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu.get())));
        if (!ggml_gallocr_alloc_graph(g.allocator.get(), g.gf)) {
            throw std::runtime_error("Cannot allocate streaming Whisper graph");
        }
    }

    void front(int first, int blocks) {
        // Reflect PCM at the 30 s piece edges. STFT hops include one lookahead
        // bin for conv1. The log-mel floor is causal per hop, not per block.
        const int hi = std::min((first + blocks) * 8 + 1, 8 * piece);
        const int count = hi - computed;
        signal.resize(count * fft);
        spectra.resize(count * bins * 2);
        power.resize(count * bins);
        for (int t = 0; t < count; ++t) {
            for (int s = 0; s < fft; ++s) {
                int j = std::abs((computed + t) * 160 + s - look);
                if (j >= piece * hop) j = 2 * piece * hop - 2 - j;
                signal[t * fft + s] = pcm[j];
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, 2 * bins, fft, 1,
                    signal.data(), fft, dft.data(), fft, 0, spectra.data(), 2 * bins);
        for (int t = 0; t < count; ++t) {
            const float *r = spectra.data() + t * 2 * bins;
            for (int k = 0; k < bins; ++k) {
                power[t * bins + k] = r[k] * r[k] + r[k + bins] * r[k + bins];
            }
        }
        // Two left padding rows and one right padding row stay zero.
        float *dest = mel.data() + (computed + 2) * mels;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, mels, bins, 1,
                    power.data(), bins, filters.data(), mels, 0, dest, mels);
        for (int t = 0; t < count; ++t, dest += mels) {
            for (int k = 0; k < mels; ++k) {
                dest[k] = std::log10(std::max(dest[k], 1e-10f));
                running_max = std::max(running_max, dest[k]);
            }
            for (int k = 0; k < mels; ++k) {
                dest[k] = 0.25f * (std::max(dest[k], running_max - 8.0f) + 4.0f);
            }
        }
        computed = hi;
        features.resize((blocks * 8 + 1) * 3 * mels);
        for (int t = 0; t <= blocks * 8; ++t) {
            std::copy_n(mel.data() + (first * 8 + t) * mels, 3 * mels,
                        features.data() + t * 3 * mels);
        }
    }

    void reset() {
        frame = computed = 0;
        running_max = -10.0f;
    }

    void step(const float *audio, float *out) {
        const bool restart = frame == piece;
        if (restart) {
            std::memmove(pcm.data(), pcm.data() + (piece - overlap) * hop, overlap * hop * sizeof(float));
            reset();
            frame = overlap;
        }
        std::copy_n(audio, hop + look, pcm.data() + frame * hop);
        const int first = restart ? 0 : frame;
        const int blocks = frame + 1 - first;
        front(first, blocks);
        Graph &g = restart ? prefix_graph : step_graph;
        g.padding[0] = first == 0 ? 0.0f : 1.0f;
        std::iota(g.indices.begin(), g.indices.end(), 4 * first);
        const int length = g.attn_mask->ne[0];
        for (int i = 0; i < blocks * 4; ++i) {
            const int valid = 4 * (first + i / 4 + 1);
            auto row = g.mask.begin() + i * length;
            std::fill_n(row, valid, ggml_fp32_to_fp16(0.0f));
            std::fill(row + valid, row + length, ggml_fp32_to_fp16(-INFINITY));
        }
        set_input(g.features, features);
        set_input(g.conv_mask, g.padding);
        set_input(g.positions, g.indices);
        set_input(g.attn_mask, g.mask);
        if (ggml_backend_graph_compute(gpu.get(), g.gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Whisper graph failed");
        }
        ggml_backend_tensor_get(g.output, out, 0, 4096 * sizeof(float));
        ++frame;
    }
};

Encoder::Encoder(const std::string &path) : impl(std::make_unique<Impl>(path)) {}
Encoder::~Encoder() = default;
void Encoder::reset() { impl->reset(); }
void Encoder::step(const float *pcm1480, float *out4096) { impl->step(pcm1480, out4096); }
