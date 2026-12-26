// SPDX-License-Identifier: Apache-2.0 AND MIT
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
// LLM-jp-Live-v1: 8-step causal audio transformer on GGML Metal.
// Based on llama.cpp tools/mtmd/models/{moshi,qwen3tts-gen}.cpp (ggml authors, MIT).
// Unlike Hibiki, the first step uses a learned linear projection of a text embedding,
// and all eight steps have independent weights. No states persist across frames.
#include "depth.h"

#include <ggml-cpp.h>
#include <ggml-metal.h>

#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {
using Tensor = ggml_tensor *;
constexpr int dim = 1024, n_layer = 6, n_head = 16, head = dim / n_head;
constexpr int n_q = 8, card = 2048, hidden = 4096, n_ff = 2816;

Tensor input(ggml_context * c, int size) {
    auto * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, size);
    ggml_set_input(t);
    return t;
}

Tensor sample(ggml_context * c, Tensor logits, Tensor random, float temp, int top_k) {
    if (temp <= 0 || top_k == 1) {
        return ggml_argmax(c, logits);
    }
    // Draw from the CDF of the k highest logits. Clamp against round-off if
    // the final sum is just below 1.0. Only 8 sampled ids return to the CPU.
    auto * ids = ggml_argsort_top_k(c, logits, top_k);
    auto * values = ggml_get_rows(c, ggml_reshape_2d(c, logits, 1, card), ids);
    auto * scaled = ggml_scale(c, ggml_reshape_1d(c, values, top_k), 1.0f / temp);
    auto * cdf = ggml_cumsum(c, ggml_soft_max(c, scaled));
    auto * count = ggml_sum(c, ggml_step(c, ggml_sub(c, cdf, random)));
    auto * idx = ggml_clamp(c, ggml_scale_bias(c, count, -1.0f, float(top_k)), 0, float(top_k - 1));
    return ggml_get_rows(c, ggml_reshape_2d(c, ids, 1, top_k), ggml_cast(c, idx, GGML_TYPE_I32));
}

struct KV {
    Tensor keys = nullptr;
    Tensor values = nullptr;

    Tensor attend(ggml_context * c, Tensor qkv) {
        auto * q = ggml_view_1d(c, qkv, dim, 0);
        auto * k = ggml_view_1d(c, qkv, dim, dim * sizeof(float));
        auto * v = ggml_view_1d(c, qkv, dim, 2 * dim * sizeof(float));
        keys = keys ? ggml_concat(c, keys, k, 1) : k;
        values = values ? ggml_concat(c, values, v, 1) : v;
        const int64_t n = keys->ne[1];
        if (n == 1) {
            return v;
        }
        // One query per head attends only to the prefix generated so far.
        q = ggml_reshape_3d(c, q, head, 1, n_head);
        k = ggml_permute(c, ggml_reshape_3d(c, keys, head, n_head, n), 0, 2, 1, 3);
        v = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, values, head, n_head, n), 1, 2, 0, 3));
        auto * scores = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), nullptr, 1.f / std::sqrt(float(head)), 0.f);
        return ggml_reshape_1d(c, ggml_mul_mat(c, v, scores), dim);
    }
};
} // namespace

struct Depth::Impl {
    ggml_backend_ptr backend{ggml_backend_metal_init()};
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr data;
    ggml_context_ptr ctx;
    ggml_gallocr_ptr alloc;
    ggml_cgraph * graph = nullptr;
    Tensor readout = nullptr, text = nullptr, random = nullptr;
    std::array<Tensor, n_q> codes{}, logits{};
    float temperature = -1.0f;
    int k_limit = -1;

    explicit Impl(const std::string & path) {
        if (!backend) {
            throw std::runtime_error("Depth: Metal backend unavailable");
        }
        ggml_context * tensors = nullptr;
        gguf_context_ptr meta{gguf_init_from_file(path.c_str(), {true, &tensors})};
        weights.reset(tensors);
        if (!meta || !weights) {
            throw std::runtime_error("Depth: invalid GGUF: " + path);
        }
        data.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
        if (!data) {
            throw std::runtime_error("Depth: Metal weight allocation failed");
        }
        ggml_backend_buffer_set_usage(data.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream f(path, std::ios::binary);
        std::vector<char> chunk(2 * 1024 * 1024);
        for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); i++) {
            auto * t = ggml_get_tensor(weights.get(), gguf_get_tensor_name(meta.get(), i));
            f.seekg(gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), i));
            if (!t) {
                throw std::runtime_error("Depth: missing tensor in " + path);
            }
            for (size_t off = 0; off < ggml_nbytes(t); off += chunk.size()) {
                size_t len = std::min(ggml_nbytes(t) - off, chunk.size());
                if (!f.read(chunk.data(), len)) {
                    throw std::runtime_error("Depth: truncated tensor in " + path);
                }
                ggml_backend_tensor_set(t, chunk.data(), off, len);
            }
        }
    }

    Tensor weight(const std::string & name, int in, int out = 1) {
        Tensor t = ggml_get_tensor(weights.get(), name.c_str());
        if (!t || t->ne[0] != in || t->ne[1] != out || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->type != (out == 1 ? GGML_TYPE_F32 : GGML_TYPE_F16)) {
            throw std::runtime_error("Depth: missing or incompatible weight " + name);
        }
        return t;
    }

    void build(float temp, int top_k) {
        if (!std::isfinite(temp) || top_k < 1 || top_k > card) {
            throw std::invalid_argument("Depth: invalid temperature or top_k");
        }
        constexpr size_t cap = 4096;
        const size_t bytes = cap * ggml_tensor_overhead() + ggml_graph_overhead_custom(cap, false);
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ctx.reset(ggml_init({bytes, nullptr, true}));
        auto * c = ctx.get();
        graph = ggml_new_graph_custom(c, cap, false);
        readout = input(c, hidden);
        text = input(c, hidden);
        random = temp > 0 && top_k > 1 ? input(c, n_q) : nullptr;
        std::array<KV, n_layer> cache{};
        for (int k = 0; k < n_q; ++k) {
            const std::string id = std::to_string(k);
            Tensor prev;
            if (k == 0) {
                prev = ggml_add(c, ggml_mul_mat(c, weight("text.weight", hidden, dim), text), weight("text.bias", dim));
            } else {
                prev = ggml_get_rows(c, weight("prev." + id, dim, card + 1), codes[k - 1]);
            }
            Tensor x = ggml_add(c, ggml_mul_mat(c, weight("proj." + id, hidden, dim), readout), prev);
            for (int i = 0; i < n_layer; ++i) {
                const std::string p = "blk." + std::to_string(i) + ".";
                auto * norm = ggml_mul(c, ggml_rms_norm(c, x, 1e-8f), weight(p + "attn_norm", dim));
                auto * qkv = ggml_mul_mat(c, weight(p + "qkv." + id, dim, 3 * dim), norm);
                auto * attn = cache[i].attend(c, qkv);
                x = ggml_add(c, x, ggml_mul_mat(c, weight(p + "out." + id, dim, dim), attn));
                norm = ggml_mul(c, ggml_rms_norm(c, x, 1e-8f), weight(p + "ffn_norm", dim));
                auto * gate_up = ggml_mul_mat(c, weight(p + "gate_up." + id, dim, 2 * n_ff), norm);
                x = ggml_add(c, x, ggml_mul_mat(c, weight(p + "down." + id, n_ff, dim), ggml_swiglu(c, gate_up)));
            }
            logits[k] = ggml_mul_mat(c, weight("head." + id, dim, card), x);
            ggml_set_output(logits[k]);
            auto * u = random ? ggml_view_1d(c, random, 1, k * sizeof(float)) : nullptr;
            codes[k] = sample(c, logits[k], u, temp, top_k);
            ggml_set_output(codes[k]);
            ggml_build_forward_expand(graph, codes[k]);
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend.get(), node)) {
                throw std::runtime_error(std::string("Depth: Metal unsupported op ") + ggml_op_desc(node));
            }
        }
        if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) {
            throw std::runtime_error("Depth: graph allocation failed");
        }
        temperature = temp;
        k_limit = top_k;
    }
};

Depth::Depth(const std::string & path) : impl(std::make_unique<Impl>(path)) {}
Depth::~Depth() = default;

void Depth::step(const float * readout4096, const float * text_emb4096, int * codes8,
                 std::mt19937 & rng, float temp, int top_k) {
    auto & d = *impl;
    if (!d.graph || d.temperature != temp || d.k_limit != top_k) {
        d.build(temp, top_k);
    }
    ggml_backend_tensor_set(d.readout, readout4096, 0, hidden * sizeof(float));
    ggml_backend_tensor_set(d.text, text_emb4096, 0, hidden * sizeof(float));
    if (d.random) {
        float draws[n_q];
        for (auto & v : draws) {
            v = std::generate_canonical<float, 24>(rng);
        }
        ggml_backend_tensor_set(d.random, draws, 0, sizeof(draws));
    }
    if (ggml_backend_graph_compute(d.backend.get(), d.graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Depth: Metal compute failed");
    }
    for (int k = 0; k < n_q; ++k) {
        ggml_backend_tensor_get(d.codes[k], codes8 + k, 0, sizeof(int32_t));
        if (codes8[k] < 0 || codes8[k] >= card) {
            throw std::runtime_error("Depth: invalid code");
        }
    }
}

void Depth::last_logits(float * out) const {
    if (!impl->graph) {
        throw std::logic_error("Depth: no logits before first step");
    }
    for (int k = 0; k < n_q; ++k) {
        ggml_backend_tensor_get(impl->logits[k], out + card * k, 0, card * sizeof(float));
    }
}
