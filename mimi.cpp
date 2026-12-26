// SPDX-License-Identifier: Apache-2.0 AND MIT
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#include "mimi.h"

#include "models/models.h"  // llama.cpp/tools/mtmd, pinned in the build
#include "ggml-cpp.h"

#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

void load_decoder(mtmd_model &m, const std::string &path, ggml_backend_t backend) {
    ggml_context *ctx = nullptr;
    gguf_context_ptr file(gguf_init_from_file(path.c_str(), {true, &ctx}));
    m.ctx_data.reset(ctx);
    if (!file || !ctx) {
        throw std::runtime_error("Mimi: cannot read " + path);
    }
    auto get = [&](const std::string &key, ggml_type type, int ne0, int ne1 = 1, int ne2 = 1) {
        const std::string name = "a.gen.wav." + key;
        ggml_tensor *t = ggml_get_tensor(ctx, name.c_str());
        if (!t || t->type != type || t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != ne2 || t->ne[3] != 1) {
            throw std::runtime_error("Mimi: missing or incompatible tensor " + name);
        }
        return t;
    };

    m.modality = MTMD_MODALITY_GEN_AUDIO;
    m.proj_type = PROJECTOR_TYPE_MOSHI_GEN;
    auto &h = m.hparams;
    h.patch_size = 1;
    h.audio_sample_rate = 24000;
    h.seanet_ratios = {4, 5, 6, 8};
    h.seanet_n_stage = int(h.seanet_ratios.size());
    h.mimi_downsample = 2;
    h.mimi_tfm_context = 250;
    h.rope_theta = 10000.0f;

    auto &q = m.c2w;
    q.quant_first_cb_w = get("quant.first.codebook.weight", GGML_TYPE_F32, 256, 2048);
    q.quant_rest_cb_w = get("quant.rest.codebook.weight", GGML_TYPE_F32, 256, 2048, 7);
    q.quant_first_out_w = get("quant.first.out_proj.weight", GGML_TYPE_F32, 256, 512);
    q.quant_rest_out_w = get("quant.rest.out_proj.weight", GGML_TYPE_F32, 256, 512);
    m.gen_upsample_w = get("upsample.weight", GGML_TYPE_F16, 4, 1, 512);
    m.gen_tfm_layers.resize(mtmd_graph_moshi_gen::mimi_n_layer);
    for (size_t i = 0; i < m.gen_tfm_layers.size(); ++i) {
        auto &l = m.gen_tfm_layers[i];
        const auto p = "tfm.blk." + std::to_string(i) + ".";
        l.ln_1_w    = get(p + "ln1.weight",      GGML_TYPE_F32, 512);
        l.ln_1_b    = get(p + "ln1.bias",        GGML_TYPE_F32, 512);
        l.q_w       = get(p + "attn_q.weight",   GGML_TYPE_F16, 512, 512);
        l.k_w       = get(p + "attn_k.weight",   GGML_TYPE_F16, 512, 512);
        l.v_w       = get(p + "attn_v.weight",   GGML_TYPE_F16, 512, 512);
        l.o_w       = get(p + "attn_out.weight", GGML_TYPE_F16, 512, 512);
        l.ls_1_w    = get(p + "ls1.weight",      GGML_TYPE_F32, 512);
        l.ln_2_w    = get(p + "ln2.weight",      GGML_TYPE_F32, 512);
        l.ln_2_b    = get(p + "ln2.bias",        GGML_TYPE_F32, 512);
        l.ff_up_w   = get(p + "ffn_up.weight",   GGML_TYPE_F16, 512, 2048);
        l.ff_down_w = get(p + "ffn_down.weight", GGML_TYPE_F16, 2048, 512);
        l.ls_2_w    = get(p + "ls2.weight",      GGML_TYPE_F32, 512);
    }

    auto &s = m.seanet;
    s.conv_in_w = get("seanet.conv_in.weight", GGML_TYPE_F16, 7, 512, 1024);
    s.conv_in_b = get("seanet.conv_in.bias", GGML_TYPE_F32, 1024);
    s.conv_out_w = get("seanet.conv_out.weight", GGML_TYPE_F16, 3, 64, 1);
    s.conv_out_b = get("seanet.conv_out.bias", GGML_TYPE_F32, 1);
    s.stages.resize(h.seanet_n_stage);
    for (int i = 0; i < h.seanet_n_stage; ++i) {
        const auto p = "seanet.blk." + std::to_string(i) + ".";
        const int c = 512 >> i;
        const int stride = h.seanet_ratios[h.seanet_n_stage - 1 - i];
        auto &b = s.stages[i];
        b.scale_conv_w = get(p + "scale_conv.weight", GGML_TYPE_F16, stride * 2, c, 2 * c);
        b.scale_conv_b = get(p + "scale_conv.bias", GGML_TYPE_F32, c);
        b.res_conv1_w  = get(p + "res_conv1.weight", GGML_TYPE_F16, 3, c, c / 2);
        b.res_conv1_b  = get(p + "res_conv1.bias", GGML_TYPE_F32, c / 2);
        b.res_conv2_w  = get(p + "res_conv2.weight", GGML_TYPE_F16, 1, c / 2, c);
        b.res_conv2_b  = get(p + "res_conv2.bias", GGML_TYPE_F32, c);
    }

    m.buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!m.buf) {
        throw std::runtime_error("Mimi: cannot allocate weights");
    }
    ggml_backend_buffer_set_usage(m.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream stream(path, std::ios::binary);
    std::vector<char> bytes;
    for (auto *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const auto idx = gguf_find_tensor(file.get(), t->name);
        const auto offset = gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), idx);
        bytes.resize(ggml_nbytes(t));
        if (!stream.seekg(offset).read(bytes.data(), bytes.size())) {
            throw std::runtime_error("Mimi: truncated GGUF " + path);
        }
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
    }
}

}  // namespace

struct Mimi::Impl {
    mtmd_backends backends;
    mtmd_model model{};
    ggml_context_ptr shapes;
    std::unique_ptr<mtmd_subcontext> sub;
    mtmd_image_f32 img{};
    std::unique_ptr<mtmd_graph_moshi_gen> builder;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *codes = nullptr;
    ggml_tensor *pcm = nullptr;
    std::vector<ggml_tensor *> state;

    explicit Impl(const std::string &path)
        : backends(mtmd_select_device(true, nullptr), 4, 8192, nullptr, nullptr) {
        load_decoder(model, path, backends.backend);

        // GEN_WAV needs only the codebook count and embedding width from the
        // Depformer. Keep these as dimensions, without allocating duplicate weights.
        shapes.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
        model.gen_code_head_w = ggml_new_tensor_3d(shapes.get(), GGML_TYPE_F16, 1024, 2048, 8);
        model.gen_code_out_embd_w = ggml_new_tensor_3d(shapes.get(), GGML_TYPE_F16, 4096, 2049, 8);
        const mtmd_subctx_params options{MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        sub = std::make_unique<mtmd_subcontext>(model, backends, options);
        img.set_size({model.n_mmproj_embd(), 1}, true, true);
        graph = backends.alloc_graph([this] { return build(); });
        if (!graph) {
            throw std::runtime_error("Mimi: cannot allocate graph");
        }
    }

    ggml_cgraph *build() {
        builder.reset();
        builder = std::make_unique<mtmd_graph_moshi_gen>(
            sub.get(), img, MTMD_SUBCTX_GEN_PROCESS_GEN_WAV, false, 1, 0, 0.0f);
        auto *g = builder->build();
        auto lookup = [g](const std::string &name) {
            auto *t = ggml_graph_get_tensor(g, name.c_str());
            if (!t) {
                throw std::runtime_error("Mimi: missing mtmd node " + name);
            }
            return t;
        };
        codes = lookup("inp_codes");
        pcm = lookup("out_audio");
        if (ggml_nelements(codes) != 8 || ggml_nelements(pcm) != 1920) {
            throw std::runtime_error("Mimi: incompatible mtmd graph");
        }
        // A fixed one-frame graph can pass its KV and convolution tails straight
        // back to the next invocation on the device.
        state.clear();
        for (const auto &slot : list_pockettts_state_slots(model.hparams, model)) {
            auto *in = lookup("state_in_" + slot.name);
            auto *out = lookup("state_out_" + slot.name);
            state.push_back(in);
            ggml_build_forward_expand(g, ggml_cpy(builder->ctx0, out, in));
        }
        return g;
    }
};

Mimi::Mimi(const std::string &path) : impl(std::make_unique<Impl>(path)) {
    reset();
}

Mimi::~Mimi() = default;

void Mimi::reset() {
    for (auto *t : impl->state) {
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
}

void Mimi::step(const int *codes8, float *pcm1920) {
    static_assert(sizeof(int) == sizeof(int32_t));
    for (int i = 0; i < 8; ++i) {
        if (codes8[i] < 0 || codes8[i] >= 2048) {
            throw std::out_of_range("Mimi: invalid code");
        }
    }
    ggml_backend_tensor_set(impl->codes, codes8, 0, 8 * sizeof(int));
    if (ggml_backend_sched_graph_compute(impl->backends.sched.get(), impl->graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Mimi: GGML decode failed");
    }
    ggml_backend_tensor_get(impl->pcm, pcm1920, 0, 1920 * sizeof(float));
}
