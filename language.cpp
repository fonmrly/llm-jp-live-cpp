// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#include "language.h"
#include "llama-cpp.h"
#include "llama-model.h"
#include "gguf.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
float inv_rms(const float *x) {
    float sq;
    vDSP_measqv(x, 1, &sq, dim);
    return 1.f / std::sqrt(sq + 1.e-6f);
}

void softmax(float *x, int n, float temp) {
    float mx, sum;
    vDSP_maxv(x, 1, &mx, n);
    float a = 1.f / temp, b = -mx / temp;
    vDSP_vsmsa(x, 1, &a, &b, x, 1, n);
    vvexpf(x, x, &n);
    vDSP_sve(x, 1, &sum, n);
    if (!(sum > 0) || !std::isfinite(sum)) throw std::runtime_error("invalid logits");
    vDSP_vsdiv(x, 1, &sum, x, 1, n);
}

// SamplePol with the released v1 defaults. Never gate model speech on input VAD.
struct Policy {
    std::mt19937 rng;
    std::vector<int> history;
    std::vector<float> p = std::vector<float>(vocab_size);
    std::vector<int> indices = std::vector<int>(vocab_size);
    int silence = 2, bc = 0;

    float draw() { return std::generate_canonical<float,24>(rng); }
    int content(const float *lg) {
        std::copy_n(lg, vocab_size, p.begin());
        p[pad] = p[epad] = -INFINITY;
        std::vector<int> cont;
        int n = int(history.size());
        for (int i = std::max(0,n-375); i < n; ++i) {
            int t = history[i];
            if (t == epad || t == pad || t == ret) continue;
            cont.push_back(t);
            if (i >= n-38) p[t] = lg[t] > 0 ? lg[t]/1.3f : lg[t]*1.3f;
        }
        for (size_t i=5; i<cont.size(); ++i) {
            if (std::equal(cont.end()-5,cont.end(),cont.begin()+i-5)) p[cont[i]] = -INFINITY;
        }
        softmax(p.data(), vocab_size, .7f);
        std::iota(indices.begin(),indices.end(),0);
        double sum = 0;
        int n_top = 0;
        auto higher = [this](int a,int b){ return p[a] > p[b]; };
        // Sort only the leading candidates, extending the prefix when necessary.
        for (int k=64; ; k=std::min(vocab_size,4*k)) {
            std::partial_sort(indices.begin()+n_top,indices.begin()+k,indices.end(),higher);
            while (n_top<k && sum<=.9) sum += p[indices[n_top++]];
            if (sum>.9 || k==vocab_size) break;
        }
        double u = draw()*sum;
        for (int i=0; i<n_top; ++i) if ((u-=p[indices[i]])<=0) return indices[i];
        return indices[n_top-1];
    }
    int sample(const float *lg, bool voiced) {
        silence = voiced ? 0 : silence+1;
        if (silence >= 2) bc = 0;
        int token = -1;
        if (history.empty() || history.back()!=epad) {
            std::copy_n(lg, vocab_size, p.begin());
            softmax(p.data(),vocab_size,1.f);
            float u = draw();
            if (bc>=1000000 || u<p[pad]) token = pad;
            else if (u<p[pad]+p[epad]) token = epad;
        }
        if (token < 0) {
            token = content(lg);
            if (silence<2) ++bc;
        }
        history.push_back(token);
        return token;
    }
};
}

struct Language::State {
    llama_model_ptr model;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;
    const ggml_tensor *emb = nullptr;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> aux{nullptr,ggml_free};
    const ggml_fp16_t *tables[8];
    float gate;
    float mix[17];
    const float *alpha, *head, *special;
    Embedding out;
    float *lg = nullptr;
    Policy pol;
    int position = 0;

    void decode(float *input) {
        auto *b = batch.get();
        llama_batch_ext_clear(b);
        if (llama_batch_ext_add_embd(b,0,{input,1,dim})!=0 ||
            !llama_batch_ext_set_pos(b,0,&position) ||
            !llama_batch_ext_set_output_logits(b,0,true) ||
            llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b)!=0)
            throw std::runtime_error("llama_process failed");
        ++position;
        lg = llama_get_logits_ith(ctx.get(), -1);
        float *last = llama_get_embeddings_ith(ctx.get(),-1);
        if (!lg || !last) throw std::runtime_error("missing logits or embeddings");
        for (int i=0;i<2;++i) {
            vDSP_dotpr(last,1,head+i*dim,1,lg+epad+i,dim);
        }
        out.fill(0);
        for (int i=0; i<17; ++i) {
            const float *x = i==16 ? last : llama_get_embeddings_layer_inp(ctx.get(),i+16);
            float scale = mix[i]*inv_rms(x);
            vDSP_vsma(x,1,&scale,out.data(),1,out.data(),1,dim);
        }
        float norm = inv_rms(out.data());
        for (int i=0;i<dim;++i) out[i] *= norm*alpha[i];
    }
};

Language::Language(const std::string &root, const std::string &file) : s(new State) {
    ggml_context *aux = nullptr;
    gguf_context *u = gguf_init_from_file((root+"/feedback.gguf").c_str(),{false,&aux});
    if (!u || !aux) throw std::runtime_error("cannot load feedback.gguf");
    s->aux.reset(aux);
    gguf_free(u);
    auto lookup = [aux](const std::string &name, int rows, int cols, ggml_type dtype) {
        auto *t = ggml_get_tensor(aux,name.c_str());
        if (!t || t->type!=dtype || t->ne[0]!=cols || t->ne[1]!=rows) throw std::runtime_error("invalid "+name);
        return t->data;
    };
    for (int k=0;k<8;++k)
        s->tables[k] = (ggml_fp16_t*)lookup("sysaudio.emb."+std::to_string(k)+".weight",2049,dim,GGML_TYPE_F16);
    s->alpha = (float*)lookup("readout.alpha",1,dim,GGML_TYPE_F32);
    s->head = (float*)lookup("tpad.head",2,dim,GGML_TYPE_F32);
    s->special = (float*)lookup("tpad.emb",2,dim,GGML_TYPE_F32);
    s->gate = *(float*)lookup("sysaudio.gate",1,1,GGML_TYPE_F32);
    std::copy_n((float*)lookup("readout.logits",1,17,GGML_TYPE_F32),17,s->mix);
    softmax(s->mix,17,1.f);
    auto p = llama_model_default_params();
    p.n_gpu_layers = 99;
    s->model.reset(llama_model_load_from_file((root+"/"+file).c_str(),p));
    if (!s->model || llama_model_n_embd(s->model.get())!=dim || llama_model_n_layer(s->model.get())!=32 ||
        llama_vocab_n_tokens(llama_model_get_vocab(s->model.get()))!=vocab_size)
        throw std::runtime_error("invalid LLM GGUF");
    s->emb = s->model->get_tensor("token_embd.weight");
    if (!s->emb || !ggml_get_type_traits(s->emb->type)->to_float)
        throw std::runtime_error("unsupported embedding format");
    auto c = llama_context_default_params();
    c.n_ctx = 9002;
    c.n_batch = c.n_ubatch = 1;
    c.embeddings = true;
    c.pooling_type = LLAMA_POOLING_TYPE_NONE;
    c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    c.no_perf = false;
    s->ctx.reset(llama_init_from_model(s->model.get(),c));
    if (!s->ctx) throw std::runtime_error("cannot initialize llama context");
    s->batch.reset(llama_batch_ext_init(s->ctx.get()));
    if (!s->batch) throw std::runtime_error("batch allocation failed");
    for (int i=16; i<32; ++i) llama_set_embeddings_layer_inp(s->ctx.get(),i,true);
}

Language::~Language() = default;
const float *Language::logits() const { return s->lg; }
const float *Language::readout() const { return s->out.data(); }
int Language::sample(bool voiced) { return s->pol.sample(s->lg,voiced); }

void Language::reset(unsigned seed) {
    s->pol = Policy{};
    s->pol.rng.seed(seed+7919);
    s->position = 0;
    llama_memory_clear(llama_get_memory(s->ctx.get()),false);
    Embedding e;
    embed(bos,e.data());
    s->decode(e.data());
}

void Language::embed(int token, float *out) const {
    if (token < 0 || token >= vocab_size) throw std::out_of_range("token");
    if (token==epad || token==pad) {
        std::copy_n(s->special+(token-epad)*dim,dim,out);
        return;
    }
    auto *t = s->emb;
    std::vector<uint8_t> row(t->nb[1]);
    ggml_backend_tensor_get(t,row.data(),token*t->nb[1],row.size());
    ggml_get_type_traits(t->type)->to_float(row.data(),out,dim);
}

std::string Language::piece(int token) const {
    if (token==pad || token==epad || token==ret) return "";
    auto *v = llama_model_get_vocab(s->model.get());
    std::string str(128,0);
    int n = llama_token_to_piece(v,token,str.data(),int(str.size()),1,true);
    if (n<0) {
        str.resize(-n);
        n = llama_token_to_piece(v,token,str.data(),int(str.size()),1,true);
    }
    if (n<0) throw std::runtime_error("token decode failed");
    str.resize(n);
    return str;
}

void Language::advance(const float *text, const float *audio, const int *codes) {
    Embedding x{}, row;
    for (int k=0;k<8;++k) {
        if (codes[k]<0 || codes[k]>=2048) throw std::out_of_range("code");
        ggml_fp16_to_fp32_row(s->tables[k]+dim*codes[k],row.data(),dim);
        for (int i=0;i<dim;++i) x[i] += row[i];
    }
    for (int i=0;i<dim;++i) x[i] = text[i]+audio[i]+s->gate*x[i];
    s->decode(x.data());
}
