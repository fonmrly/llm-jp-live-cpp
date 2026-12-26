// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#pragma once

#include <memory>
#include <random>
#include <string>

class Depth {
public:
    explicit Depth(const std::string & gguf_path);
    ~Depth();

    // Produces [semantic(t), acoustic_1(t-1), ..., acoustic_7(t-1)].
    void step(const float * readout4096, const float * text_emb4096, int * codes8,
              std::mt19937 & rng, float temp = 0.8f, int top_k = 250);

    // Diagnostics only: pre-sampling logits (8 x 2048) conditioned on the sampled prefix.
    void last_logits(float * out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
