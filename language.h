// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#pragma once
#include <array>
#include <memory>
#include <string>

constexpr int dim = 4096, vocab_size = 196608;
constexpr int bos = 1, ret = 2, epad = 14, pad = 15;
using Embedding = std::array<float,dim>;

class Language {
public:
    Language(const std::string &root, const std::string &file);
    ~Language();
    void reset(unsigned seed);
    void embed(int token, float *out) const;
    std::string piece(int token) const;
    int sample(bool voiced);
    void advance(const float *text, const float *audio, const int *codes);
    const float *logits() const;
    const float *readout() const;
private:
    struct State;
    std::unique_ptr<State> s;
};
