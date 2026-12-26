// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#pragma once

#include <memory>
#include <string>

// Incremental Whisper large-v3 + LLM-jp-Live layer mixer and connector.
class Encoder {
public:
    explicit Encoder(const std::string &gguf_path);
    ~Encoder();
    void reset();
    // 16 kHz mono. Advance by 1280 samples, supplying 200 more as lookahead.
    void step(const float *pcm1480, float *out4096);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
