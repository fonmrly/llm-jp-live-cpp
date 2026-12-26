// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#pragma once

#include <memory>
#include <string>

class Mimi {
public:
    explicit Mimi(const std::string &gguf_path);
    ~Mimi();

    void reset();
    // One 80 ms frame. The eight simultaneous codes are in [0, 2048).
    void step(const int *codes8, float *pcm1920);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
