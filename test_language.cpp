// SPDX-License-Identifier: Apache-2.0
// LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
#include "language.h"
#include "llama.h"
#include <fstream>
#include <iostream>
#include <stdexcept>

// Teacher forcing for comparison with the official PyTorch modules.
int main(int argc, char **argv) {
    if (argc!=5) {
        std::cerr<<"usage: test_language MODEL_DIR MODEL_NAME INPUT.bin OUTPUT.bin\n";
        return 2;
    }
    llama_backend_init();
    {
        Language llm(argv[1], argv[2]);
        llm.reset(0);
        std::ifstream input(argv[3],std::ios::binary);
        std::ofstream output(argv[4],std::ios::binary);
        if (!input || !output) throw std::runtime_error("cannot open fixture");
        for (;;) {
            output.write((char*)llm.logits(),sizeof(float)*vocab_size);
            output.write((char*)llm.readout(),sizeof(float)*dim);
            int token, codes[8];
            Embedding a,e;
            if (!input.read((char*)&token,sizeof(token))) break;
            if (!input.read((char*)codes,sizeof(codes)) || !input.read((char*)a.data(),sizeof(a)))
                throw std::runtime_error("short fixture");
            llm.embed(token,e.data());
            llm.advance(e.data(),a.data(),codes);
        }
    }
    llama_backend_free();
}
