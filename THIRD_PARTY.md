# Sources, changes and distribution

This repository distributes source code and notices. It contains no model weights, upstream checkouts, Python packages, executable files built from C++, audio or generated tensors. [Apache-2.0](LICENSE) applies to the original work in this port. Third-party material retains its own terms.

## Inference code

* [LLM-jp-Live-v1 at 7b20c69](https://github.com/llm-jp/llm-jp-live-v1/tree/7b20c69805e755bdb8e833b9edeb177d976cdb4f) · [Apache-2.0](https://github.com/llm-jp/llm-jp-live-v1/blob/7b20c69805e755bdb8e833b9edeb177d976cdb4f/LICENSE). This port adapts the block-causal encoder, policy, text/audio embeddings, readout, depth sampling and frame alignment from `llmjp_live/{audio,model,policy,session,stream}.py` to C++ and GGML. The converters transform layouts and merge the adapter. The tests import the original modules with CPU buffers in place of CUDA graph capture. The original [NOTICE](NOTICE) is preserved with a port addendum. Its descriptions of web functionality refer to upstream.
* [llama.cpp at 525dba5](https://github.com/ggml-org/llama.cpp/tree/525dba5653262812d0a607e9ef1d81a9c74a2fee) · [MIT](licenses/llama.cpp.txt). Linked locally for libllama, GGML and mtmd. `depth.cpp` adapts the Moshi and Qwen3-TTS generation graphs in `tools/mtmd/models` to eight independently weighted steps. `mimi.cpp` connects the Moshi generation graph to a decoder-only model and streaming state. `convert_mimi.py` calls and adapts `conversion/moshi.py` for eight codebooks. Keep the MIT notice for adapted portions. Conversion also imports [gguf-py](licenses/gguf-py.txt) (MIT) from that checkout. The CLI includes [nlohmann/json 3.12.0](licenses/nlohmann-json.txt) (MIT) from the same revision.
* [Moshi 0.1.0](https://pypi.org/project/moshi/0.1.0/) · MIT. Reference tests only. Its wheel contains `LICENSE` and `LICENSE.audiocraft` (Meta, MIT). The original upstream notice also credits Kyutai. No Moshi server or client is used.

Keep the Apache license, relevant notices and attribution with redistributed source or derivatives, identify changed files and preserve third-party license texts as applicable. MIT requires retaining its copyright and permission notices in copies or substantial portions. See [Apache section 4](https://www.apache.org/licenses/LICENSE-2.0) for the full redistribution conditions.

## Model downloads

`download.py` reads the pinned [Live configuration](https://huggingface.co/llm-jp/llm-jp-live-v1/blob/1999173fbc64b0f017854d107ec3a9cf4c08bf2a/config.json). The links below identify the exact model cards. Review them before downloading or using the checkpoints.

| Source | Terms at the selected revision | Local processing |
| --- | --- | --- |
| [LLM-jp-Live-v1](https://huggingface.co/llm-jp/llm-jp-live-v1/blob/1999173fbc64b0f017854d107ec3a9cf4c08bf2a/README-en.md) | [Apache-2.0](https://huggingface.co/llm-jp/llm-jp-live-v1/blob/1999173fbc64b0f017854d107ec3a9cf4c08bf2a/LICENSE) with [third-party notices](https://huggingface.co/llm-jp/llm-jp-live-v1/blob/1999173fbc64b0f017854d107ec3a9cf4c08bf2a/NOTICE) | Convert connector, feedback and Depth weights. Merge trained rsLoRA and PAD/EPAD rows. Parts of Depth and the audio embeddings were initialized from Kyutai weights and further trained by LLM-jp. |
| [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct/blob/098f2b2cf33021eba19a6d3582aa3d071ccc0aff/README.md) | Apache-2.0 | Merge in FP32, reorder Q/K, export F16 and quantize to Q4_K_M with Q8_0 token embeddings and output. |
| [OpenAI Whisper large-v3](https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/README.md) | Apache-2.0 per this Hugging Face revision | Export encoder and feature extraction data for block-causal inference. |
| [Kyutai Moshi / Mimi](https://huggingface.co/kyutai/moshiko-pytorch-bf16/blob/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289/README.md) | Copyright Kyutai, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Download only `tokenizer-e351c8d8-checkpoint125.safetensors`. Extract the decoder, fold codebook statistics, select eight codebooks and change precision/layout. |

The Kyutai card discusses downstream use of Mimi and describes the model as research only under *Out-of-Scope Use*. Review that guidance separately from the CC BY grant, especially before deployment. This port makes no determination about commercial use or redistribution of a particular merged checkpoint. If sharing covered material, retain attribution, the source and license links, prior modification history and applicable notices, describe your changes and avoid implying endorsement. See the [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en). The Live download includes its own LICENSE and NOTICE. Keep them with the model. Do not assume the code license alone covers generated GGUF files.

Use consented audio. Avoid impersonation, fraud, high-stakes decisions and inferring personal attributes. Outputs may be incorrect, biased or offensive.

## Locally built or installed dependencies

* Apple supplies Metal, Accelerate, CoreFoundation and AudioToolbox with the platform. This repository does not distribute Apple frameworks, SDKs or system voices.
* For binary distribution, review the exact build and the pinned [vendor tree](https://github.com/ggml-org/llama.cpp/tree/525dba5653262812d0a607e9ef1d81a9c74a2fee/vendor). The mtmd build references Wuffs (MIT/Apache-2.0), miniaudio (public domain or MIT-0), sheredom subprocess (Unlicense) and the hash library (xxHash BSD-2-Clause, rotate-bits MIT, public-domain SHA implementations). Preserve embedded notices including those in GGML sources. The build also produces a local `llama-quantize` tool. Review its dependencies separately before shipping any binaries.
* [Python dependencies](requirements.txt) are fetched for conversion and tests. Transformers, safetensors, tokenizers, sentencepiece and huggingface_hub use Apache-2.0. PyTorch, NumPy and SciPy include BSD and other third-party terms. SoundFile is BSD-3-Clause and its wheel may include LGPL-licensed libsndfile. Other packages include MIT, BSD, MPL, PSF and additional licenses. Consult the installed distributions’ metadata, license files and bundled library notices before redistributing any Python environment. This project ships none.
