# llm-jp-live-cpp

[日本語](README.ja.md) · [Measurements and tests](TESTING.md) · [Sources and licenses](THIRD_PARTY.md)

An **experimental, unofficial C++17 port** of [LLM-jp-Live-v1](https://github.com/llm-jp/llm-jp-live-v1) for Japanese full-duplex speech on Apple Silicon. It processes incoming speech while generating text and audio in 80 ms steps. Try a WAV file or drive the model from another process over standard input and output.

Inference runs locally with [llama.cpp](https://github.com/ggml-org/llama.cpp), GGML Metal, mtmd and Accelerate. There is no web server, microphone capture or playback device in this release. Python is used for conversion and tests. No additional training is needed.

## Quick start

Use an Apple Silicon Mac with Metal, Xcode Command Line Tools, Git, curl, CMake and CPython 3.13 on your PATH. Tested on an M5 Max with 64 GB unified memory, macOS 27.0.1, Apple Clang 21, CMake 3.31.6 and Python 3.13.11. A minimum memory size has not been established. Allow about 50 GiB for checkpoints and conversions plus space for the build and Python environment.

Read the [model terms](THIRD_PARTY.md#model-downloads) first. Setup accesses GitHub, PyPI and Hugging Face. Weights are downloaded directly from the publishers.

```sh
git clone https://github.com/fonmrly/llm-jp-live-cpp.git
cd llm-jp-live-cpp
./build.sh
./setup.sh
./convert.sh

# One-second test tone, no microphone or audio file required
.build/venv/bin/python test_stream.py
```

The test prints a frame count and timing summary. A tone may produce no text. For a spoken example, install the Japanese Kyoko system voice if needed, then run the following from the repository root.

```sh
.build/venv/bin/python fixtures.py fixtures
mkdir -p results
SEED=42 ./run fixtures/simple.wav results/answer.wav 0
afplay results/answer.wav
```

`simple.wav` asks for the capital of Japan. The output is a 24 kHz stereo WAV with the input on the left and the response on the right. The terminal shows generated text and timing statistics. Generation can vary or stay silent.

## File mode

```sh
./run input.wav results/reply.wav 3
MODEL=llm-f16.gguf SEED=42 ./run input.wav results/reply-f16.wav 3
```

Use an AudioToolbox-readable file and an existing output directory. The last argument adds silence in seconds (default 3) so the model can continue responding. Input is converted to mono 16 kHz and padded to whole frames. The default LLM is `llm-q4.gguf` (Q4_K_M with Q8_0 embeddings and output). Both precisions use the same audio models.

**Output files are overwritten.** The WAV contains your input. `.wav.jsonl` records per-frame text, tokens, audio codes, levels and timings. `.wav.json` holds summary statistics. Keep these private when using sensitive audio. Use distinct filenames for every run.

## Streaming API

Launch `./run --stream` with pipes. [test_stream.py](test_stream.py) is a working lockstep client. Run it with a 16 kHz mono WAV to inspect a longer exchange.

```sh
SEED=42 .build/venv/bin/python test_stream.py fixtures/interrupt.wav
```

1. Write 1,480 little-endian float32 mono samples at 16 kHz, nominal range −1 to 1. This includes 200 samples of lookahead. Flush the input.
2. Read one UTF-8 JSON line from stdout. It contains `frame` (zero-based), `token`, `text`, eight `codes`, `pcm` and diagnostics. If `pcm` is true, immediately read exactly 7,680 binary bytes (1,920 little-endian float32 samples at 24 kHz). Keep stderr separate.
3. Write **1,280 new samples** for each subsequent step. Drain each response before sending more. Pad the last input and lookahead with zeros. Close stdin on a packet boundary to finish. Partial packets are rejected.

The decoder combines the previous semantic code with seven current acoustic codes. The first packet has no audio. The next packet carries audio for the preceding frame. File mode aligns this audio and leaves the last response frame silent. Language context resets every 9,000 steps (12 minutes), with a new one-frame gap. Each process starts a new session.

## Build and conversion notes

* `build.sh` fetches two [pinned Git revisions](THIRD_PARTY.md#inference-code) into `.build/`. Keep the build directory in place for the shared libraries. Internal llama.cpp APIs can change. Set `JOBS` for build parallelism.
* `setup.sh` creates `.build/venv` using `python3.13` (override with `PYTHON`). It installs an isolated Moshi package for reference tests. See [test environment](TESTING.md).
* `convert.sh` checks the Live config digest and verifies source files against revision metadata (LFS SHA-256 or Git blob ID). It merges rsLoRA into 224 linear layers, restores the learned PAD/EPAD rows and writes six GGUF files in `models/`. The LLM vocabulary is for decoding generated tokens. Repeated runs recheck the sources and reuse existing GGUF files. Move stale outputs aside before reconverting, including Q4 when replacing F16.
* To change locations, export `SB` (build) and `MOD` (models) as absolute paths before running the scripts. The examples use default directories. Inference needs only the native build, the selected LLM and `encoder.gguf`, `depth.gguf`, `mimi.gguf` and `feedback.gguf`.

## What has been tested

In one synthetic Japanese speech run on the M5 Max, Q4 took **22.36 ms per step on average** and F16 took **48.45 ms**. Four F16 steps exceeded 80 ms. These are compute times after warmup. [Test details](TESTING.md) include tail latency and numerical comparisons.

This initial release has been exercised with synthetic inputs. Physical microphone conversations, concurrent inference workloads and other Mac configurations remain untested. Timing, interruption behavior and answer quality vary. Generated speech can be inaccurate or offensive. Use audio with consent and avoid impersonation.

## Credits and license

Thanks to [LLM-jp](https://github.com/llm-jp/llm-jp-live-v1) for the model and reference implementation, the [llama.cpp contributors](https://github.com/ggml-org/llama.cpp/pull/32491) for the Hibiki and Moshi work, [Kyutai](https://github.com/kyutai-labs/moshi) for Mimi and [OpenAI](https://huggingface.co/openai/whisper-large-v3) for Whisper. This independent project is unaffiliated with those teams.

Original port code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY.md) for MIT portions, model attribution and usage guidance, including CC BY 4.0 for Kyutai weights. No weights are distributed here. [Contributions and issue reports](CONTRIBUTING.md) are welcome.
