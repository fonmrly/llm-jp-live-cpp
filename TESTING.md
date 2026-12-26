# Reproducing the checks

Start in the repository root after [setup and conversion](README.md#quick-start). Use the default paths below or substitute your own. The reference tests require the original checkpoints as well as GGUF files.

## Speech and stream checks

```sh
py=.build/venv/bin/python
mkdir -p results
"$py" fixtures.py fixtures
SEED=42 ./run fixtures/simple.wav results/q4.wav 0
MODEL=llm-f16.gguf SEED=42 ./run fixtures/simple.wav results/f16.wav 0
SEED=42 "$py" test_stream.py fixtures/simple.wav
SEED=42 "$py" test_stream.py fixtures/interrupt.wav
```

Sample observations from an Apple M5 Max, 64 GB, macOS 27.0.1, Release build, Metal and Accelerate. The macOS Kyoko voice synthesized an 11 s Japanese question including silence. With zero added tail, the file rounds up to 138 steps (11.04 s). The first four warmup steps are separate. Q4 uses Q4_K_M with Q8_0 token embeddings and output. Both runs use the same audio GGUF files.

| File run | Mean ms | p95 ms | Maximum ms | Steps over 80 ms |
| --- | ---: | ---: | ---: | ---: |
| Q4 | 22.36 | 22.69 | 24.27 | 0 / 138 |
| F16 | 48.45 | 43.82 | 514.53 | 4 / 138 |

These are single runs of `Session::step`, including the first step before decoder audio is available. The F16 outliers pull the mean above p95. The measurements exclude model loading, warmup, device I/O and most serialization. They do not predict microphone-to-speaker latency. Inspect `ms` and `over_80ms` in the output `.wav.json`. Both test WAVs had 264,960 samples per channel, with signal on both channels and silence on the last response frame.

The Q4 pipe client also completed 138 steps on the same input and 250 on the synthetic interruption fixture. It checks framing, code ranges, finite PCM, RMS and EOF, with no real-time pacing. In the interruption run, the response missed the new arithmetic question. Completing the stream does not establish correct turn-taking. Partial packets and non-finite samples were separately checked for rejection.

## Numerical checks

```sh
py=.build/venv/bin/python
export PYTHONPATH="$PWD/.build/official:$PWD/.build/reference-deps:$PWD/.build/llama.cpp/gguf-py"
"$py" test_encoder.py models .build/native/test_encoder results/encoder --frames 380
"$py" test_depth.py models .build/native/test_depth results/depth
"$py" test_mimi.py models .build/native/test_mimi
"$py" test_language.py models results/language --reference --compare .build/native/test_language llm-f16.gguf llm-q4.gguf
./reference.sh results/q4.wav.jsonl fixtures/simple.wav results/trace
```

| Check | Observed result |
| --- | --- |
| Encoder vs CPU BF16, deterministic signal with 380 steps | Mean cosine 0.999955, minimum 0.990020, first 30 s overlap 0.999985 |
| Depth, 96 code draws checked against native logits | Minimum logit cosine 0.99999988 vs FP32 and 0.999933 vs BF16 |
| Mimi vs Moshi CPU, 160 random code frames | Waveform correlation 0.999994, SNR 48.97 dB. Correlation 0.999984 from frame 125 onward |
| Language vs CPU BF16, short synthetic sequence, including BOS | Top-1 agreement F16 9/9, Q4 8/9 |
| Language vs CPU BF16, same speech and forced Q4 trace, including BOS | Top-1 agreement F16 139/139, Q4 138/139. Mean logit cosine 0.999944 and 0.995728 respectively |

The encoder, Depth and Mimi scripts enforce similarity thresholds. The language test checks shapes and finite output and reports agreement without a pass threshold. `reference.sh` computes both encoders independently from the same PCM and forces the recorded tokens and codes on both language paths. Keep traces below 512 frames for the reference cache. This compares intermediate computations. Different sampling implementations, rounding and quantization can change free generation.

## Test environment

The reference uses the published Python modules with CPU buffers for the operations under test. `setup.sh` installs the pinned packages in [requirements.txt](requirements.txt) and places `moshi==0.1.0` in a separate directory with `--no-deps`. Its historical dependency constraints conflict with this environment. Only the modules needed for these tests were exercised. The upstream CUDA server was not tested.

The build and conversion were repeated from a fresh source tree. Existing raw checkpoint files were reused and verified against upstream metadata. Small metadata files were fetched again. Both conversions produced matching SHA-256 digests for all six GGUF files on this machine. Different tools or hardware may change output bytes. The reference scripts can consume substantial memory and disk space. Run them one at a time.

No physical microphone conversation, acoustic echo handling, concurrent inference service, or sustained 12-minute session was tested in this release.
