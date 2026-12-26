#!/bin/bash
# Use a recorded 16 kHz input and its native per-frame token trace.
set -eu
cd "$(dirname "$0")"
: "${SB:=$PWD/.build}"
: "${MOD:=$PWD/models}"
export PYTHONPATH="$SB/official:$SB/reference-deps:$SB/llama.cpp/gguf-py"
py="$SB/venv/bin/python"
trace=${1:?input jsonl}
input=${2:?mono 16 kHz WAV}
dest=${3:?output dir}
mkdir -p "$dest"
"$py" test_encoder.py "$MOD" "$SB/native/test_encoder" "$dest" --wav "$input" --frames "$(wc -l < "$trace")"
"$py" test_language.py "$MOD" "$dest" --reference --trace "$trace" \
     --compare "$SB/native/test_language" llm-f16.gguf llm-q4.gguf
