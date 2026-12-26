#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${SB:=$PWD/.build}"
: "${MOD:=$PWD/models}"
export PYTHONPATH="$SB/llama.cpp:$SB/llama.cpp/gguf-py"
py="$SB/venv/bin/python"
"$py" download.py "$MOD"
for component in encoder depth mimi llm; do
    if [ "$component" = llm ]; then
        if [ ! -f "$MOD/llm-f16.gguf" ] || [ ! -f "$MOD/feedback.gguf" ]; then
            "$py" convert_llm.py "$MOD"
        fi
    elif [ ! -f "$MOD/$component.gguf" ]; then
        "$py" "convert_$component.py" "$MOD"
    fi
done
if [ ! -f "$MOD/llm-q4.gguf" ]; then
    "$SB/build/bin/llama-quantize" --token-embedding-type q8_0 --output-tensor-type q8_0 \
        "$MOD/llm-f16.gguf" "$MOD/llm-q4.gguf.part" Q4_K_M 8
    mv "$MOD/llm-q4.gguf.part" "$MOD/llm-q4.gguf"
fi
