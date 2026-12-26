#!/bin/bash
# Build pinned upstream libraries locally without changing an installed llama.cpp.
set -eu
cd "$(dirname "$0")"
: "${SB:=$PWD/.build}"
: "${JOBS:=10}"
mkdir -p "$SB"
checkout() {
    local name=$1 url=$2 ref=$3 path="$SB/$1"
    if [ ! -d "$path/.git" ]; then
        git init -q "$path"
        git -C "$path" remote add origin "$url"
    fi
    if ! git -C "$path" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$path" fetch --depth=1 origin "$ref"
        git -C "$path" checkout --detach FETCH_HEAD
    fi
    test "$(git -C "$path" rev-parse HEAD)" = "$ref" || { echo "Unexpected $name version" >&2; exit 1; }
}
checkout llama.cpp https://github.com/ggml-org/llama.cpp.git 525dba5653262812d0a607e9ef1d81a9c74a2fee
checkout official https://github.com/llm-jp/llm-jp-live-v1.git 7b20c69805e755bdb8e833b9edeb177d976cdb4f
cmake -S "$SB/llama.cpp" -B "$SB/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$SB/build" --target mtmd llama-quantize -j "$JOBS"
cmake -S . -B "$SB/native" -DCMAKE_BUILD_TYPE=Release -DLLAMA_ROOT="$SB/llama.cpp" -DLLAMA_BUILD="$SB/build"
cmake --build "$SB/native" --target jplive test_language test_encoder test_depth test_mimi -j "$JOBS"
