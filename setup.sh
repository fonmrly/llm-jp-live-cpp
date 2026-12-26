#!/bin/bash
# Python is used for conversion and testing only.
set -eu
cd "$(dirname "$0")"
: "${SB:=$PWD/.build}"
: "${PYTHON:=python3.13}"
mkdir -p "$SB"
test -x "$SB/venv/bin/python" || "$PYTHON" -m venv "$SB/venv"
"$SB/venv/bin/python" -m pip install -r requirements.txt
# Only for the published PyTorch Depth and Mimi reference implementations.
# Keep the older Moshi dependency constraints out of the native/convert runtime.
"$SB/venv/bin/python" -m pip install --no-deps --target "$SB/reference-deps" --upgrade moshi==0.1.0
