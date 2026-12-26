#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Adapts llama.cpp Moshi conversion for decoder-only export. See licenses/llama.cpp.txt.
"""Convert only the Mimi decoder for LLM-jp-Live-v1.

PYTHONPATH=/path/to/llama.cpp:/path/to/llama.cpp/gguf-py python convert_mimi.py MODEL_DIR
"""
import argparse
import json
from pathlib import Path

import gguf
import torch
from conversion.moshi import MoshiMmprojModel
from safetensors.torch import load_file


class DecoderNames:
    """Name adapter for llama.cpp's Moshi converter without its Hibiki LM loader."""

    @staticmethod
    def format_tensor_name(key, bid=None, suffix=".weight"):
        return gguf.TENSOR_NAMES[key].format(bid=bid) + suffix


def decoder_tensors(weights):
    names = DecoderNames()
    for key, tensor in weights.items():
        if key.startswith(("decoder.", "decoder_transformer.", "upsample.")):
            for name, data in MoshiMmprojModel.modify_tensors(names, tensor, "mimi." + key, None):
                # ggml_conv_1d uses F16 kernels. Keep norms, scales and biases in F32.
                yield name, data.half() if data.ndim > 1 else data.float()

    # As in conversion/moshi.py, fold the EMA statistics once, retaining the
    # semantic book and only the seven acoustic books actually used by Live.
    for branch, count in (("first", 1), ("rest", 7)):
        src = f"quantizer.rvq_{branch}"
        dst = f"a.gen.wav.quant.{branch}"
        books = []
        for i in range(count):
            prefix = f"{src}.vq.layers.{i}._codebook"
            sums = weights[f"{prefix}.embedding_sum"].float()
            usage = weights[f"{prefix}.cluster_usage"].float()
            books.append(sums / usage.clamp_min(1e-5)[:, None])
        yield dst + ".codebook.weight", books[0] if count == 1 else torch.stack(books)
        yield dst + ".out_proj.weight", weights[f"{src}.output_proj.weight"].squeeze(-1).float()


def convert(root: Path):
    config = json.loads((root / "config.json").read_text())["mimi"]
    if config["n_q"] != 8:
        raise ValueError("LLM-jp-Live-v1 requires eight Mimi codebooks")
    weights = load_file(root / "mimi" / config["file"], device="cpu")
    output = root / "mimi.gguf"
    tmp = output.with_suffix(".gguf.tmp")
    writer = gguf.GGUFWriter(tmp, "jplive-mimi")
    writer.add_name("LLM-jp-Live-v1 Mimi decoder")
    writer.add_string("jplive-mimi.source", f"{config['repo']}@{config['revision']}/{config['file']}")
    writer.add_uint32("jplive-mimi.codebooks", 8)
    writer.add_uint32("jplive-mimi.sample_rate", 24000)
    for name, tensor in decoder_tensors(weights):
        writer.add_tensor(name, tensor.contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp.replace(output)
    print(f"{output}: {output.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    convert(parser.parse_args().model_dir)
