# SPDX-License-Identifier: Apache-2.0
# LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
"""Convert LLM-jp-Live-v1's Moshi depth decoder to a Metal-friendly GGUF."""

import argparse
from pathlib import Path

import gguf
import torch
from safetensors import safe_open


def convert(model: Path):
    path = model / "depth.gguf"
    temp = path.with_suffix(".gguf.part")
    writer = gguf.GGUFWriter(temp, "llmjp-live-depth")
    writer.add_name("LLM-jp-Live-v1 depth decoder")
    writer.add_block_count(6)
    writer.add_embedding_length(1024)
    writer.add_head_count(16)
    writer.add_feed_forward_length(2816)
    writer.add_layer_norm_rms_eps(1e-8)

    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as f:
        pending = {name for name in f.keys() if name.startswith("depth.")}

        def add(dst, src, shape, split=1):
            name = "depth." + src
            pending.remove(name)
            tensor = f.get_tensor(name)
            if tensor.shape != shape or tensor.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected {name}: {tensor.shape} {tensor.dtype}")
            # Fused QKV and SwiGLU (gate, up), as packed in the original weights.
            dtype = torch.float32 if tensor.squeeze().ndim == 1 else torch.float16
            for i, t in enumerate(tensor.chunk(split)):
                key = dst + (f".{i}" if split > 1 else "")
                writer.add_tensor(key, t.squeeze().to(dtype).contiguous().numpy())

        add("text.weight", "text_proj.weight", (1024, 4096))
        add("text.bias", "text_proj.bias", (1024,))
        for k in range(8):
            add(f"proj.{k}", f"depformer_in.{k}.weight", (1024, 4096))
            add(f"head.{k}", f"linears.{k}.weight", (2048, 1024))
            if k > 0:
                add(f"prev.{k}", f"depformer_emb.{k-1}.weight", (2049, 1024))
        for l in range(6):
            p = f"depformer.layers.{l}."
            b = f"blk.{l}."
            add(b + "attn_norm", p + "norm1.alpha", (1, 1, 1024))
            add(b + "ffn_norm", p + "norm2.alpha", (1, 1, 1024))
            add(b + "qkv", p + "self_attn.in_proj_weight", (8 * 3072, 1024), split=8)
            add(b + "out", p + "self_attn.out_proj.weight", (8 * 1024, 1024), split=8)
            for k in range(8):
                add(b + f"gate_up.{k}", p + f"gating.{k}.linear_in.weight", (5632, 1024))
                add(b + f"down.{k}", p + f"gating.{k}.linear_out.weight", (1024, 2816))
        if pending:
            raise ValueError(f"Unconverted tensors: {pending}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    temp.replace(path)
    print(f"{path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory containing model.safetensors")
    convert(parser.parse_args().model)
