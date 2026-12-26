# SPDX-License-Identifier: Apache-2.0
# LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
"""Convert Whisper large-v3 and the LLM-jp-Live acoustic input path to GGUF."""

import argparse
import json
from pathlib import Path

import gguf
import torch
from safetensors import safe_open
from transformers import WhisperFeatureExtractor


def convert(root, output):
    config = json.loads((root / "config.json").read_text())
    encoder = config["encoder"]
    if (encoder["block_frames"], encoder["stack"], encoder["overlap_frames"]) != (1, 4, 37):
        raise ValueError("Expected LLM-jp-Live-v1 streaming geometry")
    writer = gguf.GGUFWriter(output, "jplive-encoder")
    writer.add_name("LLM-jp-Live-v1 streaming Whisper and connector")
    writer.add_string("jplive-encoder.whisper_revision", encoder["revision"])
    writer.add_uint32("jplive-encoder.overlap_frames", encoder["overlap_frames"])

    # The released inference code casts both modules and the STFT buffers to
    # bfloat16. Store matrices in Metal-compatible fp16 after that rounding.
    def add(name, tensor, dtype=None):
        dtype = dtype or (torch.float32 if tensor.ndim <= 1 else torch.float16)
        writer.add_tensor(name, tensor.to(dtype).contiguous().numpy())

    fe = WhisperFeatureExtractor.from_pretrained(root / "encoder", local_files_only=True)
    if (fe.n_fft, fe.hop_length, fe.feature_size) != (400, 160, 128):
        raise ValueError("Unexpected Whisper preprocessing parameters")
    add("window", torch.hann_window(400).bfloat16())
    add("filters", torch.tensor(fe.mel_filters, dtype=torch.float32).bfloat16(), torch.float32)

    with safe_open(root / "model.safetensors", framework="pt") as live:
        for name in ("connector.in_norm", "connector.inp", "connector.out"):
            for suffix in (".weight", ".bias"):
                add(name + suffix, live.get_tensor(name + suffix))
        add("mix", live.get_tensor("encoder.mix.layer_logits").float().softmax(0))
        add("scale", (live.get_tensor("connector.text_rms") * live.get_tensor("connector.gain")).reshape(1))
        add("ucenter", live.get_tensor("ucenter"))

    with safe_open(root / "encoder/model.safetensors", framework="pt") as whisper:
        def get(name):
            return whisper.get_tensor("model.encoder." + name).bfloat16()

        for conv in ["conv1", "conv2"]:
            # Consecutive time slices, then channels, for sliding matrix products.
            add(conv + ".weight", get(conv + ".weight").transpose(1, 2).flatten(1))
            add(conv + ".bias", get(conv + ".bias"))
        add("positions", get("embed_positions.weight"))
        add("layer_norm.weight", get("layer_norm.weight"))
        add("layer_norm.bias", get("layer_norm.bias"))
        for i in range(32):
            layer = f"layers.{i}."
            for name in ("self_attn_layer_norm", "self_attn.out_proj", "final_layer_norm", "fc1", "fc2"):
                for suffix in (".weight", ".bias"):
                    key = layer + name + suffix
                    add(key, get(key))
            attn = layer + "self_attn."
            add(layer + "qkv.weight", torch.cat([get(attn + s + "_proj.weight") for s in "qkv"]))
            q, v = get(attn + "q_proj.bias"), get(attn + "v_proj.bias")
            add(layer + "qkv.bias", torch.cat([q, torch.zeros_like(q), v]))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    target = args.output or args.root / "encoder.gguf"
    part = target.with_suffix(target.suffix + ".part")
    convert(args.root, part)
    part.replace(target)
