# SPDX-License-Identifier: Apache-2.0
# LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
"""Compare every codebook's logits to the original PyTorch Depth on CPU, using native sampled prefixes."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

os.environ["NO_TORCH_COMPILE"] = "1"
from llmjp_live.model import Depth


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.artifacts
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(args.root / "model.safetensors", framework="pt") as f:
        # Reproducible synthetic readouts scaled by the trained alpha, learned PAD/EPAD text rows.
        rng = torch.Generator().manual_seed(123)
        x = torch.randn(6, 4096, generator=rng) * f.get_tensor("readout.alpha").float()
        text = f.get_tensor("tpad.emb").float().repeat(3, 1)
        weights = {k[6:]: f.get_tensor(k) for k in f.keys() if k.startswith("depth.")}
    torch.cat([x, text], dim=1).numpy().tofile(out / "input.f32")
    proc = subprocess.run([args.binary, args.root / "depth.gguf", out / "input.f32", out / "native.bin"],
                          stdout=subprocess.PIPE, text=True, check=True)
    print(proc.stdout.strip())
    records = np.fromfile(out / "native.bin", dtype=[
        ("code", "i4", 8), ("draw", "f4", 8), ("logits", "f4", (8, 2048)),
    ])
    if len(records) != len(x) * 2:
        raise RuntimeError("Missing output frames")

    # Replay native random draws independently. The official CUDA sampler uses
    # torch.multinomial, so compare distributions with it, not RNG bit streams.
    for i, row in enumerate(records):
        for k, (code, draw, logits) in enumerate(zip(row["code"], row["draw"], row["logits"])):
            expected = logits.argmax()
            if i % 2:
                indices = np.argsort(-logits, kind="stable")[:250]
                p = np.exp((logits[indices] - logits.max()) / 0.8)
                expected = indices[np.searchsorted(p.cumsum() / p.sum(), draw, side="right")]
            if code != expected:
                raise RuntimeError(f"Sample {i}, codebook {k}: {code} != {expected}")
    stats = {"timing": proc.stdout.strip(), "codes_checked": int(records["code"].size)}
    with torch.device("meta"):
        depth = Depth()
    depth.load_state_dict(weights, strict=True, assign=True)
    depth.eval()
    prev = torch.tensor(records["code"].copy(), dtype=torch.long)
    x = x.repeat_interleave(2, dim=0)
    text = text.repeat_interleave(2, dim=0)
    native = torch.from_numpy(records["logits"].copy())
    for dtype in (torch.float32, torch.bfloat16):
        depth.to(dtype)
        # Equivalent to the eight official FastStream._dep calls, all prefixes
        # batched in one triangular pass and teacher-forced with native codes.
        h = depth.depformer(depth._inputs(x, text, prev, 8))
        ref = torch.stack([fc(h[:, k]) for k, fc in enumerate(depth.linears)], dim=1).float()
        cos = torch.nn.functional.cosine_similarity(ref, native, dim=-1)
        stats[str(dtype)] = {
            "cosine_mean": cos.mean().item(),
            "cosine_min": cos.min().item(),
            "cosine_by_codebook": cos.mean(0).tolist(),
            "max_abs_diff": (ref - native).abs().max().item(),
            "rmse": (ref - native).square().mean().sqrt().item(),
            "top1_agreement": (ref.argmax(-1) == native.argmax(-1)).float().mean().item(),
        }
        print(dtype, stats[str(dtype)])
        if not cos.min().item() > (0.999 if dtype == torch.float32 else 0.98):
            raise RuntimeError("Low similarity to official Depth")
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
