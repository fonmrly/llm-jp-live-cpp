# SPDX-License-Identifier: Apache-2.0
# LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
"""Compare GGML streaming encoder to official IncWhisper on a deterministic fixture."""
import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open

from llmjp_live.audio import IncWhisper
from llmjp_live.model import Connector, WhisperC1


def fixture(frames):
    t = np.arange(frames * 1280 + 200) / 16000
    rng = np.random.default_rng(123)
    x = np.sin(2 * np.pi * (209 * t + t**2 * 31)) * np.sin(t * 6) * 0.13
    x += rng.normal(0, 0.003, t.size)
    x[t < 0.2] = 0
    x[(t > 12) & (t < 12.5)] = 0
    return x.astype(np.float32)


def reference(root, x, frames, dtype):
    cfg = json.loads((root / "config.json").read_text())
    enc = WhisperC1(str(root / "encoder")).eval()
    con = Connector(5120).eval()
    with safe_open(root / "model.safetensors", framework="pt") as f:
        enc.mix.load_state_dict({"layer_logits": f.get_tensor("encoder.mix.layer_logits")})
        con.load_state_dict({k: f.get_tensor("connector." + k) for k in con.state_dict()})
        center = f.get_tensor("ucenter")
    model = SimpleNamespace(cfg=cfg, encoder=enc.bfloat16().to(dtype), connector=con.to(dtype), ucenter=center)
    stream = IncWhisper(model, graph=False)
    stream.push(x)
    return torch.stack([stream.next().float() for _ in range(frames)]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--frames", type=int, default=380)
    parser.add_argument("--wav", type=Path, help="16 kHz mono WAV, padded with silence to --frames")
    parser.add_argument("--float32", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("Need at least 2 frames")
    torch.set_num_threads(6)
    out = args.artifacts
    out.mkdir(parents=True, exist_ok=True)
    if args.wav:
        import soundfile

        wav, rate = soundfile.read(args.wav, dtype="float32")
        if rate != 16000 or wav.ndim != 1:
            parser.error("Expected a 16 kHz mono WAV")
        x = np.zeros(args.frames * 1280 + 200, dtype=np.float32)
        x[: wav.size] = wav[: x.size]
    else:
        x = fixture(args.frames)
    x.tofile(out / "input.f32")
    subprocess.run([args.binary, args.root / "encoder.gguf", out / "input.f32", out / "native.f32"], check=True)
    native = np.fromfile(out / "native.f32", np.float32).reshape(args.frames, 4097)
    t, y = native[:, 0], native[:, 1:]
    stats = dict(frames=args.frames, first_ms=float(t[0]), mean_ms=float(t[1:].mean()),
                 p95_ms=float(np.percentile(t[1:], 95)), peak_ms=float(t[1:].max()),
                 overlap_ms=t[375::338].tolist(), output_rms=float(np.sqrt(np.mean(y**2))))
    print(json.dumps(stats), flush=True)
    if args.no_reference:
        return
    dtype = torch.float32 if args.float32 else torch.bfloat16
    ref = reference(args.root, x, args.frames, dtype)
    ref.tofile(out / "reference.f32")
    cos = np.sum(ref * y, 1) / np.linalg.norm(ref, axis=1) / np.linalg.norm(y, axis=1)
    stats.update(dtype=str(dtype), cosine_mean=float(cos.mean()), cosine_min=float(cos.min()),
                 cosine_weakest_frame=int(cos.argmin()), overlap_cosine=cos[375::338].tolist(),
                 reference_rms=float(np.sqrt(np.mean(ref**2))), rmse=float(np.sqrt(np.mean((ref - y)**2))))
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))
    if not (cos.mean() > 0.95 and cos.min() > 0.8):
        raise RuntimeError("Low cosine similarity with the official encoder")


if __name__ == "__main__":
    main()
