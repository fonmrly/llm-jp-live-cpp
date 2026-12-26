#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare native streaming Mimi against the same codes in official Moshi 0.1.0."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from moshi.models.loaders import get_mimi


@torch.inference_mode()
def run(root, binary, frames, codes_file, speech):
    torch.set_num_threads(4)
    config = json.loads((root / "config.json").read_text())["mimi"]
    model = get_mimi(root / "mimi" / config["file"], device="cpu")
    # Exercise the KV rollover at 125 frames (two transformer positions/frame).
    if speech is not None:
        import soundfile as sf

        audio, rate = sf.read(speech, dtype="float32")
        if audio.ndim != 1 or rate != 24000:
            raise ValueError("expected mono 24 kHz test audio")
        audio = np.pad(audio, (0, (-len(audio)) % 1920))
        codes = model.encode(torch.from_numpy(audio)[None, None])[0].T.int().numpy()
    elif codes_file is None:
        codes = np.random.default_rng(42).integers(0, 2048, (frames, 8), dtype=np.int32)
    else:
        codes = np.fromfile(codes_file, dtype=np.int32).reshape(-1, 8)
    if len(codes) < 2:
        raise ValueError("need at least two frames to test streaming")
    model.streaming_forever(1)
    with tempfile.TemporaryDirectory() as tmp:
        inputs, outputs = Path(tmp) / "codes.i32", Path(tmp) / "audio.f32"
        codes.tofile(inputs)
        subprocess.run([binary, root / "mimi.gguf", inputs, outputs], check=True)
        actual = np.fromfile(outputs, dtype=np.float32).reshape(len(codes), 1920)
    reference = np.stack([
        model.decode(frame.view(1, 8, 1)).numpy().reshape(1920)
        for frame in torch.from_numpy(codes).long()
    ])
    for begin, end in ((0, len(codes)), (125, len(codes))):
        if begin >= end:
            continue
        ref, out = reference[begin:end], actual[begin:end]
        noise = out - ref
        snr = 10 * np.log10(np.mean(ref**2) / np.mean(noise**2))
        corr = np.corrcoef(ref.ravel(), out.ravel())[0, 1]
        print(f"frames=[{begin},{end}) corr={corr:.8f} SNR_dB={snr:.3f} "
              f"max_abs={np.max(np.abs(noise)):.7f} rmse={np.sqrt(np.mean(noise**2)):.7f}")
        if not corr > 0.99:
            raise ValueError("Mimi waveform correlation below 0.99")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("executable", type=Path)
    p.add_argument("--frames", type=int, default=160)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--speech", type=Path, help="derive test codes from mono 24 kHz audio")
    source.add_argument("--codes", type=Path, help="optional row-major int32 (frames,8) test input")
    args = p.parse_args()
    run(args.model_dir, args.executable.resolve(), args.frames, args.codes, args.speech)
