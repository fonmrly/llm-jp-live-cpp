# SPDX-License-Identifier: Apache-2.0
"""Lockstep client for ./run --stream. Pass a mono 16 kHz WAV or use a test tone."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf


def main():
    if len(sys.argv) == 2:
        x, rate = sf.read(sys.argv[1], dtype="float32")
        if rate != 16000 or x.ndim != 1 or len(x) < 1281:
            raise ValueError("need more than 80 ms of mono 16 kHz audio")
    elif len(sys.argv) == 1:
        x = 0.05 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)
    else:
        raise SystemExit("usage: test_stream.py [input.wav]")
    frames = (len(x) + 1279) // 1280
    x = np.pad(x, (0, frames * 1280 + 200 - len(x))).astype("<f4")
    cmd = [Path(__file__).resolve().with_name("run"), "--stream"]
    env = {"SEED": "42", **os.environ}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        timings, text = [], []
        begin = 0
        for i in range(frames):
            end = (i + 1) * 1280 + 200
            proc.stdin.write(x[begin:end].tobytes())
            proc.stdin.flush()
            begin = end
            frame = json.loads(proc.stdout.readline())
            if frame["frame"] != i or frame["pcm"] != (i % 9000 != 0):
                raise ValueError(f"invalid packet sequence at {i}")
            if len(frame["codes"]) != 8 or not all(0 <= c < 2048 for c in frame["codes"]):
                raise ValueError(f"invalid codes at {i}")
            if frame["pcm"]:
                pcm = np.frombuffer(proc.stdout.read(1920 * 4), dtype="<f4")
                if len(pcm) != 1920 or not np.isfinite(pcm).all():
                    raise ValueError(f"invalid audio at {i}")
                if not np.isclose(np.sqrt(np.mean(pcm**2)), frame["out_rms"]):
                    raise ValueError(f"RMS mismatch at {i}")
            timings.append(frame["ms"])
            text.append(frame["text"])
        proc.stdin.close()
        if proc.stdout.read() or proc.wait(timeout=30):
            raise RuntimeError("unexpected data or failure at EOF")
    print("".join(text))
    print(json.dumps(dict(frames=frames, mean_ms=np.mean(timings), p95_ms=np.percentile(timings, 95),
                          over_80ms=sum(ms > 80 for ms in timings))))


if __name__ == "__main__":
    main()
