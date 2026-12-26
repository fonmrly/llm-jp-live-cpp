# SPDX-License-Identifier: Apache-2.0
# LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
"""Teacher-force an LLM-jp-Live-v1 sequence and compare libllama against the published BF16 modules.

Generate the reference once with `--reference` and the official repository on PYTHONPATH.
Compare converted models with `--compare /path/to/test_language llm-f16.gguf llm-q4.gguf`.
The subprocess arguments after the binary are filenames relative to the model directory.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


INPUT = np.dtype([("token", "<i4"), ("codes", "<i4", 8), ("audio", "<f4", 4096)])
OUTPUT = np.dtype([("logits", "<f4", 196608), ("readout", "<f4", 4096)])


def reference(root, out, trace):
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
    from llmjp_live.model import (
        BOS, EPAD, PAD, PAD_IDS, RET, Connector, LLMJPLive, PadTokens,
        Readout, SysAudio, apply_lora,
    )
    from llmjp_live.stream import FastStream

    class LanguageModules(LLMJPLive):
        """Load only the original modules exercised by FastStream._pre and _stepin."""

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.cpu_embed = None
            self.llm = AutoModelForCausalLM.from_pretrained(
                root / "llm", local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            self.llm.config.use_cache = False
            lc = json.loads((root / "config.json").read_text())["lora"]
            with torch.device("meta"):
                count = apply_lora(self.llm, lc["r"], lc["alpha"], tuple(lc["targets"]))
                self.tpad = PadTokens(4096)
                self.sysaudio = SysAudio()
                self.readout = Readout()
                self.connector = Connector(5120)
                self.ucenter = torch.nn.Parameter(torch.zeros(4096))
            if count != 224:
                raise RuntimeError(f"Unexpected number of LoRA layers: {count}")
            with safe_open(root / "model.safetensors", framework="pt") as f:
                sd = {k: f.get_tensor(k) for k in f.keys()
                      if self.is_trained(k) and not k.startswith(("encoder.", "depth."))}
            missing, extra = self.load_state_dict(sd, strict=False, assign=True)
            bad = [key for key in missing if self.is_trained(key)]
            if bad or extra:
                raise RuntimeError(f"Missing trained weights {bad} or extra {extra}")
            self.bfloat16().eval().requires_grad_(False)

    torch.set_num_threads(6)
    torch.manual_seed(777)
    cpu = torch.device("cpu")
    bf16 = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(root / "llm", local_files_only=True)
    tokens = [PAD, EPAD] + tokenizer.encode("はい、こんにちは。", add_special_tokens=False) + [RET, PAD]
    if trace:
        frames = [json.loads(line) for line in trace.read_text().splitlines()]
        tokens = [frame["token"] for frame in frames]
        if len(tokens)>=512:
            raise ValueError("test reference uses a 512 position CPU cache")
        # test_encoder.py computes each side independently from the same PCM.
        official_audio = np.fromfile(out/"reference.f32",np.float32).reshape(len(tokens),4096)
        native_audio = np.fromfile(out/"native.f32",np.float32).reshape(len(tokens),4097)[:,1:]
    inputs = np.empty(len(tokens), dtype=INPUT)
    outputs = np.empty(len(tokens) + 1, dtype=OUTPUT)
    with torch.no_grad():
        m = LanguageModules()
        # Supply CPU buffers instead of FastStream's CUDA graph capture.
        stream = FastStream.__new__(FastStream)
        stream.m, stream.dev, stream.dt, stream.PAD_IDS = m, cpu, bf16, PAD_IDS
        stream.cache = StaticCache(config=m.llm.config, batch_size=1, max_cache_len=512, device=cpu, dtype=bf16)
        stream.lg_buf = torch.empty(196608)
        stream.xr_buf = torch.empty(1, 4096)
        stream.e_buf = torch.empty(1, 1, 4096, dtype=bf16)
        stream.z = torch.zeros(1, dtype=torch.long)
        stream.pos = torch.zeros(1, dtype=torch.long)
        gen = torch.Generator().manual_seed(604)
        for i, token in enumerate([BOS] + tokens):
            stream.pos.fill_(i)
            stream._embed(token)
            if i == 0:
                stream._pre()
            else:
                if trace:
                    stream.a_buf = torch.tensor(official_audio[i-1],dtype=bf16)
                    stream.code = torch.tensor([frames[i-1]["codes"]],dtype=torch.long)
                else:
                    features = torch.randn(1, 5120, generator=gen)
                    stream.a_buf = (m.connector(features) - m.ucenter)[0]
                    stream.code = torch.randint(2048, (1, 8), generator=gen)
                inputs[i - 1] = (token, stream.code[0].numpy(), stream.a_buf.float().numpy())
                stream._stepin()
            outputs[i] = (stream.lg_buf.numpy(), stream.xr_buf[0].numpy())
            print(f"position={i} input={token} top1={stream.lg_buf.argmax().item()}", flush=True)

    if not all(np.isfinite(outputs[k]).all() for k in OUTPUT.names) or not np.any(inputs["audio"]):
        raise RuntimeError("Invalid reference tensors")
    if trace:
        inputs["audio"] = native_audio
    inputs.tofile(out / "input.bin")
    outputs.tofile(out / "reference.bin")
    meta = dict(reference="FastStream._pre/_stepin CPU BF16 SDPA, StaticCache 512",
                torch=torch.__version__, transformers=transformers.__version__,
                trace=trace.name if trace else None, tokens=[BOS] + tokens, audio_rms=float(np.sqrt(np.mean(inputs["audio"] ** 2))))
    (out / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")


def metrics(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return dict(cosine_min=cos.min(), cosine_mean=cos.mean(), cosine=cos.tolist(),
                rmse=np.sqrt(np.mean((a - b) ** 2)), max_abs_diff=np.abs(a - b).max())


def compare(root, out, binary, model):
    expected = np.fromfile(out / "reference.bin", dtype=OUTPUT)
    if len(expected) != 1 + len(np.fromfile(out / "input.bin", dtype=INPUT)):
        raise RuntimeError("Reference length mismatch")
    dest = out / (Path(model).stem + ".bin")
    subprocess.run([binary, root, model, out / "input.bin", dest], check=True)
    actual = np.fromfile(dest, dtype=OUTPUT)
    if dest.stat().st_size != expected.nbytes or not all(np.isfinite(actual[k]).all() for k in OUTPUT.names):
        raise RuntimeError("Invalid native output")
    stats = dict(model=model, frames=len(expected))
    for key in OUTPUT.names:
        stats[key] = metrics(expected[key], actual[key])
    ref, got = expected["logits"], actual["logits"]
    stats["top1_reference"] = ref.argmax(axis=1).tolist()
    stats["top1_native"] = got.argmax(axis=1).tolist()
    stats["top1_agreement"] = (ref.argmax(axis=1) == got.argmax(axis=1)).mean()
    stats["epad_pad_mae"] = np.abs(ref[:, 14:16] - got[:, 14:16]).mean(axis=0).tolist()

    def probabilities(logits):
        z = np.exp(logits - logits.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    p, q = probabilities(ref), probabilities(got)
    stats["epad_pad_probabilities_reference"] = p[:, 14:16].tolist()
    stats["epad_pad_probabilities_native"] = q[:, 14:16].tolist()
    stats["tv_distance_per_frame"] = (0.5 * np.abs(p - q).sum(axis=1)).tolist()
    dest.with_suffix(".json").write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")
    print(model, "top1 agreement", stats["top1_agreement"], "EPAD/PAD MAE", stats["epad_pad_mae"])
    for key in OUTPUT.names:
        print(key, stats[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--trace", type=Path, help="use real frame JSONL from offline inference plus test_encoder.py results")
    parser.add_argument("--compare", nargs="+", metavar="BINARY_OR_MODEL")
    args = parser.parse_args()
    if not args.reference and not args.compare:
        parser.error("Specify --reference or --compare")
    if args.compare and len(args.compare) < 2:
        parser.error("--compare requires test_language binary and at least one model filename")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    if args.reference:
        reference(args.root, args.artifacts, args.trace)
    if args.compare:
        for model in args.compare[1:]:
            compare(args.root, args.artifacts, args.compare[0], model)


if __name__ == "__main__":
    main()
