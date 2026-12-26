# SPDX-License-Identifier: Apache-2.0
# LLM-jp-Live-v1 adaptation for native inference and validation. See NOTICE.
"""Merge the published rsLoRA and special rows, then stream Llama tensors to GGUF."""
import json
import math
from pathlib import Path
import re
import sys

import gguf
import numpy as np
from safetensors import safe_open
import torch

MAP = {
    'input_layernorm': 'attn_norm', 'post_attention_layernorm': 'ffn_norm',
    'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
    'mlp.down_proj': 'ffn_down', 'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up',
}


def target(key):
    if key.startswith('model.layers.'):
        _, _, idx, component = key[:-len('.weight')].split('.', 3)
        return f'blk.{idx}.{MAP[component]}.weight'
    return {'model.embed_tokens.weight': 'token_embd.weight', 'lm_head.weight': 'output.weight',
            'model.norm.weight': 'output_norm.weight'}[key]


def metadata(w, base):
    c = json.loads((base/'config.json').read_text())
    t = json.loads((base/'tokenizer.json').read_text())
    assert (c['hidden_size'], c['num_hidden_layers'], c['vocab_size']) == (4096, 32, 196608)
    assert t['model']['type'] == 'Unigram'
    vocab = t['model']['vocab']
    special = {s['id'] for s in t['added_tokens'] if s['special']}
    assert len(vocab) == c['vocab_size']
    types = []
    for i, (word, _) in enumerate(vocab):
        if i == t['model']['unk_id']:
            kind = gguf.TokenType.UNKNOWN
        elif i in special:
            kind = gguf.TokenType.CONTROL
        elif re.fullmatch(r'<0x[0-9a-fA-F]{2}>', word):
            kind = gguf.TokenType.BYTE
        else:
            kind = gguf.TokenType.NORMAL
        types.append(int(kind))
    w.add_name('LLM-jp-Live-v1 rsLoRA merged')
    w.add_file_type(int(gguf.LlamaFileType.MOSTLY_F16))
    w.add_context_length(c['max_position_embeddings'])
    w.add_embedding_length(c['hidden_size'])
    w.add_block_count(c['num_hidden_layers'])
    w.add_feed_forward_length(c['intermediate_size'])
    w.add_head_count(c['num_attention_heads'])
    w.add_head_count_kv(c['num_key_value_heads'])
    w.add_layer_norm_rms_eps(c['rms_norm_eps'])
    w.add_rope_dimension_count(c['head_dim'])
    w.add_rope_freq_base(c['rope_theta'])
    w.add_vocab_size(len(vocab))
    w.add_tokenizer_model('t5')  # llama.cpp Unigram, only token-to-piece is needed
    w.add_token_list([item[0] for item in vocab])
    w.add_token_scores([float(item[1]) for item in vocab])
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_pad_token_id(15)
    w.add_unk_token_id(0)
    w.add_add_bos_token(False)


def convert(root):
    torch.set_num_threads(6)
    base = root/'llm'
    lc = json.loads((root/'config.json').read_text())['lora']
    scale = lc['alpha'] / math.sqrt(lc['r'])
    w = gguf.GGUFWriter(root/'llm-f16.gguf.part', 'llama')
    metadata(w, base)
    trained = safe_open(root/'model.safetensors', framework='pt')
    shards = [safe_open(p, framework='pt') for p in sorted(base.glob('model-*.safetensors'))]
    keys = [(s, k) for s in shards for k in s.keys()]
    assert len(keys) == 32*9+3
    for s, k in keys:
        shape = s.get_slice(k).get_shape()
        dtype = np.dtype('float32' if len(shape) == 1 else 'float16')
        w.add_tensor_info(target(k), shape, dtype, math.prod(shape)*dtype.itemsize)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    used = set()
    for s, k in keys:
        x = s.get_tensor(k)
        if x.ndim == 1:
            x = x.float()
        elif k in ('model.embed_tokens.weight', 'lm_head.weight'):
            x = x.half().clone() if x.dtype == torch.float16 else x.half()
            x[14:16] = trained.get_tensor('tpad.head' if k == 'lm_head.weight' else 'tpad.emb')
        else:
            prefix = 'llm.' + k.removesuffix('weight')
            a, b = prefix+'lora_A', prefix+'lora_B'
            used.update((a, b))
            x = torch.addmm(x.float(), trained.get_tensor(b).float(), trained.get_tensor(a).float(), alpha=scale).half()
            # HF rotate_half pairs the two halves of each head, GGML pairs adjacent channels.
            if k.endswith(('q_proj.weight', 'k_proj.weight')):
                x = x.reshape(-1, 2, 64, 4096).transpose(1, 2).reshape(x.shape)
        w.write_tensor_data(x.contiguous().numpy())
        if 'input_layernorm' in k:
            print(k, flush=True)
        del x
    assert len(used) == 448 and used == {k for k in trained.keys() if k.startswith('llm.')}
    w.close()
    (root/'llm-f16.gguf.part').replace(root/'llm-f16.gguf')
    aux = gguf.GGUFWriter(root/'feedback.gguf.part', 'jplive')
    for k in trained.keys():
        if k.startswith(('sysaudio.', 'readout.', 'tpad.')):
            v = trained.get_tensor(k)
            v = v.half() if k.startswith('sysaudio.emb.') else v.float()
            aux.add_tensor(k, v.reshape(1).numpy() if v.ndim == 0 else v.numpy())
    aux.write_header_to_file()
    aux.write_kv_data_to_file()
    aux.write_tensors_to_file()
    aux.close()
    (root/'feedback.gguf.part').replace(root/'feedback.gguf')


if __name__ == '__main__':
    convert(Path(sys.argv[1]))
