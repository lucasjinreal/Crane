# SPDX-License-Identifier: MIT
"""Torch reference of one Inkling 2 DSpark draft round, checked against a dump
from Crane's `dspark_round_dump` test.

Written from vLLM's `models/inkling2/speculator.py` and the XPU plugin's
`dspark.py` (fp32 math, bf16 weights from the HF checkpoint). Crane's target
uses the GGUF's Q8_0 embeddings and lm_head, so logits agree closely, not
exactly.

    python3 inkling2_dspark_ref.py <checkpoint dir> <dump.safetensors>
"""

import json
import math
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ckpt, dump_path = sys.argv[1], sys.argv[2]
cfg_all = json.load(open(f"{ckpt}/config.json"))
cfg, text = cfg_all["mtp_config"], cfg_all["text_config"]
H, D = cfg["hidden_size"], cfg["head_dim"]
NH, NKV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
R, B, EPS = cfg["markov_rank"], cfg["block_size"], cfg["rms_norm_eps"]
WIN, THETA = cfg["sliding_window_size"], cfg["rope_theta"]
LOCAL = set(cfg["local_layer_ids"])
CAP, VOCAB = text["final_logit_softcapping"], text["unpadded_vocab_size"]

w = {k: v.float() for k, v in load_file(f"{ckpt}/mtp.safetensors").items()}
with safe_open(f"{ckpt}/model-00001-of-00001.safetensors", "pt") as f:
    embed = f.get_tensor("model.llm.embed.weight")
    embed_norm = f.get_tensor("model.llm.embed_norm.weight").float()
    lm_head = f.get_tensor("model.llm.unembed.weight").float()
dump = load_file(dump_path)
feats = dump["features"]  # [n, taps, H]
anchor = int(dump["anchor"][0])
n_ctx = feats.shape[0]


def rms(x, weight=None, eps=EPS):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def rope(x, pos):  # x [T, heads, D], neox halves
    half = D // 2
    inv = 1.0 / THETA ** (torch.arange(half, dtype=torch.float64) * 2 / D)
    ang = pos[:, None].double() * inv[None]
    cos, sin = ang.cos().float()[:, None], ang.sin().float()[:, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


alpha = torch.softmax(w["fuse_weight"], -1)


def mix(rows, i, norm_w):
    return rms((rows * alpha[i][None, :, None]).sum(1), norm_w)


ctx_pos = torch.arange(n_ctx)
blk_pos = torch.arange(n_ctx, n_ctx + B)
x = w["mask_embed"][None].repeat(B, 1)
x[0] = rms(embed[anchor].float(), embed_norm)
for i in range(cfg["num_hidden_layers"]):
    p = f"layers.{i}."
    ctx = mix(feats, i, w[p + "dflare_norm.weight"])
    ck = rms((ctx @ w[p + "self_attn.k_proj_ctx.weight"].T).view(n_ctx, NKV, D),
             w[p + "self_attn.k_norm_ctx.weight"])
    ck = rope(ck, ctx_pos)
    cv = (ctx @ w[p + "self_attn.v_proj_ctx.weight"].T).view(n_ctx, NKV, D)
    if i in LOCAL:
        ck, cv = ck[-WIN:], cv[-WIN:]
    h = rms(x, w[p + "input_layernorm.weight"])
    q = rms((h @ w[p + "self_attn.q_proj.weight"].T).view(B, NH, D), w[p + "self_attn.q_norm.weight"])
    k = rms((h @ w[p + "self_attn.k_proj.weight"].T).view(B, NKV, D), w[p + "self_attn.k_norm.weight"])
    v = (h @ w[p + "self_attn.v_proj.weight"].T).view(B, NKV, D)
    q, k = rope(q, blk_pos), rope(k, blk_pos)
    keys, vals = torch.cat([ck, k]), torch.cat([cv, v])  # [L, NKV, D]
    rep = NH // NKV
    keys, vals = keys.repeat_interleave(rep, 1), vals.repeat_interleave(rep, 1)
    s = torch.einsum("bhd,lhd->hbl", q, keys) / math.sqrt(D)
    o = torch.einsum("hbl,lhd->bhd", torch.softmax(s, -1), vals).reshape(B, NH * D)
    x = x + o @ w[p + "self_attn.o_proj.weight"].T
    h = rms(x, w[p + "post_attention_layernorm.weight"])
    act = torch.nn.functional.silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)
    x = x + act @ w[p + "mlp.down_proj.weight"].T
hidden = rms(x, w["norm.weight"])

m = "markov_head."
fold_w = lm_head @ w[m + "hidden_out.weight"]  # [V, R]
fold_b = lm_head @ w[m + "hidden_out.bias"]
rnn_w, rnn_b = w[m + "rnn_proj.weight"], w[m + "rnn_proj.bias"]
f_rnn = mix(feats[-1:], cfg["num_hidden_layers"], w[m + "dflare_norm.weight"])
hs = hidden[1:]
base = hs @ lm_head.T
ctx_term = torch.cat([hs, f_rnn.expand_as(hs)], -1) @ rnn_w[:, 2 * R:].T + rnn_b
state, prev = torch.zeros(1, R), anchor
drafts, step_logits = [], []
for i in range(B - 1):
    inp = torch.cat([state, w[m + "markov_w1.weight"][prev][None]], -1)
    raw = inp @ rnn_w[:, : 2 * R].T + ctx_term[i]
    g, c, o = raw[:, :R].sigmoid(), raw[:, R:2 * R].tanh(), raw[:, 2 * R:].tanh()
    state = g * state + (1 - g) * c
    logits = CAP * torch.tanh((base[i] + o @ fold_w.T + fold_b) / CAP)
    logits = logits[0, :VOCAB]
    prev = int(logits.argmax())
    drafts.append(prev)
    step_logits.append(logits)
step_logits = torch.stack(step_logits)

got_h, got_l = dump["hidden"], dump["logits"]
cos = torch.nn.functional.cosine_similarity(hidden, got_h, dim=-1)
print("block hidden cosine per row:", [round(float(c), 5) for c in cos])
print("step logits max |diff|:", [round(float(d), 3) for d in (step_logits - got_l).abs().amax(-1)])
lp_ref, lp_got = step_logits.log_softmax(-1), got_l.log_softmax(-1)
crane = [int(t) for t in dump["drafts"]]
print("reference drafts:", drafts)
print("crane drafts:    ", crane)
# Each step conditions on its own previous draft, so compare step 0 exactly
# and later steps only while the prefixes agree.
agree = 0
while agree < len(drafts) and drafts[agree] == crane[agree]:
    agree += 1
print(f"drafts agree on the first {agree} of {len(drafts)}")
print("crane's draft logprob under the reference, per step:",
      [round(float(lp_ref[i, crane[i]]), 3) for i in range(len(crane))])
