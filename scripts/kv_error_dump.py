"""F8 (PLAN.md): where does each method put its K/V error, and does training move it? GPU job.

    sbatch -J kvb-kverr --time=1:30:00 slurm/run.sbatch python scripts/kv_error_dump.py

Every method is compared with the unmodified model in the same space: keys after k_norm and before
RoPE, values as v_proj outputs (the bottleneck latents are not comparable across methods).
Two modes:
  local  each layer gets the ORIGINAL model's input, so the error is that layer's own
  e2e    the method runs end to end, so errors compound (plus per-token KL of the next-token
         distribution vs the original model)
Statistics, per method and mode:
  per (layer, KV head, channel)  sum dk^2, k^2, dv^2, v^2
  per (layer, token)             sum_{h,c} dk^2, dv^2; mean squared attention-logit error
                                 E[(q_s . RoPE(dk_t))^2 / D] over queries s >= t
  per (layer, token), original    ||k||^2, ||v||^2 (to normalize the per-token errors)
  per layer                      logit MSE, attention-weighted logit MSE, attention-output error
                                 ||sum_t a_st dv_t||^2 vs ||o||^2 (original attention weights a)
Method-independent, from the original model: TaSQ's query importance diag(M) per channel, and the
attention mass each token receives. Writes $KV_POOL/kverr/kv_error.pt; figures and the summary come
from scripts/kv_error_figures.py (CPU).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb, tasq  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B-Base"
POOL = os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb")
T15 = "t1.5e+07_s0"
METHODS = {  # name -> (kind, run)
    "fsq_r16_init": ("init", f"fsq_r16_{T15}"),
    "fsq_r16": ("ckpt", f"fsq_r16_{T15}"),
    "vq_r16_init": ("init", f"vq_r16_ds4_{T15}"),
    "vq_r16": ("ckpt", f"vq_r16_ds4_{T15}"),
    "vq_r16_frozen": ("ckpt", f"vq_r16_ds4_frozen_{T15}"),
    "pq_r16": ("ckpt", "pq_r16_s0"),
    "tasq_g8b8": ("tasq", "tasq_g8b8_s0"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default=",".join(METHODS))
ap.add_argument("--n-windows", type=int, default=16, help="held-out C4 validation windows of 1024 tokens")
ap.add_argument("--out", default=os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kverr", "kv_error.pt"))
a = ap.parse_args()

dev = "cuda"
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)


def load():
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    m.config.use_cache = False
    return m.eval()


ref = load()
cfg = ref.config
L, NQ, H = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
D = cfg.head_dim
REP = NQ // H
T = 1024
wins = kvb.pack(tok, kvb.c4_texts("validation", 0), (a.n_windows + 1) * T, T)[: a.n_windows]
N = a.n_windows * T
calib = None


def rope(x, cos, sin):                       # x (heads, T, D)
    return x * cos + tasq._rotate_half(x) * sin


# ---------------------------------------------------------------- hooks
cap = {}


def hook_ref(model):
    hs = []
    for li, at in enumerate(kvb._attn_layers(model)):
        hs.append(at.k_proj.register_forward_pre_hook(lambda m_, args, li=li: cap.__setitem__(("x", li), args[0])))
        hs.append(at.q_proj.register_forward_hook(
            lambda m_, i, o, li=li, at=at: cap.__setitem__(("q", li), at.q_norm(o.view(1, T, NQ, D))[0].transpose(0, 1).float())))
        hs.append(at.k_norm.register_forward_hook(lambda m_, i, o, li=li: cap.__setitem__(("k", li), o[0].float())))
        hs.append(at.v_proj.register_forward_hook(lambda m_, i, o, li=li: cap.__setitem__(("v", li), o[0].float().view(T, H, D))))
    return hs


live = [True]


def hook_method(model):
    hs = []
    for li, at in enumerate(kvb._attn_layers(model)):
        hs.append(at.k_norm.register_forward_hook(
            lambda m_, i, o, li=li: cap.__setitem__(("ke", li), o[0].float()) if live[0] else None))
        hs.append(at.v_proj.register_forward_hook(
            lambda m_, i, o, li=li: cap.__setitem__(("ve", li), o[0].float().view(T, H, D)) if live[0] else None))
    return hs


def install(name):
    global calib
    kind, run = METHODS[name]
    m = load()
    if kind == "tasq":
        st = torch.load(os.path.join(POOL, run, "tasq.pt"), map_location="cpu")
        tasq.install(m, st)
        return m
    ck = torch.load(os.path.join(POOL, run, "bottleneck.pt"), map_location="cpu", weights_only=False)
    if kind == "init":   # closed-form init exactly as kvb_train.py does it for seed 0
        if calib is None:
            calib = kvb.collect_inputs(ref, kvb.pack(tok, kvb.c4_texts("train", 0), 32768 + T, T), max_tokens=32768)
        bns, _ = kvb.install(m, ck["spec"], calib, n_per_update=4 * T, beta=ck.get("beta", 0.25), seed=0, verbose=False)
    else:
        bns, _ = kvb.install(m, ck["spec"], calib=None, beta=ck.get("beta", 0.25), verbose=False)
        kvb.load_state(bns, ck["state"])
    for bn in bns:
        bn.eval()
    return m


# ---------------------------------------------------------------- method-independent stats
pos = torch.arange(T, device=dev).unsqueeze(0)
with torch.no_grad():
    cos, sin = ref.model.rotary_emb(ref.get_input_embeddings()(wins[:1].to(dev)), pos)
cos, sin = cos[0].float(), sin[0].float()
causal = torch.ones(T, T, device=dev, dtype=torch.bool).tril()
n_pairs = causal.sum().item()

out = {"model": MODEL, "n_windows": a.n_windows, "T": T, "layers": L, "heads": H, "q_heads": NQ, "head_dim": D,
       "token_ids": wins.reshape(-1).clone(), "position": torch.arange(T).repeat(a.n_windows),
       "M_num": torch.zeros(L, H, D, dtype=torch.double), "M_den": 0.0,
       "mass": torch.zeros(L, N), "ch_k2": torch.zeros(L, H, D), "ch_v2": torch.zeros(L, H, D),
       "o2": torch.zeros(L), "tok_k2": torch.zeros(L, N), "tok_v2": torch.zeros(L, N), "methods": {}}



def ref_window(w, first):
    """Run the original model on window w; return what the methods are compared with (on GPU).
    On the first pass over the windows, also accumulate the method-independent statistics."""
    hs = hook_ref(ref)
    cap.clear()
    try:
        logits = ref(wins[w:w + 1].to(dev)).logits[0].float()
    finally:
        for h in hs:
            h.remove()
    lp = F.log_softmax(logits, -1)
    del logits
    tgt = wins[w, 1:].to(dev)
    st = {"lp": lp, "nll": -lp[:-1].gather(1, tgt[:, None])[:, 0]}
    sl = slice(w * T, (w + 1) * T)
    for li in range(L):
        q = rope(cap[("q", li)], cos, sin)                                   # (NQ, T, D)
        k, v = cap[("k", li)], cap[("v", li)]                               # (T, H, D)
        kr = rope(k.transpose(0, 1), cos, sin).repeat_interleave(REP, 0)    # (NQ, T, D)
        att = torch.softmax((q @ kr.transpose(1, 2) / math.sqrt(D)).masked_fill(~causal, float("-inf")), -1)
        if first:
            o = att @ v.transpose(0, 1).repeat_interleave(REP, 0)
            out["M_num"][li] += tasq.causal_diag_m(q, cos, sin, H).cpu()
            out["mass"][li, sl] = att.sum(1).mean(0).cpu()                 # attention received per token
            out["ch_k2"][li] += k.pow(2).sum(0).cpu()
            out["ch_v2"][li] += v.pow(2).sum(0).cpu()
            out["o2"][li] += o.pow(2).sum().cpu()
            out["tok_k2"][li, sl] = k.pow(2).sum((1, 2)).cpu()
            out["tok_v2"][li, sl] = v.pow(2).sum((1, 2)).cpu()
        st[li] = {"x": cap[("x", li)], "q": q, "k": k, "v": v, "att": att}
    if first:
        out["M_den"] += T * (T + 1) / 2
    return st


def layer_stats(acc, li, sl, st, kh, vh):
    """Accumulate the error of one layer of one window. kh, vh: (T, H, D) method outputs."""
    dk, dv = kh - st["k"], vh - st["v"]
    acc["ch_dk2"][li] += dk.pow(2).sum(0).cpu()
    acc["ch_dv2"][li] += dv.pow(2).sum(0).cpu()
    acc["tok_dk2"][li, sl] = dk.pow(2).sum((1, 2)).cpu()
    acc["tok_dv2"][li, sl] = dv.pow(2).sum((1, 2)).cpu()
    q, att = st["q"], st["att"]
    dkr = rope(dk.transpose(0, 1), cos, sin).repeat_interleave(REP, 0)
    e2 = ((q @ dkr.transpose(1, 2)) / math.sqrt(D)).pow(2) * causal          # (NQ, T, T) squared logit error
    acc["logit_sse"][li] += e2.sum().cpu()
    acc["logit_att_sse"][li] += (att * e2).sum().cpu()
    nq_per_key = causal.sum(0)                                              # queries s >= t per key t
    acc["tok_logit"][li, sl] = (e2.sum(1).mean(0) / nq_per_key).cpu()
    do = att @ dv.transpose(0, 1).repeat_interleave(REP, 0)
    acc["o_err"][li] += do.pow(2).sum().cpu()


for name in a.methods.split(","):
    t0 = time.time()
    m = install(name)
    hs = hook_method(m)
    attns = kvb._attn_layers(m)
    res = {}
    for mode in ("local", "e2e"):
        res[mode] = {k: torch.zeros(L, H, D) for k in ("ch_dk2", "ch_dv2")}
        res[mode] |= {k: torch.zeros(L, N) for k in ("tok_dk2", "tok_dv2", "tok_logit")}
        res[mode] |= {k: torch.zeros(L) for k in ("logit_sse", "logit_att_sse", "o_err")}
    res["e2e"]["kl"] = torch.zeros(N)
    res["e2e"]["dnll"] = torch.zeros(N - a.n_windows)
    with torch.no_grad():
        for w in range(a.n_windows):
            st = ref_window(w, first=not out["methods"])
            sl = slice(w * T, (w + 1) * T)
            live[0] = True
            cap.clear()
            lp = F.log_softmax(m(wins[w:w + 1].to(dev)).logits[0].float(), -1)
            rlp = st["lp"]
            res["e2e"]["kl"][sl] = (rlp.exp() * (rlp - lp)).sum(-1).cpu()
            tgt = wins[w, 1:].to(dev)
            res["e2e"]["dnll"][w * (T - 1):(w + 1) * (T - 1)] = (-lp[:-1].gather(1, tgt[:, None])[:, 0] - st["nll"]).cpu()
            live[0] = False
            for li in range(L):
                layer_stats(res["e2e"], li, sl, st[li], cap[("ke", li)], cap[("ve", li)])
                at, x = attns[li], st[li]["x"]
                kh = at.k_norm(at.k_proj(x).view(1, T, H, D))[0].float()       # same input as the original
                vh = at.v_proj(x)[0].float().view(T, H, D)
                layer_stats(res["local"], li, sl, st[li], kh, vh)
    for h in hs:
        h.remove()
    out["methods"][name] = res
    del m
    torch.cuda.empty_cache()
    rel = (res["local"]["ch_dk2"].sum() / out["ch_k2"].sum()).item()
    print(f"[kverr] {name}: local rel K err {rel:.3f}, e2e mean KL {res['e2e']['kl'].mean():.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(out, a.out)
print(f"[kverr] wrote {a.out}", flush=True)
