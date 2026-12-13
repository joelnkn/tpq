"""Does the fast path (kvcluster/kvb_fast.py) change quality, and what does the same treatment do for FSQ?

  python scripts/kvb_fast_eval.py --tpq $KV_POOL/kvb/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt \
                                  --fsq $KV_POOL/kvb/fsq_r16_t1.5e+07_s0_repro/bottleneck.pt

For each checkpoint: C4 bits per byte, WikiText-2 and PG-19 perplexity with the reference path and with the
fast path (bf16 and fp32 matmuls), with paired intervals on per-window NLL; the fraction of stored codes that
change; and the time spent in the bottleneck at a prefill shape and at decode shapes.
Writes results/kvb/speed/fast_eval_<gpu>.json.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb, kvb_fast  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--tpq", required=True)
p.add_argument("--fsq", required=True)
p.add_argument("--tasq", help="a TaSQ calibration (tasq.pt): also check the fused search on TaSQ")
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seq-len", type=int, default=2016)
p.add_argument("--out")
a = p.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

dev = "cuda"
gpu = torch.cuda.get_device_name()
tok = AutoTokenizer.from_pretrained(a.model)
evalsets = kvb.make_evalsets(tok, ["c4", "wikitext", "pg19"])
ids = kvb.pack(tok, kvb.c4_texts("validation", 0), a.batch * a.seq_len + a.seq_len, a.seq_len)[:a.batch].to(dev)
out = {"meta": {"gpu": gpu, "torch": torch.__version__, "model": a.model, "tokens": a.batch * a.seq_len}}


def timed(fn, reps):
    fn(); fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)


def bottleneck_ms(mods, X):
    def run(xs):
        def f():
            for m, x in zip(mods, xs):
                m(x); m._x = m._kv = None
        return f
    r = {"prefill_ms": timed(run(X), 5)}
    for B in (1, 32):
        r[f"decode_B{B}_ms"] = timed(run([x[:B, -1:].contiguous() for x in X]), 30)
    return r


for kind, path in (("tpq", a.tpq), ("fsq", a.fsq)):
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    bns, _ = kvb.install(model, ck["spec"], beta=ck.get("beta", 0.25), verbose=False)
    kvb.load_state(bns, ck["state"])
    for bn in bns:
        bn.eval(); bn.quant.track_usage = False
    xs = {}
    hooks = [bn.register_forward_pre_hook(lambda mod, args, li=li: xs.setdefault(li, args[0].detach()))
             for li, bn in enumerate(bns)]
    with torch.inference_mode():
        model(ids, logits_to_keep=1)
        for h in hooks:
            h.remove()
        X = [xs[i] for i in range(len(bns))]
        attns = kvb._attn_layers(model)

        class Orig:                      # the two projections the bottleneck replaces
            def __init__(self, at): self.at = at
            def __call__(self, x): self.at.k_proj.orig(x); self.at.v_proj.orig(x)
        res = {"spec": ck["spec"], "original_projections": bottleneck_ms([Orig(at) for at in attns], X)}
        ref = kvb.evaluate(model, evalsets)
        res["reference"] = {**bottleneck_ms(bns, X), **{k: {x: v[x] for x in ("ppl", "nll", "bpb") if x in v} for k, v in ref.items()}}
        if kind == "tpq":
            ref_codes = [bn.quant._assign(bn.quant._split(bn.enc(x.float()))).T for bn, x in zip(bns, X)]
        else:
            ref_codes = [(torch.tanh(bn.enc(x.float()) + bn.quant.shift) * bn.quant.half - bn.quant.offset).round()
                         for bn, x in zip(bns, X)]
        for name, md in (("fast_bf16", torch.bfloat16), ("fast_fp32", torch.float32)):
            fast = kvb_fast.accelerate(model, mat_dtype=md)
            r = bottleneck_ms(fast, X)
            same = tot = 0
            for f, x, rc in zip(fast, X, ref_codes):
                c = f.codes(x).reshape(-1, f.m) if kind == "tpq" else f.levels(x)
                same += (c == rc.reshape(c.shape)).sum().item(); tot += c.numel()
            r["codes_changed"] = 1 - same / tot
            ev = kvb.evaluate(model, evalsets)
            for k, v in ev.items():
                m_, lo, hi = kvb.paired_ci(v["win_nll"], ref[k]["win_nll"])
                r[k] = {**{x: v[x] for x in ("ppl", "nll", "bpb") if x in v}, "nll_minus_ref": [m_, lo, hi]}
            res[name] = r
            kvb_fast.restore(model)
    out[kind] = res
    print(f"\n== {kind} {ck['spec']}")
    print(f"   original projections: prefill {res['original_projections']['prefill_ms']:.1f} ms, decode B=1 {res['original_projections']['decode_B1_ms']:.2f} ms")
    for name in ("reference", "fast_bf16", "fast_fp32"):
        r = res[name]
        print(f"   {name:10s} bottleneck prefill {r['prefill_ms']:7.1f} ms  decode B=1 {r['decode_B1_ms']:.2f} B=32 {r['decode_B32_ms']:.2f} ms"
              f"  | C4 bpb {r['c4']['bpb']:.4f}  WT2 ppl {r['wikitext']['ppl']:.3f}  PG19 ppl {r['pg19']['ppl']:.3f}"
              + ("" if name == "reference" else f"  | codes changed {r['codes_changed']:.2e}  dNLL "
                 + " ".join(f"{k} {r[k]['nll_minus_ref'][0]:+.4f} [{r[k]['nll_minus_ref'][1]:+.4f}, {r[k]['nll_minus_ref'][2]:+.4f}]" for k in ("c4", "wikitext", "pg19"))),
              flush=True)
    del model, bns, X, xs
    torch.cuda.empty_cache()

if a.tasq:
    from kvcluster import tasq
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    tasq.install(model, torch.load(a.tasq, map_location="cpu"))
    with torch.inference_mode():
        ref = kvb.evaluate(model, evalsets)
        kvb_fast.accelerate_tasq(model)
        ev = kvb.evaluate(model, evalsets)
    res = {"reference": {k: {x: v[x] for x in ("ppl", "nll", "bpb") if x in v} for k, v in ref.items()}, "fast": {}}
    for k, v in ev.items():
        m_, lo, hi = kvb.paired_ci(v["win_nll"], ref[k]["win_nll"])
        res["fast"][k] = {**{x: v[x] for x in ("ppl", "nll", "bpb") if x in v}, "nll_minus_ref": [m_, lo, hi]}
    out["tasq"] = res
    print("\n== tasq")
    for name in ("reference", "fast"):
        r = res[name]
        print(f"   {name:10s} C4 bpb {r['c4']['bpb']:.4f}  WT2 ppl {r['wikitext']['ppl']:.3f}  PG19 ppl {r['pg19']['ppl']:.3f}"
              + ("" if name == "reference" else "  | dNLL " + " ".join(
                  f"{k} {r[k]['nll_minus_ref'][0]:+.5f} [{r[k]['nll_minus_ref'][1]:+.5f}, {r[k]['nll_minus_ref'][2]:+.5f}]"
                  for k in ("c4", "wikitext", "pg19"))), flush=True)

path = a.out or os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "speed", f"fast_eval_{gpu.split()[-1].lower()}.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote {path}")
