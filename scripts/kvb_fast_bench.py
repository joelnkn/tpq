"""Where does TPQ's inference time go, and how much does the fast path (kvcluster/kvb_fast.py) recover?

  python scripts/kvb_fast_bench.py --ckpt $KV_POOL/kvb/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt

On real bottleneck inputs (C4 text through the trained model) it reports, summed over all layers:
  - the reference bottleneck's time and its split into encoder / search / lookup / decoder,
  - each fast variant's time, at a prefill shape (B x T tokens) and at decode shapes (B x 1),
  - how many codes each variant changes relative to the reference, and its C4 bits per byte.
Writes results/kvb/speed/fast_bench_<gpu>.json.
"""
import argparse
import json
import os
import statistics
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--ckpt", required=True)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seq-len", type=int, default=2016)
p.add_argument("--n-c4", type=int, default=128)
p.add_argument("--out")
a = p.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from kvcluster import kvb_fast  # noqa: E402

dev = "cuda"
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
bns, _ = kvb.install(model, ck["spec"], beta=ck.get("beta", 0.25), verbose=False)
kvb.load_state(bns, ck["state"])
for bn in bns:
    bn.eval()
    bn.quant.track_usage = False
attns = kvb._attn_layers(model)
gpu = torch.cuda.get_device_name()
print(f"{gpu}  torch {torch.__version__}  spec {ck['spec']}", flush=True)


def sync():
    torch.cuda.synchronize()


def timed(fn, reps):
    fn(); fn()
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# ---- real inputs to every layer's bottleneck
ids = kvb.pack(tok, kvb.c4_texts("validation", 0), a.batch * a.seq_len + a.seq_len, a.seq_len)[:a.batch].to(dev)
xs = {}
hooks = [bn.register_forward_pre_hook(lambda mod, args, li=li: xs.setdefault(li, args[0].detach()))
         for li, bn in enumerate(bns)]
with torch.inference_mode():
    model(ids, logits_to_keep=1)
for h in hooks:
    h.remove()
X = [xs[i] for i in range(len(bns))]
N = X[0].shape[0] * X[0].shape[1]
print(f"captured {len(X)} layers x {tuple(X[0].shape)} ({N} tokens)", flush=True)

out = {"meta": {"gpu": gpu, "torch": torch.__version__, "model": a.model, "ckpt": a.ckpt, "spec": ck["spec"],
                "tokens": N, "batch": a.batch, "seq_len": a.seq_len}, "variants": {}}


def ref_parts(bn, x):
    """Reference arithmetic, split into its stages. Returns kv, idx and per-stage seconds."""
    t = {}
    sync(); t0 = time.perf_counter()
    u = bn.enc(x.float()); sync(); t["enc"] = time.perf_counter() - t0; t0 = time.perf_counter()
    q = bn.quant
    xs_ = q._split(u)
    idx = q._assign(xs_); sync(); t["search"] = time.perf_counter() - t0; t0 = time.perf_counter()
    z = torch.gather(q.codebook, 1, idx.unsqueeze(-1).expand(-1, -1, q.ds)).transpose(0, 1).reshape(u.shape)
    sync(); t["lookup"] = time.perf_counter() - t0; t0 = time.perf_counter()
    kv = bn.dec(z).to(x.dtype); sync(); t["dec"] = time.perf_counter() - t0
    return kv, idx.T, t


with torch.inference_mode():
    # ---- reference: total, stage split, and the original projections it replaces
    ref_kv, ref_idx, parts = [], [], {}
    for bn, x in zip(bns, X):
        ref_parts(bn, x)
        kv, idx, t = ref_parts(bn, x)
        ref_kv.append(kv); ref_idx.append(idx)
        for k, v in t.items():
            parts[k] = parts.get(k, 0.0) + v

    def run_ref():
        for bn, x in zip(bns, X):
            bn(x); bn._x = bn._kv = None

    def run_orig():
        for at, x in zip(attns, X):
            at.k_proj.orig(x); at.v_proj.orig(x)

    t_ref, t_orig = timed(run_ref, 5), timed(run_orig, 5)
    out["reference"] = {"prefill_ms": 1e3 * t_ref, "stages_ms": {k: 1e3 * v for k, v in parts.items()},
                        "orig_projections_ms": 1e3 * t_orig}
    print(f"prefill ({N} tokens, all layers): reference {1e3 * t_ref:.1f} ms   "
          f"stages {{{', '.join(f'{k} {1e3 * v:.1f}' for k, v in parts.items())}}}   "
          f"original k/v projections {1e3 * t_orig:.1f} ms", flush=True)
    dec = {}
    for B in (1, 8, 32):
        xd = [x[:B, -1:].contiguous() for x in X]

        def run_ref_d():
            for bn, x in zip(bns, xd):
                bn(x); bn._x = bn._kv = None

        def run_orig_d():
            for at, x in zip(attns, xd):
                at.k_proj.orig(x); at.v_proj.orig(x)
        dec[B] = (1e3 * timed(run_ref_d, 30), 1e3 * timed(run_orig_d, 30))
    out["reference"]["decode_ms"] = {B: v[0] for B, v in dec.items()}
    out["reference"]["orig_decode_ms"] = {B: v[1] for B, v in dec.items()}
    print("decode step, all layers (ms): " + "  ".join(f"B={B}: reference {v[0]:.2f}, original {v[1]:.2f}"
                                                         for B, v in dec.items()), flush=True)

    # ---- quality of the reference
    evalsets = kvb.make_evalsets(tok, ["c4"], n_c4=a.n_c4)
    ref_eval = kvb.evaluate(model, evalsets)["c4"]
    out["reference"]["c4_bpb"] = ref_eval["bpb"]

    # ---- fast variants
    VARIANTS = [("torch fp32, cached tables", dict(mat_dtype=torch.float32, search="torch"), False),
                ("torch fp32 + TF32", dict(mat_dtype=torch.float32, search="torch"), True),
                ("fused fp32", dict(mat_dtype=torch.float32), False),
                ("fused fp32 + TF32", dict(mat_dtype=torch.float32), True),
                ("fused bf16", dict(mat_dtype=torch.bfloat16), False),
                ("fused bf16, 2 warps", dict(mat_dtype=torch.bfloat16, num_warps=2), False),
                ("fused bf16, 1 warp", dict(mat_dtype=torch.bfloat16, num_warps=1), False),
                ("fused bf16, 1 warp, block 16", dict(mat_dtype=torch.bfloat16, num_warps=1, block_n=16), False),
                ("fused bf16, 2 warps, block 16", dict(mat_dtype=torch.bfloat16, num_warps=2, block_n=16), False),
                ("fused bf16, 2 warps, block 64", dict(mat_dtype=torch.bfloat16, num_warps=2, block_n=64), False),
                ("fused fp32, 2 warps", dict(mat_dtype=torch.float32, num_warps=2), False),
                ("fused bf16, 8 warps", dict(mat_dtype=torch.bfloat16, num_warps=8), False),
                ("fused bf16, block 16", dict(mat_dtype=torch.bfloat16, block_n=16), False),
                ("fused bf16, block 128, 8 warps", dict(mat_dtype=torch.bfloat16, block_n=128, num_warps=8), False)]
    for name, kw, tf32 in VARIANTS:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        try:
            fast = kvb_fast.accelerate(model, **kw)

            def run_fast():
                for f, x in zip(fast, X):
                    f(x); f._x = f._kv = None
            t_fast = timed(run_fast, 5)
            r = {"prefill_ms": 1e3 * t_fast, "decode_ms": {}}
            for B in (1, 8, 32):
                xd = [x[:B, -1:].contiguous() for x in X]

                def run_fast_d():
                    for f, x in zip(fast, xd):
                        f(x); f._x = f._kv = None
                r["decode_ms"][B] = 1e3 * timed(run_fast_d, 30)
            same = tot = 0
            err = []
            for f, x, kv, idx in zip(fast, X, ref_kv, ref_idx):
                same += (f.codes(x).reshape(-1, f.m) == idx).sum().item() if kw.get("search") != "torch" else 0
                tot += idx.numel()
                o = f(x); f._x = f._kv = None
                err.append(((o.float() - kv.float()).pow(2).sum() / kv.float().pow(2).sum()).sqrt().item())
            r["codes_changed"] = None if kw.get("search") == "torch" else 1 - same / tot
            r["kv_rel_err_mean"] = sum(err) / len(err)
            ev = kvb.evaluate(model, evalsets)["c4"]
            r["c4_bpb"] = ev["bpb"]
            m_, lo, hi = kvb.paired_ci(ev["win_bpb"], ref_eval["win_bpb"])
            r["c4_bpb_minus_ref"] = [m_, lo, hi]
            out["variants"][name] = r
            print(f"{name:28s} prefill {r['prefill_ms']:8.1f} ms ({t_ref / t_fast:5.1f}x)   decode "
                  + " ".join(f"B={B} {v:.2f}" for B, v in r["decode_ms"].items())
                  + (f"   codes changed {r['codes_changed']:.2e}" if r["codes_changed"] is not None else "")
                  + f"   kv rel err {r['kv_rel_err_mean']:.1e}   C4 {r['c4_bpb']:.4f} ({m_:+.4f} [{lo:+.4f}, {hi:+.4f}])",
                  flush=True)
        except Exception:
            out["variants"][name] = {"error": traceback.format_exc()[-1500:]}
            print(f"{name}: FAILED\n{traceback.format_exc()[-1500:]}", flush=True)
        finally:
            kvb_fast.restore(model)
            torch.backends.cuda.matmul.allow_tf32 = False

path = a.out or os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "speed",
                             f"fast_bench_{gpu.split()[-1].lower()}.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote {path}")
