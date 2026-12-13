"""Where does a decode step over a code cache spend its time: the key path or the value path?

    python scripts/kvb_value_path.py --out results/kvb/speed/value_path_l40s.json

For tpq, fsq and tasq with a code cache holding 32 sequences x 2,048 tokens (65,536 cached tokens), this times,
summed over all 28 layers, the pieces of one decode step:

  key path (has key normalisation and RoPE)      value path (has neither)
    latent      codes -> latents                   decode      codes -> latents -> value half of the decoder
    + decoder   key half of the decoder            + sum       ... then the attention-weighted sum of those values
    + k_norm                                       pooled      attention-weighted sum of the *latents*, one decode
    + RoPE
    + scores    q . k for every cached token

and two whole steps: "dense" (rebuild all keys and values, then the model's own attention; kvb_real default)
and "streamed" (scores from key chunks + pooled values; kvb_real pool=True). Each row is cumulative: it runs
everything above it too, so a stage's own cost is the difference from the row before.

It also checks quality on real text: C4 validation, teacher-forced one token at a time through the cache, for
the simulated cache, the dense code cache and the streamed code cache.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kvcluster import kvb, kvb_real  # noqa: E402
import kvb_ttft_tpot as tt  # noqa: E402


@torch.inference_mode()
def decode_nll(model, ids, kind, prompt: int, steps: int):
    """Teacher-forced NLL (nats per token) of ids[:, prompt+1 : prompt+1+steps], one token at a time through the cache."""
    B = ids.shape[0]
    cache = tt.make_cache(model, kind, prompt + steps + 1, batch=B)
    lg = model(input_ids=ids[:, :prompt], cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    nll = []
    for i in range(steps):
        tgt = ids[:, prompt + i]
        nll.append(F.cross_entropy(lg.float(), tgt, reduction="none"))
        lg = model(input_ids=tgt[:, None], cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    return torch.stack(nll, 1).flatten().cpu().tolist()                 # (B * steps,)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", default="fsq,tpq,tasq")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--nll-batch", type=int, default=16)
    p.add_argument("--nll-prompt", type=int, default=512)
    p.add_argument("--nll-steps", type=int, default=256)
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "speed", "value_path.json"))
    p.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb"))
    p.add_argument("--run-suffix", default="_repro")
    p.add_argument("--tune-file", help="kvb_real tuning file (scripts/kvb_real_tune.py) to load over the defaults")
    a = p.parse_args()
    if a.tune_file:
        from kvcluster import kvb_real as _kr
        _kr.apply_tune(a.tune_file)
        print("tuning:", _kr.CHUNK, _kr.CHUNK_STREAM, _kr.TUNE, flush=True)
    ns = argparse.Namespace(model="Qwen/Qwen3-0.6B-Base", dtype="bfloat16", ckpt_dir=a.ckpt_dir, run_prefix="",
                            run_suffix=a.run_suffix, require_trained=True, ratio=16, ds=4, tasq_g=8, tasq_bits=8)
    dev, sync = torch.device("cuda"), torch.cuda.synchronize
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ns.model)
    seq = a.nll_prompt + a.nll_steps + 1
    text = kvb.pack(tok, kvb.c4_texts("validation", 0), (a.nll_batch + 1) * seq, seq)[:a.nll_batch].to(dev)
    out = {"meta": {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "batch": a.batch,
                    "tokens": a.tokens, "cached_tokens": a.batch * a.tokens, "nll": f"C4 validation, {a.nll_batch} x "
                    f"{a.nll_steps} tokens after a {a.nll_prompt}-token prompt", "started": time.strftime("%Y-%m-%d %H:%M:%S")},
           "methods": {}}

    for base in a.methods.split(","):
        model, info = tt.build(base + "-pool", ns, dev)
        res = {"info": {k: v for k, v in info.items() if k != "spec"}}
        print(f"== {base}: {res['info']}", flush=True)

        # ---- quality on real text through the decode path
        nll = {kind: decode_nll(model, text, kind, a.nll_prompt, a.nll_steps) for kind in ("prealloc", "codes", "codes-pool")}
        res["nll"] = {k: sum(v) / len(v) for k, v in nll.items()}
        res["nll_dense_minus_simulated"] = kvb.paired_ci(nll["codes"], nll["prealloc"])
        res["nll_streamed_minus_simulated"] = kvb.paired_ci(nll["codes-pool"], nll["prealloc"])
        print(f"{base} decode NLL: simulated {res['nll']['prealloc']:.4f}  dense codes {res['nll']['codes']:.4f}  streamed "
              f"{res['nll']['codes-pool']:.4f}  streamed - simulated {res['nll_streamed_minus_simulated']}", flush=True)

        # ---- timing
        B, T = a.batch, a.tokens
        cache = kvb_real.make_code_cache(model, T, B)
        ids = torch.randint(0, model.config.vocab_size, (B, T), generator=torch.Generator().manual_seed(0)).to(dev)
        with torch.inference_mode():
            model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
            L0 = cache.layers[0]
            H, D = L0.H, L0.D
            Gq = model.config.num_attention_heads // H
            g = torch.Generator(device=dev).manual_seed(0)
            qg = torch.randn(B, H, Gq, D, device=dev, generator=g).to(L0.cos.dtype)
            w = torch.softmax(torch.randn(B, H, Gq, T, device=dev, generator=g), -1)
            wb = w.to(L0.cos.dtype)
            attns = kvb._attn_layers(model)

            def per_chunk(fn):
                def run():
                    for L, attn in zip(cache.layers, attns):
                        for s, e in L._chunks():
                            fn(L, attn, s, e)
                return run

            stages = {}
            if base != "tasq":
                def k_lin(L, s, e):
                    f = L.fast
                    return F.linear(L._latent(s, e), f.dec_w[:f.n_k], f.dec_b[:f.n_k]).view(e - s, B, H, D)

                def v_lin(L, s, e):
                    f = L.fast
                    return F.linear(L._latent(s, e), f.dec_w[f.n_k:], f.dec_b[f.n_k:]).view(e - s, B, H, D)
                stages["key: latent"] = per_chunk(lambda L, at, s, e: L._latent(s, e))
                stages["key: + decoder (key half)"] = per_chunk(lambda L, at, s, e: k_lin(L, s, e))
                stages["key: + k_norm"] = per_chunk(lambda L, at, s, e: at.k_norm(k_lin(L, s, e)))
                stages["key: + RoPE"] = per_chunk(lambda L, at, s, e: L.keys_tm(s, e))
                stages["value: decode (latent + value half)"] = per_chunk(lambda L, at, s, e: v_lin(L, s, e))
                stages["value: + weighted sum"] = per_chunk(
                    lambda L, at, s, e: torch.matmul(wb[..., s:e], v_lin(L, s, e).permute(1, 2, 0, 3)))
            else:
                stages["key: codeword, un-permute, rescale + RoPE"] = per_chunk(lambda L, at, s, e: L.keys_tm(s, e))
                stages["value: decode (codeword lookup)"] = per_chunk(lambda L, at, s, e: L.values_tm(s, e))
                stages["value: + weighted sum"] = per_chunk(
                    lambda L, at, s, e: torch.matmul(wb[..., s:e], L.values_tm(s, e).permute(1, 2, 0, 3)))

            def all_scores():
                for L in cache.layers:
                    L.scores(qg)

            def all_pool():
                for L in cache.layers:
                    L.pool_values(w)

            def dense_step():
                for L in cache.layers:                 # as the model's own decode step: the Gq queries of a key head
                    K, V = L.rebuild_all()             # are packed as (B, H, Gq, D), so K and V are not repeated
                    F.scaled_dot_product_attention(qg, K, V)

            def streamed_step():
                for L in cache.layers:
                    L.pool_values(torch.softmax(L.scores(qg) * D ** -0.5, -1))

            def all_scores_torch():
                for L in cache.layers:
                    L.scores_torch(qg)

            def all_pool_torch():
                kvb_real.TUNE["fused_pool"] = False
                try:
                    all_pool()
                finally:
                    kvb_real.TUNE["fused_pool"] = True

            K0, V0 = (t.clone() for t in cache.layers[0].rebuild_all())               # one layer's dense keys and values

            def dense_attention_only():                                               # what an uncompressed cache pays
                for _ in cache.layers:
                    F.scaled_dot_product_attention(qg, K0, V0)

            stages["key: + scores, torch ops (whole key path)"] = all_scores_torch
            stages["key: fused kernel (whole key path)"] = all_scores
            stages["value: pooled, torch ops (latents to memory)"] = all_pool_torch
            stages["value: pooled, fused kernel (whole value path)"] = all_pool
            stages["reference: attention on dense K/V, no rebuild"] = dense_attention_only
            stages["step: dense (rebuild + attention)"] = dense_step
            stages["step: streamed (scores + pooled values)"] = streamed_step

            res["ms"] = {}
            for name, fn in stages.items():
                ts = []
                for _ in range(2 + a.repeats):
                    sync()
                    t0 = time.perf_counter()
                    fn()
                    sync()
                    ts.append(1e3 * (time.perf_counter() - t0))
                res["ms"][name] = statistics.median(ts[2:])
                print(f"{base:5s} {name:48s} {res['ms'][name]:8.1f} ms", flush=True)
        out["methods"][base] = res
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        del model, cache
        torch.cuda.empty_cache()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
