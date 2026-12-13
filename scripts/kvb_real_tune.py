"""Tune the code-cache kernels (kvcluster/kvb_real.py) for each method, and time one decode step's cache work.

    python scripts/kvb_real_tune.py --out results/kvb/speed/real_tune_l40s.json

For tpq, fsq and tasq: fill a code cache with one prompt pass (32 sequences x 2,048 tokens), then time, over all
layers and all 65,536 cached tokens, the two ways a decode step can use the codes:

  dense      rebuild every key and value (kvb_real default; also what resume() does once)
  streamed   attention scores from key chunks + pooled values (pool=True)

Settings are swept one at a time, keeping the best so far: the codeword lookup (layout, tokens per program,
warps), the method's own code-to-latent kernel, the fused score kernel, then the chunk size for each mode.
The result's "best" block is what kvb_real.apply_tune() loads. Median of --repeats after warm-up.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kvcluster import kvb_real  # noqa: E402
import kvb_ttft_tpot as tt  # noqa: E402

LOOKUP = [("cols", 128, 1), ("rows", 1, 1), ("rows", 2, 1), ("rows", 4, 1), ("rows", 8, 1), ("rows", 2, 2), ("rows", 4, 2),
          ("rows", 4, 4), ("rows", 8, 4), ("rows", 16, 4), ("rows", 16, 8),
          ("rows3", 1, 1), ("rows3", 1, 4), ("rows3", 2, 4), ("rows3", 4, 4), ("rows3", 4, 8)]
OWN = {"fsq": ("unpack", [(256, 1), (1024, 1), (1024, 4), (4096, 4)]),
       "tasq": ("tasq_key", [(8, 1), (16, 4), (32, 4)])}
SCORE = [(4, 1), (8, 1), (16, 1), (8, 2), (16, 2), (16, 4), (32, 4), (64, 4), (32, 8)]
# pooled values: (latents per program, tokens per iteration, tokens per program, warps); tasq without the first
POOL = {"lat": [(32, 16, 1024, 4), (64, 16, 1024, 4), (128, 8, 1024, 4), (64, 8, 1024, 4), (32, 32, 1024, 4),
                (16, 32, 1024, 2), (64, 16, 256, 4), (64, 16, 2048, 4), (64, 16, 1024, 8), (32, 16, 512, 2)],
        "tasq": [(16, 1024, 4), (32, 1024, 4), (64, 1024, 4), (16, 256, 4), (32, 256, 4), (32, 2048, 4), (16, 1024, 2),
                 (32, 1024, 8), (8, 512, 1)]}
# in-kernel decoder product: (rows per program, latents per iteration, warps)
DOT = [(64, 32, 4), (32, 32, 4), (64, 64, 4), (128, 32, 4), (64, 32, 8), (128, 64, 8), (128, 32, 8), (32, 16, 2), (64, 16, 4)]
BAND = [(8, 4), (8, 2), (4, 1), (4, 2), (16, 4), (16, 8), (8, 8), (2, 1)]      # per-frequency decoder: (rows, warps)
CHUNKS = [1024, 2048, 4096, 8192, 16384, 32768, 65536]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", default="tpq,fsq,tasq")
    p.add_argument("--ratio", type=int, default=16)
    p.add_argument("--tasq-bits", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "speed", "real_tune.json"))
    p.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb"))
    p.add_argument("--run-suffix", default="_repro")
    p.add_argument("--fsq-tag", default="", help="FSQ run-name tag after the ratio, e.g. _L4 (see kvb_ttft_tpot.py)")
    a = p.parse_args()
    ns = argparse.Namespace(model="Qwen/Qwen3-0.6B-Base", dtype="bfloat16", ckpt_dir=a.ckpt_dir, run_prefix="",
                            run_suffix=a.run_suffix, require_trained=True, ratio=a.ratio, ds=4, tasq_g=8, tasq_bits=a.tasq_bits,
                            fsq_tag=a.fsq_tag)
    dev, sync = torch.device("cuda"), torch.cuda.synchronize
    out = {"meta": {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "batch": a.batch,
                    "tokens": a.tokens, "cached_tokens": a.batch * a.tokens,
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}, "methods": {},
           "best": {"CHUNK": {}, "CHUNK_STREAM": {}, "TUNE": {"lookup": {}, "pool": {}}}}
    B, T = a.batch, a.tokens

    for kind in a.methods.split(","):
        model, info = tt.build(kind + "-pool", ns, dev)
        print(f"== {kind}: { {k: v for k, v in info.items() if k != 'spec'} }", flush=True)
        cache = kvb_real.make_code_cache(model, T, B)
        ids = torch.randint(0, model.config.vocab_size, (B, T), generator=torch.Generator().manual_seed(0))
        res = {"code_bytes_per_token_per_layer": kvb_real.code_bytes_per_token(model) / len(cache.layers)}
        with torch.inference_mode():
            model(input_ids=ids.to(dev), cache=cache, use_cache=True, logits_to_keep=1)
            L0 = cache.layers[0]
            Gq = model.config.num_attention_heads // L0.H
            qg = torch.randn(B, L0.H, Gq, L0.D, device=dev, generator=torch.Generator(device=dev).manual_seed(0)).to(L0.cos.dtype)

            # the fused score kernel must agree with the torch-op key path (to bf16 rounding) before anything is timed
            res["fused_vs_torch_scores"] = {}
            for li in (0, len(cache.layers) // 2, len(cache.layers) - 1):
                ref, new = cache.layers[li].scores_torch(qg), cache.layers[li].scores(qg)
                err, scale = (ref - new).abs().max().item(), ref.abs().max().item()
                res["fused_vs_torch_scores"][li] = {"max_abs_diff": err, "max_abs_score": scale}
                print(f"{kind} layer {li}: fused vs torch scores, max |diff| {err:.4f} of max |score| {scale:.2f}", flush=True)
                assert err < 0.05 * scale, "fused score kernel disagrees with the torch key path"

            # ... and so must the pooled-value kernel with the pooled values built from torch ops
            wchk = torch.softmax(torch.randn(B, L0.H, Gq, T, device=dev, generator=torch.Generator(device=dev).manual_seed(1)), -1)
            res["fused_vs_torch_pool"] = {}
            for li in (0, len(cache.layers) // 2, len(cache.layers) - 1):
                kvb_real.TUNE["fused_pool"] = False
                ref = cache.layers[li].pool_values(wchk).float()
                kvb_real.TUNE["fused_pool"] = True
                new = cache.layers[li].pool_values(wchk).float()
                err, scale = (ref - new).abs().max().item(), ref.abs().max().item()
                res["fused_vs_torch_pool"][li] = {"max_abs_diff": err, "max_abs_value": scale}
                print(f"{kind} layer {li}: fused vs torch pooled values, max |diff| {err:.5f} of max |value| {scale:.3f}", flush=True)
                assert err < 0.02 * scale, "fused pooled-value kernel disagrees with the torch value path"

            def dense():
                for layer in cache.layers:
                    k, v = layer.rebuild_all()
                    del k, v

            def streamed():
                for layer in cache.layers:
                    layer.pool_values(torch.softmax(layer.scores(qg) * L0.D ** -0.5, -1))

            def ms(fn):
                ts = []
                for _ in range(2 + a.repeats):
                    sync()
                    t0 = time.perf_counter()
                    fn()
                    sync()
                    ts.append(1e3 * (time.perf_counter() - t0))
                return statistics.median(ts[2:])

            def sweep(label, values, setter, fn):
                r = {}
                for v in values:
                    setter(v)
                    r[json.dumps(v)] = ms(fn)
                    print(f"{kind:5s} {label:22s} {str(v):22s} {r[json.dumps(v)]:8.1f} ms", flush=True)
                best = json.loads(min(r, key=r.get))
                setter(best)
                res[label] = r
                return best

            def set_chunk(attr):
                def f(c):
                    for layer in cache.layers:
                        setattr(layer, attr, c)
                return f

            if kind in ("tpq", "tasq"):
                best = sweep("lookup (dense)", LOOKUP, lambda v: kvb_real.TUNE["lookup"].__setitem__(kind, tuple(v)), dense)
                out["best"]["TUNE"]["lookup"][kind] = best
            if kind in OWN:
                key, vals = OWN[kind]
                out["best"]["TUNE"][key] = sweep(f"{key} (dense)", vals, lambda v: kvb_real.TUNE.__setitem__(key, tuple(v)), dense)
            banded = kind == "tpq" and L0._consts()["wb"] is not None
            res["key_decoder"] = "per-frequency (structured)" if banded else "free"
            skey = "tasq_score" if kind == "tasq" else "score"
            if banded:
                out["best"]["TUNE"]["band"] = sweep("band (streamed)", BAND,
                                                    lambda v: kvb_real.TUNE.__setitem__("band", tuple(v)), streamed)
            else:
                best = sweep(f"{skey} (streamed)", SCORE, lambda v: kvb_real.TUNE.__setitem__(skey, tuple(v)), streamed)
                if kind != "fsq":                    # tpq and fsq share the kernel; keep tpq's setting for both
                    out["best"]["TUNE"][skey] = best
            pk = "tasq" if kind == "tasq" else "lat"
            out["best"]["TUNE"]["pool"][kind] = sweep("pool (streamed)", POOL[pk],
                                                      lambda v: kvb_real.TUNE["pool"].__setitem__(kind, tuple(v)), streamed)
            out["best"]["CHUNK"][kind] = sweep("chunk (dense)", CHUNKS, set_chunk("chunk"), dense)
            out["best"]["CHUNK_STREAM"][kind] = sweep("chunk (streamed)", CHUNKS, set_chunk("chunk_stream"), streamed)
            res["dense_ms"], res["streamed_ms"] = ms(dense), ms(streamed)
            if kind != "tasq" and not banded:        # the same step with the decoder product inside the score kernel
                kvb_real.TUNE["score_path"][kind] = "dot"
                res["dot_vs_torch_scores"] = {}
                for li in (0, len(cache.layers) // 2, len(cache.layers) - 1):
                    ref, new = cache.layers[li].scores_torch(qg), cache.layers[li].scores(qg)
                    err, scale = (ref - new).abs().max().item(), ref.abs().max().item()
                    res["dot_vs_torch_scores"][li] = {"max_abs_diff": err, "max_abs_score": scale}
                    print(f"{kind} layer {li}: in-kernel product vs torch scores, max |diff| {err:.4f} of max |score| "
                          f"{scale:.2f}", flush=True)
                    assert err < 0.05 * scale, "in-kernel-product score kernel disagrees with the torch key path"
                bd = sweep("dot (streamed)", [v for v in DOT if cache.layers[0].fast.G % v[1] == 0],
                           lambda v: kvb_real.TUNE["dot"].__setitem__(kind, tuple(v)), streamed)
                res["streamed_dot_ms"] = ms(streamed)
                path = "dot" if res["streamed_dot_ms"] < res["streamed_ms"] else "matmul"
                kvb_real.TUNE["score_path"][kind] = path
                out["best"]["TUNE"].setdefault("dot", {})[kind] = bd
                out["best"]["TUNE"].setdefault("score_path", {})[kind] = path
                res["score_path"] = path
                print(f"{kind}: streamed {res['streamed_ms']:.1f} ms with the torch product, "
                      f"{res['streamed_dot_ms']:.1f} ms with the in-kernel product -> {path}", flush=True)

            # fixed cost of a streamed step: the same calls on a cache too small for its size to matter
            small = kvb_real.make_code_cache(model, 64, 1, pool=True)
            model(input_ids=ids[:1, :32].to(dev), cache=small, use_cache=True, logits_to_keep=1)
            q1 = qg[:1].contiguous()

            def tiny():
                for layer in small.layers:
                    layer.pool_values(torch.softmax(layer.scores(q1) * L0.D ** -0.5, -1))
            res["overhead_ms"] = {}
            for pth in (["matmul", "dot"] if kind != "tasq" and not banded else ["own"]):
                if pth != "own":
                    kvb_real.TUNE["score_path"][kind], kvb_real.TUNE["dot_below"] = pth, 0
                res["overhead_ms"][pth] = ms(tiny)
            if kind != "tasq" and not banded:
                kvb_real.TUNE["score_path"][kind], kvb_real.TUNE["dot_below"] = res["score_path"], 2048
            print(f"{kind}: fixed cost of the cache part of a streamed step (32 cached tokens x 1): "
                  f"{ {k: round(v, 2) for k, v in res['overhead_ms'].items()} } ms", flush=True)
            kvb_real.TUNE["fused_scores"] = False
            res["streamed_torch_scores_ms"] = ms(streamed)
            kvb_real.TUNE["fused_scores"] = True
            kvb_real.TUNE["fused_pool"] = False
            res["streamed_torch_pool_ms"] = ms(streamed)
            kvb_real.TUNE["fused_pool"] = True
        out["methods"][kind] = res
        print(f"{kind}: dense {res['dense_ms']:.1f} ms, streamed {res['streamed_ms']:.1f} ms (torch scores "
              f"{res['streamed_torch_scores_ms']:.1f} ms, torch pooling {res['streamed_torch_pool_ms']:.1f} ms) for {B * T} cached tokens x {len(cache.layers)} layers", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        del model, cache
        torch.cuda.empty_cache()
    print(f"best: {out['best']}\nwrote {a.out}")


if __name__ == "__main__":
    main()
