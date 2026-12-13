"""Decode-once benchmark for the code caches (kvcluster/kvb_real.py): park a context as codes, resume it, generate.

    python scripts/kvb_resume.py --out results/kvb/speed/resume_l40s.json

For each compressed method and each (context, batch) cell:

  1. prompt pass into a code cache (nothing dense kept)             -> ttft_cold_ms   (= recompute from text)
     the context is now parked: only codes are in memory            -> mem_parked_gb
  2. resume: rebuild every layer's keys and values once, keep them  -> resume_ms
  3. first new token on the dense copy                              -> first_step_ms
     resume_to_first_ms = resume_ms + first_step_ms: the time to first token for a parked context
  4. further tokens on the dense copy                               -> tpot_active_ms, mem_active_gb
  5. park again (free the dense copy)

fp16 is run on the same grid for the dense TTFT and TPOT. Before timing, each method is checked on a small
prompt: logits after resume, after a keep-dense prompt pass, and after park -> resume in the middle of
generation must all equal the simulated cache's logits. Median of --repeats after one warm-up.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kvcluster import kvb, kvb_real  # noqa: E402
import kvb_ttft_tpot as tt  # noqa: E402


def step(model, tok, cache):
    return model(input_ids=tok, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]


@torch.inference_mode()
def check(model, dev, steps: int = 8):
    """Max |logit difference| against the simulated cache for three ways of using the code cache."""
    ids = torch.randint(0, model.config.vocab_size, (2, 512), generator=torch.Generator().manual_seed(3)).to(dev)
    cap = 512 + steps + 1

    def run(make, mid=None):
        cache = make()
        lg = [step(model, ids, cache).float()]
        for i in range(steps):
            if mid is not None and i == mid:
                kvb_real.park(cache)
                kvb_real.resume(cache)
            lg.append(step(model, feed[i] if feed else lg[-1].argmax(-1, keepdim=True), cache).float())
        return torch.stack(lg)

    feed = None
    ref = run(lambda: tt.make_cache(model, "prealloc", cap, batch=2))
    feed = [x.argmax(-1, keepdim=True) for x in ref]                      # every run is fed the same tokens

    def cold_then_resume():
        cache = kvb_real.make_code_cache(model, cap, 2)
        lg = [step(model, ids, cache).float()]
        kvb_real.resume(cache)
        for i in range(steps):
            lg.append(step(model, feed[i], cache).float())
        return torch.stack(lg)

    out = {"resume_after_prompt": (cold_then_resume() - ref).abs().max().item(),
           "keep_dense_prompt": (run(lambda: kvb_real.make_code_cache(model, cap, 2, keep_dense=True)) - ref).abs().max().item(),
           "park_resume_mid_generation": (run(lambda: kvb_real.make_code_cache(model, cap, 2, keep_dense=True), mid=4)
                                          - ref).abs().max().item(),
           "logit_scale": ref.abs().max().item()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", default="fp16,fsq-real,tpq-real,tasq-real")
    p.add_argument("--contexts", default="2048,8192,32768")
    p.add_argument("--batches", default="1,8,16,32")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "speed", "resume.json"))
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
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    out = {"meta": {"args": vars(a), "device": torch.cuda.get_device_name(), "gpu_mem_gb": total_gb,
                    "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
           "methods": {}, "cells": []}

    def save():
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    med = statistics.median
    gen = torch.Generator().manual_seed(0)
    for method in a.methods.split(","):
        model, info = tt.build(method, ns, dev)
        real = method.endswith("-real")
        if real:
            info["decode_once_max_logit_diff"] = check(model, dev)
        out["methods"][method] = info
        print(f"== {method}: { {k: v for k, v in info.items() if k != 'spec'} }", flush=True)
        dense_bytes = kvb.fp16_bytes(model) * kvb.dims(model)["n_layers"]
        code_bytes = kvb_real.code_bytes_per_token(model) if real else None
        for ctx in [int(x) for x in a.contexts.split(",")]:
            prompt_len = ctx - a.steps - 1
            for B in [int(x) for x in a.batches.split(",")]:
                cell = {"method": method, "context": ctx, "batch": B, "prompt_len": prompt_len,
                        "dense_gb": dense_bytes * B * ctx / 1e9}
                if real:
                    cell["codes_gb"] = code_bytes * B * ctx / 1e9
                if cell["dense_gb"] > 0.95 * total_gb:
                    cell["error"] = f"skipped: the dense cache is {cell['dense_gb']:.0f} GB (GPU has {total_gb:.0f} GB)"
                else:
                    prompt = torch.randint(0, model.config.vocab_size, (B, prompt_len), generator=gen).to(dev)
                    try:
                        with torch.inference_mode():
                            if not real:
                                tt.generate(model, prompt, tt.make_cache(model, "prealloc", ctx, batch=B), 2, sync)
                                torch.cuda.reset_peak_memory_stats()
                                r = [tt.generate(model, prompt, tt.make_cache(model, "prealloc", ctx, batch=B), a.steps, sync)[:2]
                                     for _ in range(a.repeats)]
                                cell.update(ttft_ms=1e3 * med(x[0] for x in r), tpot_ms=1e3 * med(x[1] for x in r),
                                            peak_gb=torch.cuda.max_memory_allocated() / 1e9)
                            else:
                                cache = kvb_real.make_code_cache(model, ctx, B)
                                rows = []
                                for rep in range(a.repeats + 1):                  # rep 0 is the warm-up
                                    kvb_real.crop(cache, 0)
                                    sync()
                                    t0 = time.perf_counter()
                                    tok = step(model, prompt, cache).argmax(-1, keepdim=True)
                                    sync()
                                    t1 = time.perf_counter()
                                    parked = torch.cuda.memory_allocated() / 1e9
                                    torch.cuda.reset_peak_memory_stats()
                                    kvb_real.resume(cache)
                                    sync()
                                    t2 = time.perf_counter()
                                    tok = step(model, tok, cache).argmax(-1, keepdim=True)
                                    sync()
                                    t3 = time.perf_counter()
                                    for _ in range(a.steps - 1):
                                        tok = step(model, tok, cache).argmax(-1, keepdim=True)
                                    sync()
                                    t4 = time.perf_counter()
                                    active = torch.cuda.memory_allocated() / 1e9
                                    peak = torch.cuda.max_memory_allocated() / 1e9
                                    kvb_real.park(cache)
                                    rows.append((1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2),
                                                 1e3 * (t4 - t3) / (a.steps - 1), parked, active, peak))
                                rows = rows[1:]
                                col = lambda i: med(x[i] for x in rows)  # noqa: E731
                                cell.update(ttft_cold_ms=col(0), resume_ms=col(1), first_step_ms=col(2),
                                            resume_to_first_ms=col(1) + col(2), tpot_active_ms=col(3),
                                            mem_parked_gb=col(4), mem_active_gb=col(5), peak_gb=col(6))
                                del cache
                    except torch.OutOfMemoryError as e:
                        cell.update(error="out of memory", oom_detail=str(e)[:300])
                    del prompt
                    gc.collect()
                    torch.cuda.empty_cache()
                out["cells"].append(cell)
                if "error" in cell:
                    msg = cell["error"]
                elif real:
                    msg = (f"recompute {cell['ttft_cold_ms']:8.1f} ms | resume {cell['resume_ms']:7.1f} + first step "
                           f"{cell['first_step_ms']:6.1f} ms | TPOT {cell['tpot_active_ms']:6.2f} ms | parked "
                           f"{cell['mem_parked_gb']:.1f} GB, active {cell['mem_active_gb']:.1f} GB")
                else:
                    msg = f"TTFT {cell['ttft_ms']:8.1f} ms  TPOT {cell['tpot_ms']:6.2f} ms  peak {cell['peak_gb']:.1f} GB"
                print(f"{method:9s} ctx {ctx:6d} B {B:3d}  {msg}", flush=True)
                save()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    out["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
