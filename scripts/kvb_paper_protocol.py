"""Speed measurements laid out as the papers lay theirs out, on this repo's implementations (FAST_TPQ.md sec. 13).

decode   Transformer-FSQ (arXiv 2611.09598, sec. 5.1 and App. D.5): throughput of a full-model decode step (every
         layer, MLP and the output head; greedy, no sampling) relative to native SDPA on the uncompressed model,
         "timed in the same process with the same batch and context". A cell is (batch, context); it discards 2
         warm-up repetitions and times 5 repetitions of 32 decode steps, each bounded by device synchronisation,
         and reports their median. Paper grid: batches 1, 4, 16, 64 and 8 log-spaced contexts from 2,048 to
         150,000 tokens. A method's figure is the median over cells of its ratio, with a 95% bootstrap over cells.
         The same mode with --contexts / --batches set to a generation's context range gives the TaSQ paper's
         throughput-against-batch-size curve (2,048 in, 32,768 out).
prefill  TaSQ (arXiv 2610.03027, Fig. 4b): batch-1 prefill latency at 8k / 16k / 32k prompt tokens.

Several uncompressed baselines are timed, because the ratio depends on which "native SDPA" is meant:
  sdpa-prealloc        keys and values in a preallocated buffer, attention as the installed libraries run it
                       (this repo's FP16 baseline everywhere else)
  sdpa-dynamic         transformers' own DynamicCache, which re-concatenates every layer's keys and values each step
  sdpa-legacy          preallocated buffer, but grouped-query attention done as PyTorch 2.9.1's math path does it
                       (the paper's version; aten/src/ATen/native/transformers/attention.cpp): the keys and values
                       are repeated to the number of query heads with repeat_interleave and the repeated keys are
                       rescaled, at every step, before matmul - softmax - matmul. An emulation in Python of that
                       source, not that build.
  sdpa-legacy-dynamic  both: the stock decode path of transformers 4.57 on PyTorch 2.9

How a cache gets long: the first min(context, --real-prefix) tokens are a real prompt pass through the model;
the rest of the cache repeats that block. A decode step does the same arithmetic whatever the cached values
are, so this changes no timing, and it is the only way to reach cells such as 150,000 tokens x 16 sequences,
whose prompt pass does not fit on the card. --check-tile times one cell both ways.

Methods are written name[:key=value,...], e.g. fsq-pool:ratio=32 tpq-pool:run_suffix=_kcommute tasq-pool:tasq_bits=10
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kvcluster import kvb_real  # noqa: E402
import kvb_ttft_tpot as tt  # noqa: E402

CODE_BUFS = ("codes", "kcodes", "vcodes", "scale")
BASELINES = {"sdpa-prealloc": ("prealloc", False), "sdpa-dynamic": ("dynamic", False),
             "sdpa-legacy": ("prealloc", True), "sdpa-legacy-dynamic": ("dynamic", True)}
_SDPA = torch.nn.functional.scaled_dot_product_attention


def _legacy_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """scaled_dot_product_attention as PyTorch 2.9.1's math path computes it when enable_gqa is set."""
    if not enable_gqa or attn_mask is not None or is_causal or query.shape[-3] == key.shape[-3]:
        return _SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                     enable_gqa=enable_gqa)
    rep = query.shape[-3] // key.shape[-3]
    k, v = key.repeat_interleave(rep, -3), value.repeat_interleave(rep, -3)
    sf = math.sqrt(scale if scale is not None else 1.0 / math.sqrt(query.shape[-1]))
    attn = torch.softmax(torch.matmul(query * sf, k.transpose(-2, -1) * sf), -1)
    return torch.matmul(attn, v)


class legacy_gqa:
    def __init__(self, on: bool):
        self.on = on

    def __enter__(self):
        if self.on:
            torch.nn.functional.scaled_dot_product_attention = _legacy_sdpa

    def __exit__(self, *exc):
        torch.nn.functional.scaled_dot_product_attention = _SDPA


def log_contexts(lo: int, hi: int, n: int):
    return [round(lo * (hi / lo) ** (i / (n - 1))) for i in range(n)]


def tile(cache, kind: str, p0: int, T: int):
    """Extend a cache holding p0 real tokens to T tokens by repeating them."""
    for layer in cache.layers:
        if kind.startswith("codes"):
            for name in CODE_BUFS:
                buf = getattr(layer, name, None)
                if buf is not None:
                    for s in range(p0, T, p0):
                        e = min(T, s + p0)
                        buf[s:e] = buf[:e - s]
            layer._n = T
        elif kind == "prealloc":
            for buf in (layer._k, layer._v):
                for s in range(p0, T, p0):
                    e = min(T, s + p0)
                    buf[:, :, s:e] = buf[:, :, :e - s]
            layer._n = T
            layer.keys, layer.values = layer._k[:, :, :T], layer._v[:, :, :T]
        else:                                                    # transformers' DynamicCache layer
            reps = math.ceil(T / p0)
            layer.keys = layer.keys.repeat(1, 1, reps, 1)[:, :, :T]
            layer.values = layer.values.repeat(1, 1, reps, 1)[:, :, :T]


def rewind(cache, kind: str, T: int):
    for layer in cache.layers:
        if kind.startswith("codes"):
            layer._n = T
        elif kind == "prealloc":
            layer._n = T
            layer.keys, layer.values = layer._k[:, :, :T], layer._v[:, :, :T]
        else:
            layer.keys, layer.values = layer.keys[:, :, :T], layer.values[:, :, :T]


def decode_cell(model, kind: str, B: int, T: int, a, dev, real: bool = False, legacy: bool = False):
    """Median tokens/s of `a.steps` decode steps on a cache of T tokens x B sequences. None if it does not fit."""
    with legacy_gqa(legacy):
        return _decode_cell(model, kind, B, T, a, dev, real)


def _decode_cell(model, kind: str, B: int, T: int, a, dev, real: bool):
    sync = torch.cuda.synchronize
    cache = None
    try:
        torch.cuda.reset_peak_memory_stats()
        p0 = T if real else min(T, a.real_prefix)
        g = torch.Generator().manual_seed(1234 + T)
        ids = torch.randint(0, model.config.vocab_size, (B, p0), generator=g).to(dev)
        cache = tt.make_cache(model, kind, T + a.steps + 2, B) if kind != "dynamic" else tt.make_cache(model, kind, 0)
        with torch.inference_mode():
            out = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
            first = out.logits[:, -1].argmax(-1, keepdim=True)
            del out
            if p0 < T:
                tile(cache, kind, p0, T)
            ts, warm = [], a.warmup
            for _ in range(a.warmup + a.reps):
                rewind(cache, kind, T)
                tok = first
                sync()
                t0 = time.perf_counter()
                for _ in range(a.steps):
                    out = model(input_ids=tok, cache=cache, use_cache=True, logits_to_keep=1)
                    tok = out.logits[:, -1].argmax(-1, keepdim=True)
                sync()
                ts.append(time.perf_counter() - t0)
                if sum(ts) > a.cell_budget and len(ts) >= 3:     # a very slow cell: 1 warm-up, at least 2 timed
                    warm = 1
                    break
        t = statistics.median(ts[warm:])
        return {"tok_per_s": B * a.steps / t, "ms_per_step": 1e3 * t / a.steps, "timed_reps": len(ts) - warm,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    except torch.OutOfMemoryError:
        return None
    finally:
        del cache
        torch.cuda.empty_cache()


def prefill_cell(model, kind: str, T: int, a, dev):
    sync = torch.cuda.synchronize
    cache = None
    try:
        g = torch.Generator().manual_seed(99 + T)
        ids = torch.randint(0, model.config.vocab_size, (1, T), generator=g).to(dev)
        ts = []
        with torch.inference_mode():
            for _ in range(1 + a.reps):
                cache = tt.make_cache(model, kind, T + 8, 1)
                sync()
                t0 = time.perf_counter()
                out = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
                out.logits[:, -1].argmax(-1)
                sync()
                ts.append(time.perf_counter() - t0)
                del out, cache
                cache = None
        return {"ms": 1e3 * statistics.median(ts[1:])}
    except torch.OutOfMemoryError:
        return None
    finally:
        del cache
        torch.cuda.empty_cache()


def boot_median(xs, n=10000, seed=0):
    if not xs:
        return None
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(xs, dtype=torch.float64)
    idx = torch.randint(0, len(xs), (n, len(xs)), generator=g)
    med = x[idx].median(dim=1).values
    return {"median": statistics.median(xs), "lo": med.quantile(0.025).item(), "hi": med.quantile(0.975).item(),
            "cells": len(xs)}


def parse_method(s: str, a):
    name, _, rest = s.partition(":")
    ns = copy.copy(a.build_ns)
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        cur = getattr(ns, k)
        setattr(ns, k, type(cur)(v) if not isinstance(cur, str) else v)
    return name, ns


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["decode", "prefill"], default="decode")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--methods", default="fsq-pool:ratio=32", help="space- or semicolon-separated")
    p.add_argument("--baselines", default="sdpa-prealloc,sdpa-dynamic,sdpa-legacy,sdpa-legacy-dynamic")
    p.add_argument("--contexts", help="comma list; default: 8 log-spaced from 2,048 to 150,000 (decode), 8k/16k/32k (prefill)")
    p.add_argument("--batches", default="1,4,16,64")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--cell-budget", type=float, default=150.0,
                   help="seconds after which a cell stops repeating (keeps 1 warm-up and at least 2 timed repetitions)")
    p.add_argument("--real-prefix", type=int, default=2048, help="tokens of real prompt pass before the cache repeats")
    p.add_argument("--check-tile", help="batch,context of one cell to time with a real prompt pass as well")
    p.add_argument("--big", type=int, default=100000, help="cells with at least this many cached tokens form the second subset")
    p.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb"))
    p.add_argument("--run-suffix", default="_repro")
    p.add_argument("--tune-file", action="append", default=[], help="kvb_real tuning file(s), applied in order")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for tf in a.tune_file:
        kvb_real.apply_tune(tf)
    print("tuning:", kvb_real.CHUNK_STREAM, kvb_real.TUNE, flush=True)
    a.build_ns = argparse.Namespace(model=a.model, dtype="bfloat16", ckpt_dir=a.ckpt_dir, run_prefix="",
                                    run_suffix=a.run_suffix, require_trained=True, ratio=16, ds=4, tasq_g=8,
                                    tasq_bits=8)
    dev = torch.device("cuda")
    if a.contexts:
        contexts = [int(x) for x in a.contexts.split(",")]
    else:
        contexts = log_contexts(2048, 150000, 8) if a.mode == "decode" else [8192, 16384, 32768]
    batches = [int(x) for x in a.batches.split(",")]
    methods = [m for m in a.methods.replace(";", " ").split() if m]
    baselines = [b for b in a.baselines.split(",") if b]
    out = {"meta": {"args": {k: v for k, v in vars(a).items() if k != "build_ns"}, "device": torch.cuda.get_device_name(),
                    "torch": torch.__version__, "contexts": contexts, "batches": batches,
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}, "methods": {}, "cells": [], "summary": {}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def save():
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    base_model, _ = tt.build("fp16", a.build_ns, dev)
    assert all(b in BASELINES for b in baselines), baselines

    if a.mode == "prefill":
        ref = {T: prefill_cell(base_model, "prealloc", T, a, dev) for T in contexts}
        for spec in methods:
            name, ns = parse_method(spec, a)
            model, info = tt.build(name, ns, dev)
            out["methods"][spec] = {k: v for k, v in info.items() if k != "spec"}
            kind = "codes-pool" if name.endswith("-pool") else "codes" if name.endswith("-real") else "prealloc"
            for T in contexts:
                r = prefill_cell(model, kind, T, a, dev)
                again = prefill_cell(base_model, "prealloc", T, a, dev)
                b = None if ref[T] is None or again is None else 0.5 * (ref[T]["ms"] + again["ms"])
                cell = {"method": spec, "context": T, "batch": 1, "ms": r and r["ms"], "sdpa_ms": b,
                        "sdpa_before_after_ms": [ref[T] and ref[T]["ms"], again and again["ms"]],
                        "overhead": None if not (r and b) else r["ms"] / b - 1}
                out["cells"].append(cell)
                print(f"prefill {spec:28s} {T:6d} x 1: {cell['ms'] and round(cell['ms'], 1)} ms, uncompressed "
                      f"{b and round(b, 1)} ms, overhead {cell['overhead'] and round(100 * cell['overhead'], 1)}%", flush=True)
                save()
            del model
            torch.cuda.empty_cache()
        print(f"wrote {a.out}")
        return

    for spec in methods:
        name, ns = parse_method(spec, a)
        model, info = tt.build(name, ns, dev)
        out["methods"][spec] = {k: v for k, v in info.items() if k != "spec"}
        kind = "codes-pool" if name.endswith("-pool") else "codes"
        if a.check_tile:
            cb, ct = (int(x) for x in a.check_tile.split(","))
            t1, t2 = decode_cell(model, kind, cb, ct, a, dev), decode_cell(model, kind, cb, ct, a, dev, real=True)
            b1 = decode_cell(base_model, "prealloc", cb, ct, a, dev)
            b2 = decode_cell(base_model, "prealloc", cb, ct, a, dev, real=True)
            out["methods"][spec]["tile_check"] = {"cell": [cb, ct], "method_tiled": t1, "method_real_prompt": t2,
                                                 "sdpa_tiled": b1, "sdpa_real_prompt": b2}
            print(f"tile check {spec} at {ct} x {cb}: method {t1 and round(t1['ms_per_step'], 2)} ms/step tiled, "
                  f"{t2 and round(t2['ms_per_step'], 2)} with a real prompt; uncompressed "
                  f"{b1 and round(b1['ms_per_step'], 2)} tiled, {b2 and round(b2['ms_per_step'], 2)} real", flush=True)
        for B in batches:
            for T in contexts:
                cell = {"method": spec, "batch": B, "context": T, "cached_tokens": B * T}
                before = {b: decode_cell(base_model, BASELINES[b][0], B, T, a, dev, legacy=BASELINES[b][1])
                          for b in baselines}
                cell["method_res"] = decode_cell(model, kind, B, T, a, dev)
                after = decode_cell(base_model, "prealloc", B, T, a, dev) if "sdpa-prealloc" in baselines else None
                cell["baselines"] = before
                cell["sdpa_prealloc_after"] = after
                m = cell["method_res"]
                for b in baselines:
                    r = before[b]
                    if b == "sdpa-prealloc" and r and after:
                        r = {"tok_per_s": 0.5 * (r["tok_per_s"] + after["tok_per_s"])}
                    cell[f"ratio_vs_{b}"] = None if not (m and r) else m["tok_per_s"] / r["tok_per_s"]
                out["cells"].append(cell)
                fmt = lambda r: "   oom" if not r else f"{r['ms_per_step']:7.1f}"   # noqa: E731
                print(f"{spec:28s} {T:7d} x {B:<3d} method {fmt(m)} ms/step | "
                      + " | ".join(f"{b} {fmt(before[b])}" for b in baselines)
                      + " | ratio " + ", ".join("  n/a" if cell[f'ratio_vs_{b}'] is None else f"{cell[f'ratio_vs_{b}']:.2f}"
                                                for b in baselines), flush=True)
                save()
        summ = {}
        for b in baselines:
            cells = [c for c in out["cells"] if c["method"] == spec and c[f"ratio_vs_{b}"] is not None]
            summ[b] = {"all_cells": boot_median([c[f"ratio_vs_{b}"] for c in cells]),
                       f"cells_with_at_least_{a.big}_tokens": boot_median(
                           [c[f"ratio_vs_{b}"] for c in cells if c["cached_tokens"] >= a.big])}
        out["summary"][spec] = summ
        print(f"== {spec}: median throughput relative to native SDPA: {json.dumps(summ)}", flush=True)
        save()
        del model
        torch.cuda.empty_cache()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
