"""TTFT / TPOT benchmark: fp16 vs FSQ vs TPQ vs TaSQ across context lengths and batch sizes.

    python scripts/kvb_ttft_tpot.py                          # full grid -> results/kvb/speed/ttft_tpot.json
    python scripts/kvb_ttft_tpot.py --selftest               # CPU check of the preallocated cache (seconds)

What is timed (greedy generation, GPU-synchronized wall clock, bf16):
  TTFT  prompt in -> first output token: one forward over the whole context plus argmax.
  TPOT  mean time per further output token over --steps cached decode steps (forward + argmax).
        Decode throughput is batch / TPOT.

Methods: fp16, fsq, tpq, tasq are the repo's reference code. <method>-fast runs the same weights through
kvcluster/kvb_fast.py (fused search kernel, bf16 matmuls). Both of those simulate compression (README
"Caveats"): the cache holds the decoded bf16 K/V, so memory is the same as fp16 and the numbers show the
cost of encode -> quantize -> decode for each new token on top of the unmodified model.
<method>-real is the fast path with a cache that holds only the packed codes (kvcluster/kvb_real.py):
keys and values are rebuilt from the codes at every decode step.

Caches:
  prealloc  DynamicCache semantics with a buffer preallocated for context + steps, so appending a
            token writes in place. This is the primary setting.
  dynamic   HF's default DynamicCache, which re-concatenates (copies) the whole cache on every step.

Weights: trained checkpoints are loaded from --ckpt-dir when readable. Otherwise each method gets
modules of the same shapes with random weights; timings do not depend on the weight values, and
the "weights" field of every result records which was used.
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb, tasq  # noqa: E402
from transformers import AutoModelForCausalLM, DynamicCache  # noqa: E402
from transformers.cache_utils import DynamicLayer  # noqa: E402


class PreallocLayer(DynamicLayer):
    """DynamicLayer with a fixed-capacity buffer: updates write in place and return views."""

    def __init__(self, capacity: int, **kwargs):
        super().__init__(**kwargs)
        self.capacity = capacity
        self._n = 0

    def alloc(self, b, h, d_k, d_v, dtype, device):
        self.device = device
        self._k = torch.empty(b, h, self.capacity, d_k, dtype=dtype, device=device)
        self._v = torch.empty(b, h, self.capacity, d_v, dtype=dtype, device=device)
        self._n = 0
        self.keys, self.values = self._k[:, :, :0], self._v[:, :, :0]
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            b, h, _, d = key_states.shape
            self.alloc(b, h, d, value_states.shape[-1], key_states.dtype, key_states.device)
        t = key_states.shape[-2]
        assert key_states.shape[:2] == self._k.shape[:2] and key_states.dtype == self._k.dtype, "buffer mismatch"
        assert self._n + t <= self.capacity, "preallocated cache is full"
        self._k[:, :, self._n:self._n + t] = key_states
        self._v[:, :, self._n:self._n + t] = value_states
        self._n += t
        self.keys, self.values = self._k[:, :, :self._n], self._v[:, :, :self._n]
        return self.keys, self.values

    def reset(self):
        self._k = self._v = None
        self._n = 0
        super().reset()


def make_cache(model, kind: str, capacity: int, batch: int | None = None):
    """With `batch`, every layer's buffer is allocated here, before the forward pass. Allocating lazily inside
    the prompt forward interleaves the buffers with freed activation blocks, and at 32k x 32 that fragmentation
    left ~60 GiB reserved but unusable on a 178 GiB card."""
    if kind in ("codes", "codes-pool"):   # the real compressed cache: packed codes only (kvcluster/kvb_real.py)
        from kvcluster import kvb_real
        return kvb_real.make_code_cache(model, capacity, batch, pool=kind == "codes-pool")
    cache = DynamicCache(config=model.config)
    if kind == "prealloc":
        cache.layers = [PreallocLayer(capacity) for _ in cache.layers]
        if batch is not None:
            m, p = kvb.dims(model), next(model.parameters())
            for layer in cache.layers:
                layer.alloc(batch, m["n_kv"], m["d"], m["d"], p.dtype, p.device)
    return cache


def generate(model, prompt, cache, steps: int, sync):
    """Greedy generation. Returns (ttft_s, tpot_s, tokens)."""
    sync()
    t0 = time.perf_counter()
    out = model(input_ids=prompt, cache=cache, use_cache=True, logits_to_keep=1)
    tok = out.logits[:, -1].argmax(-1, keepdim=True)
    sync()
    t1 = time.perf_counter()
    toks = [tok]
    for _ in range(steps):
        out = model(input_ids=tok, cache=cache, use_cache=True, logits_to_keep=1)
        tok = out.logits[:, -1].argmax(-1, keepdim=True)
        toks.append(tok)
    sync()
    t2 = time.perf_counter()
    return t1 - t0, (t2 - t1) / max(1, steps), torch.cat(toks, 1)


# --------------------------------------------------------------------------- methods

RUNS = {"fsq": "fsq_r{r}{tag}_t1.5e+07_s0", "tpq": "vq_r{r}_ds{ds}_t1.5e+07_s0"}


def _tokens_vs_reference(model, dev, switch):
    """Greedy-generate 32 tokens before and after `switch()` installs the fast path; returns 'same/total'."""
    sync = torch.cuda.synchronize
    ids = torch.randint(0, model.config.vocab_size, (2, 512), generator=torch.Generator().manual_seed(1)).to(dev)
    model.config.use_cache = True
    with torch.inference_mode():
        ref = generate(model, ids, make_cache(model, "prealloc", 512 + 32, batch=2), 31, sync)[2]
        switch()
        new = generate(model, ids, make_cache(model, "prealloc", 512 + 32, batch=2), 31, sync)[2]
    return f"{int((ref == new).sum())}/{ref.numel()}"


@torch.inference_mode()
def _real_vs_simulated(model, dev, steps: int = 16, codes: str = "codes"):
    """Same model, same prompt: logits with the code cache vs with decoded keys/values kept in the cache."""
    ids = torch.randint(0, model.config.vocab_size, (2, 512), generator=torch.Generator().manual_seed(2)).to(dev)
    logits = {}
    for kind in ("prealloc", codes):
        cache = make_cache(model, kind, 512 + steps + 1, batch=2)
        lg = [model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()]
        for i in range(steps):           # both runs are fed the simulated run's greedy tokens
            nxt = (lg[-1] if kind == "prealloc" else logits["prealloc"][i]).argmax(-1, keepdim=True)
            lg.append(model(input_ids=nxt, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float())
        logits[kind] = lg
    a_, b_ = torch.stack(logits["prealloc"]), torch.stack(logits[codes])        # same inputs at every step
    return {"real_vs_simulated_max_logit_diff": (a_ - b_).abs().max().item(),
            "real_vs_simulated_logit_scale": a_.abs().max().item(),
            "real_vs_simulated_top1_same": f"{int((a_.argmax(-1) == b_.argmax(-1)).sum())}/{a_.shape[0] * a_.shape[1]}"}


def build(method: str, a, dev):
    """Fresh model with one method installed. Returns (model, info)."""
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="sdpa").to(dev).eval()
    info = {"method": method, "weights": "pretrained (unmodified)"}
    base = method.split("-")[0]              # <method>-fast: the same weights through kvcluster/kvb_fast.py
    if base in RUNS:
        ck = os.path.join(a.ckpt_dir, a.run_prefix + RUNS[base].format(r=a.ratio, ds=a.ds, tag=getattr(a, "fsq_tag", ""))
                          + a.run_suffix, "bottleneck.pt")
        if a.require_trained and not os.access(ck, os.R_OK):
            raise FileNotFoundError(ck)
        if os.access(ck, os.R_OK):
            st = torch.load(ck, map_location="cpu", weights_only=True)
            spec = st["spec"]
            bns, _ = kvb.install(model, spec, beta=st.get("beta", 0.25), verbose=False)
            kvb.load_state(bns, st["state"])
            info["weights"] = f"trained ({ck})"
        else:
            spec = kvb.make_spec(model, "fsq" if base == "fsq" else "vq", a.ratio, ds=a.ds)
            bns, _ = kvb.install(model, spec, verbose=False)
            for bn in bns:
                if isinstance(bn.quant, kvb.ProductVQ):
                    bn.quant.codebook.normal_()
            info["weights"] = "random, same shapes as the trained run"
        for bn in bns:
            bn.quant.track_usage = False        # code-usage telemetry forces a GPU sync per layer; not part of the method
        info["spec"] = spec
        info["bottleneck_params"] = sum(p.numel() for bn in bns for p in bn.parameters())
        if method != base:
            assert method in ("tpq-fast", "tpq-fast32", "fsq-fast", "tpq-real", "fsq-real", "tpq-pool", "fsq-pool",
                              "tpq-plain-real"), method
            from kvcluster import kvb_fast
            md = torch.float32 if method.endswith("32") else torch.bfloat16
            plain = method == "tpq-plain-real"   # reference coding step (fp32 multiplies, reference search), code cache
            info["fast_path"] = ("reference search, fp32 matmuls (coding step only)" if plain else
                                 ("fused search, " if base == "tpq" else "") + f"{'fp32' if md == torch.float32 else 'bf16'} matmuls")
            info["tokens_same_as_reference"] = _tokens_vs_reference(
                model, dev, lambda: kvb_fast.accelerate(model, mat_dtype=md, plain=plain))
            if method.endswith("-real"):
                info["cache"] = "packed codes only; keys and values rebuilt from codes at every decode step"
                info.update(_real_vs_simulated(model, dev))
            if method.endswith("-pool"):
                info["cache"] = "packed codes only; scores streamed from rebuilt key chunks, values pooled then decoded"
                info.update(_real_vs_simulated(model, dev, codes="codes-pool"))
    elif base == "tasq":
        ck = os.path.join(a.ckpt_dir, f"tasq_g{a.tasq_g}b{a.tasq_bits}_s0" + a.run_suffix, "tasq.pt")
        if a.require_trained and not os.access(ck, os.R_OK):
            raise FileNotFoundError(ck)
        if os.access(ck, os.R_OK):
            st = torch.load(ck, map_location="cpu")
            info["weights"] = f"calibrated ({ck})"
        else:
            d = kvb.dims(model)
            L, H, D, g, C = d["n_layers"], d["n_kv"], d["d"], a.tasq_g, 1 << a.tasq_bits
            gen = torch.Generator().manual_seed(0)
            st = {"g": g, "bits": a.tasq_bits, "w": torch.ones(L, H, D),
                  "perm": torch.arange(D).expand(L, H, D).clone(),
                  "k_cb": torch.randn(L, H * D // g, C, g, generator=gen).half(),
                  "v_cb": torch.randn(L, H * D // g, C, g, generator=gen).half()}
            st.update(tasq.bits_per_element(g, a.tasq_bits, H, D))
            info["weights"] = "random codebooks, same shapes as the calibrated run"
        tasq.install(model, st)
        info["spec"] = {"quant": "tasq", "g": st["g"], "bits": st["bits"], "ratio": st.get("ratio")}
        if method != base:
            assert method in ("tasq-fast", "tasq-real", "tasq-pool"), method
            from kvcluster import kvb_fast
            info["fast_path"] = "fused search for keys and values"
            info["tokens_same_as_reference"] = _tokens_vs_reference(model, dev, lambda: kvb_fast.accelerate_tasq(model))
            if method.endswith("-real"):
                info["cache"] = "packed codes only; keys and values rebuilt from codes at every decode step"
                info.update(_real_vs_simulated(model, dev))
            if method.endswith("-pool"):
                info["cache"] = "packed codes only; scores streamed from rebuilt key chunks, values summed a chunk at a time"
                info.update(_real_vs_simulated(model, dev, codes="codes-pool"))
    elif method != "fp16":
        raise ValueError(method)
    model.config.use_cache = True
    return model, info


# --------------------------------------------------------------------------- checks

def selftest():
    """Preallocated cache == DynamicCache on a tiny random Qwen3, for every method (CPU, seconds)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    ids = torch.randint(0, 512, (3, 40), generator=torch.Generator().manual_seed(0))
    for method in ("fp16", "fsq", "tpq"):
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(cfg).float().eval()
        if method != "fp16":
            spec = kvb.make_spec(model, "fsq" if method == "fsq" else "vq", 8, ds=2)
            bns, _ = kvb.install(model, spec, verbose=False)
            for bn in bns:
                if isinstance(bn.quant, kvb.ProductVQ):
                    bn.quant.codebook.normal_()
        with torch.inference_mode():
            full = model(ids).logits[:, 31:].argmax(-1)                      # teacher-forced reference
            outs = {}
            for kind in ("dynamic", "prealloc"):
                cache = make_cache(model, kind, 40, batch=3)
                lg = [model(input_ids=ids[:, :32], cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]]
                for t in range(32, 40):
                    lg.append(model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True,
                                    logits_to_keep=1).logits[:, -1])
                outs[kind] = torch.stack(lg, 1)
        assert torch.allclose(outs["dynamic"], outs["prealloc"], atol=1e-5), method
        assert (outs["prealloc"].argmax(-1) == full).all(), f"{method}: cached decode != full forward"
        print(f"ok  {method}: prealloc == dynamic == full forward")
    print("selftest passed")


@torch.inference_mode()
def gpu_check(model, dev, sync):
    """On the real model: both caches must generate the same tokens."""
    ids = torch.randint(0, model.config.vocab_size, (2, 512), generator=torch.Generator().manual_seed(1)).to(dev)
    toks = {k: generate(model, ids, make_cache(model, k, 512 + 8, batch=2), 8, sync)[2] for k in ("dynamic", "prealloc")}
    return bool((toks["dynamic"] == toks["prealloc"]).all())


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--methods", default="fp16,fsq,tpq,tasq")
    p.add_argument("--contexts", default="2048,8192,32768", help="prompt + generated tokens; the prompt is context - steps - 1")
    p.add_argument("--batches", default="1,8,32")
    p.add_argument("--caches", default="prealloc,dynamic")
    p.add_argument("--steps", type=int, default=32, help="decode steps timed for TPOT")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ratio", type=float, default=16)
    p.add_argument("--ds", type=int, default=4, help="TPQ sub-vector size")
    p.add_argument("--tasq-g", type=int, default=8)
    p.add_argument("--tasq-bits", type=int, default=8)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb"))
    p.add_argument("--run-prefix", default="", help="prepended to the run directory names, e.g. q3-1.7b_ (other base models)")
    p.add_argument("--run-suffix", default="", help="appended to the run directory names under --ckpt-dir, e.g. _repro")
    p.add_argument("--fsq-tag", default="", help="FSQ run-name tag after the ratio, e.g. _L4 for the 4-level (1,024-latent) runs")
    p.add_argument("--require-trained", action="store_true",
                   help="fail if a trained checkpoint / calibration is missing instead of using random weights")
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "speed",
                                                 "ttft_tpot.json"))
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--real-chunk", type=int, help="*-real: cached tokens rebuilt per pass (default kvb_real.CHUNK)")
    p.add_argument("--tune-file", help="kvb_real tuning file (scripts/kvb_real_tune.py) to load over the defaults")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    if a.tune_file:
        from kvcluster import kvb_real as _kr
        _kr.apply_tune(a.tune_file)
        print("tuning:", _kr.CHUNK, _kr.CHUNK_STREAM, _kr.TUNE, flush=True)

    dev = torch.device("cuda")
    sync = torch.cuda.synchronize
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    contexts = [int(x) for x in a.contexts.split(",")]
    batches = [int(x) for x in a.batches.split(",")]
    caches = a.caches.split(",")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = {"meta": {"args": vars(a), "device": torch.cuda.get_device_name(), "gpu_mem_gb": total_gb,
                    "torch": torch.__version__,
                    "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                          text=True).stdout.strip(),
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")},
           "methods": {}, "cells": []}

    def save():
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    gen = torch.Generator().manual_seed(0)
    for method in a.methods.split(","):
        model, info = build(method, a, dev)
        max_pos = model.config.max_position_embeddings
        info["caches_agree"] = gpu_check(model, dev, sync)
        out["methods"][method] = info
        print(f"== {method}: {info}", flush=True)
        kv_bytes = kvb.fp16_bytes(model) * kvb.dims(model)["n_layers"]          # per token, all layers
        kinds = caches
        if method.endswith(("-real", "-pool")):
            from kvcluster import kvb_real
            kinds, kv_bytes = ["codes-pool" if method.endswith("-pool") else "codes"], kvb_real.code_bytes_per_token(model)
            info["code_bytes_per_token_per_layer"] = kv_bytes / kvb.dims(model)["n_layers"]
            if a.real_chunk:
                kvb_real.CHUNK.update({k: a.real_chunk for k in kvb_real.CHUNK})
            info["rebuild_chunk"], info["kernel_launch"] = dict(kvb_real.CHUNK), dict(kvb_real.TUNE)
        for kind in kinds:
            for ctx in contexts:
                assert ctx <= max_pos, f"context {ctx} > model limit {max_pos}"
                prompt_len = ctx - a.steps - 1
                for B in batches:
                    cell = {"method": method, "cache": kind, "context": ctx, "prompt_len": prompt_len, "batch": B}
                    cache_gb = kv_bytes * B * ctx / 1e9
                    cell["cache_gb"] = cache_gb
                    if cache_gb > 0.95 * total_gb:
                        cell["error"] = f"skipped: the K/V cache alone is {cache_gb:.0f} GB (GPU has {total_gb:.0f} GB)"
                    else:
                        prompt = torch.randint(0, model.config.vocab_size, (B, prompt_len), generator=gen).to(dev)
                        # Near the memory limit an OOM can come from allocator fragmentation left by earlier
                        # cells, so a failed cell is retried once from a clean allocator before it is recorded.
                        for attempt in (1, 2):
                            ttft, tpot, stage = [], [], "warm-up"
                            try:
                                with torch.inference_mode():
                                    generate(model, prompt, make_cache(model, kind, ctx, batch=B), 2, sync)        # warm-up
                                    torch.cuda.reset_peak_memory_stats()
                                    stage = "timed"
                                    for _ in range(a.repeats):
                                        t1, t2, _ = generate(model, prompt, make_cache(model, kind, ctx, batch=B), a.steps, sync)
                                        ttft.append(1e3 * t1)
                                        tpot.append(1e3 * t2)
                                cell.update(ttft_ms=statistics.median(ttft), tpot_ms=statistics.median(tpot),
                                            ttft_ms_samples=ttft, tpot_ms_samples=tpot,
                                            decode_tok_per_s=B / (statistics.median(tpot) / 1e3),
                                            prefill_tok_per_s=B * prompt_len / (statistics.median(ttft) / 1e3),
                                            peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                                            peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9, attempts=attempt)
                                cell.pop("error", None)
                            except torch.OutOfMemoryError as e:
                                cell.update(error="out of memory", oom_detail=str(e)[:400], oom_stage=stage,
                                            oom_after_repeats=len(ttft), attempts=attempt)
                            gc.collect()
                            torch.cuda.empty_cache()
                            if "error" not in cell:
                                break
                        del prompt
                        gc.collect()
                        torch.cuda.empty_cache()
                    out["cells"].append(cell)
                    msg = (cell.get("error") or f"TTFT {cell['ttft_ms']:9.1f} ms  TPOT {cell['tpot_ms']:8.2f} ms  "
                           f"{cell['decode_tok_per_s']:8.1f} tok/s  peak {cell['peak_mem_gb']:.1f} GB")
                    print(f"{method:9s} {kind:8s} ctx {ctx:6d} B {B:3d}  {msg}", flush=True)
                    save()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    out["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
