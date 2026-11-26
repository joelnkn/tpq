"""Config-driven, resumable sweeps.

A config is a dict (or JSON file):

{
  "model": "Qwen/Qwen2.5-0.5B", "dtype": "float16", "device_map": "auto",
  "dataset": "wikitext",            # or "pg19"
  "ctx_len": 1024, "eval_len": 128, "n_samples": 32,
  "ratios": [0.03, 0.0625, 0.125, 0.25, 0.5],
  "record_error": true,
  "passkey": {"n_per_depth": 5, "depths": [0.1, 0.5, 0.9]},     # optional
  "configs": {"kmeans k": {"method": "kmeans", "n_sink": 4}, ...}
}

Slot methods (kmeans, snapkv, value_cluster, ...) are run at every entry of "ratios"
(override per config with "ratios": [...]). Methods without a budget (full, quant,
compose) run once, unless the config has a "grid": {"param": [values], ...}, which
runs the cartesian product of those parameter values, e.g.
  "V scalar": {"method": "compose", "v_mode": "quant", "grid": {"v_bits": [1, 2, 3, 4]}}

Every finished evaluation is appended as one JSON line to the output file, so a
crashed / disconnected run resumes where it stopped (rerun the same command).
`load_results(path)` returns a DataFrame.
"""
from __future__ import annotations

import json
import os
import time

import torch

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def load_results(path: str):
    import pandas as pd
    rows = [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []
    return pd.DataFrame(rows)


NO_RATIO_METHODS = {"full", "quant", "compose"}


def _point_str(point: dict) -> str:
    return ",".join(f"{k}={point[k]}" for k in sorted(point)) if point else ""


def _key(task, label, ratio, point=""):
    return f"{task}|{label}|{ratio}|{point}"


def plan(cfg: dict) -> list[tuple]:
    """(task, label, ratio, method kwargs incl. grid point, point) for every evaluation."""
    import itertools
    tasks = ["ppl"] + (["passkey"] if cfg.get("passkey") else [])
    jobs = []
    if cfg.get("include_full", True):
        jobs += [(t, "full", None, {"method": "full"}, {}) for t in tasks]
    for label, mc in cfg["configs"].items():
        mc = dict(mc)
        grid = mc.pop("grid", {})
        ratios = mc.pop("ratios", None)
        if ratios is None:
            ratios = [None] if mc["method"] in NO_RATIO_METHODS else cfg.get("ratios", [None])
        names = sorted(grid)
        points = [dict(zip(names, vals)) for vals in itertools.product(*(grid[n] for n in names))] or [{}]
        for point in points:
            for r in ratios:
                for t in tasks:
                    jobs.append((t, label, r, {**mc, **point}, point))
    return jobs


def run(cfg: dict | str, out_path: str, model=None, tok=None, verbose: bool = True):
    """Run (or resume) every job in the config, appending results to out_path (JSONL)."""
    from .eval import (evaluate, evaluate_passkey, free_memory, load_model, passkey_samples,
                       pg19_windows, wikitext_windows)
    if isinstance(cfg, str):
        cfg = json.load(open(cfg))
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done.add(_key(r["task"], r["label"], r["ratio"], r.get("point", "")))
    jobs = [j for j in plan(cfg) if _key(j[0], j[1], j[2], _point_str(j[4])) not in done]
    if verbose:
        print(f"[runner] {len(done)} done, {len(jobs)} to go -> {out_path}")
    if not jobs:
        return load_results(out_path)

    if model is None:
        model, tok = load_model(cfg["model"], dtype=DTYPES[cfg.get("dtype", "float16")],
                                device_map=cfg.get("device_map", "auto"))
    ctx, ev, n = cfg["ctx_len"], cfg.get("eval_len", 128), cfg.get("n_samples", 16)
    windows = (pg19_windows(tok, ctx, ev, n, n_books=cfg.get("n_books", 4)) if cfg.get("dataset") == "pg19"
               else wikitext_windows(tok, ctx, ev, n))
    pk = passkey_samples(tok, ctx, **cfg["passkey"]) if cfg.get("passkey") else None
    meta = {"model": cfg["model"], "dataset": cfg.get("dataset", "wikitext"), "ctx_len": ctx,
            "eval_len": ev, "n_samples": len(windows),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(model.device)}

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    for i, (task, label, ratio, mc, point) in enumerate(jobs):
        kw = {k: v for k, v in mc.items() if k != "method"}
        t0 = time.time()
        if task == "ppl":
            r = evaluate(model, windows, ctx, mc["method"], ratio=ratio,
                         record_error=cfg.get("record_error", True) and mc["method"] != "full",
                         progress=False, **kw)
        else:
            r = evaluate_passkey(model, pk, ctx, mc["method"], ratio=ratio, **kw)
        if task == "passkey":  # attach the analytic costs to passkey rows too
            from .eval import _costs
            r.update(_costs(model, mc["method"], ctx, ratio, None, 1.0 if ratio is None else ratio, kw))
        r.update(meta, task=task, label=label, ratio=ratio, kwargs=kw, point=_point_str(point),
                 **{f"g_{k}": v for k, v in point.items()},
                 wall_s=time.time() - t0, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(out_path, "a") as f:
            f.write(json.dumps(r, default=str) + "\n")
        if verbose:
            m = f"ppl={r['ppl']:.3f} mem={r.get('mem_ratio', float('nan')):.3f}" if task == "ppl" \
                else f"passkey_acc={r['passkey_acc']:.2f}"
            where = f"ratio={ratio}" if ratio is not None else (_point_str(point) or "-")
            print(f"[{i + 1}/{len(jobs)}] {task:7s} {label:>24s} {where}: {m}  ({r['wall_s']:.1f}s)", flush=True)
        free_memory()
    return load_results(out_path)
