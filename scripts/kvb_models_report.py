"""TPQ vs FSQ at 16x across base models: prints one table per model plus paired TPQ - FSQ differences.

  python scripts/kvb_models_report.py

Reads results/kvb (Qwen3-0.6B) and results/kvb_models/<tag>/ (slurm/kvb_models_submit.sh). RULER is the mean
over items at 8192 tokens and the intervals are paired 95% bootstraps, both as in scripts/kvb_report.py.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = [("Qwen3-0.6B-Base", "kvb", ""), ("Qwen3-1.7B-Base", "kvb_models/q3-1.7b", "q3-1.7b_"),
          ("SmolLM3-3B-Base", "kvb_models/smol3-3b", "smol3-3b_")]


def load(d, name):
    p = os.path.join(ROOT, d, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ruler(d, name):
    r = load(d, f"ruler_{name}")
    return None if r is None else {(t, it["doc_id"]): it["8192"] for t, items in r["per_item"].items() for it in items}


for label, d, pre in MODELS:
    names = {"fp16": "fp16", "fsq": f"{pre}fsq_r16_t1.5e+07_s0", "tpq": f"{pre}vq_r16_ds4_t1.5e+07_s0"}
    runs = {k: load(d, n) for k, n in names.items()}
    rul = {k: ruler(d, n) for k, n in names.items()}
    print(f"== {label}  (fp16 K+V: {runs['fp16']['meta']['fp16_bytes_per_token_layer']} bytes per token per layer)")
    for k, j in runs.items():
        if j is None:
            print(f"  {k}: missing")
            continue
        e, ini, sp = j["eval"], j.get("eval_init"), j["meta"].get("spec", {})
        rs = f"{sum(rul[k].values()) / len(rul[k]):.3f}" if rul[k] else "  -- "
        print(f"  {k:5s} C4 {e['c4']['bpb']:.3f}  WT2 {e['wikitext']['ppl']:6.2f}  PG19 {e['pg19']['ppl']:6.2f}  RULER {rs}"
              + (f"   init C4 {ini['c4']['bpb']:.3f}" if ini else "")
              + (f"   latent {sp['G']}, {sp['bits']} bits, {j['meta']['n_params'] / 1e6:.0f}M params, "
                 f"train {j['meta']['train_sec'] / 60:.0f} min" if sp else ""))
    if runs["fsq"] and runs["tpq"]:
        m, lo, hi = kvb.paired_ci(runs["tpq"]["eval"]["c4"]["win_bpb"], runs["fsq"]["eval"]["c4"]["win_bpb"])
        line = f"  TPQ - FSQ: C4 BPB {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        a, b = rul["tpq"], rul["fsq"]
        if a and b and set(a) == set(b):
            keys = sorted(a)
            m, lo, hi = kvb.paired_ci([a[k] for k in keys], [b[k] for k in keys])
            line += f"   RULER {m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(keys)} items)"
        print(line)
        if rul["fp16"]:
            f = sum(rul["fp16"].values()) / len(rul["fp16"])
            print("  RULER kept vs fp16: " + ", ".join(
                f"{k} {sum(rul[k].values()) / len(rul[k]) / f:.0%}" for k in ("fsq", "tpq") if rul[k]))
