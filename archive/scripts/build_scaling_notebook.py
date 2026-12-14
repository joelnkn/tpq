"""Build kv_vq_scaling.ipynb: do clustered values keep winning at longer context / bigger models?

usage: python archive/scripts/build_scaling_notebook.py [out.ipynb]
"""
import sys

from nbutil import ROOT, Notebook

OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "archive" / "notebooks" / "kv_vq_scaling.ipynb")
nb = Notebook()
md, code = nb.md, nb.code

md(r"""
# Scaling test: clustered values vs KIVI at longer contexts and bigger models

**What we found at 1k context on Qwen2.5-0.5B (`kv_vq_vs_quant.ipynb`):** with the same keys (KIVI-style, 2-bit per-channel), storing values as **clusters** instead of **rounded numbers** matched KIVI-2's quality at about 17% less memory. It also reached lower memory than KIVI can.

**What this notebook checks:** does that hold, or grow, as
- **context gets longer** (1k → 4k → 8k tokens): the per-sequence codebook is a fixed cost, so it gets cheaper per token. We expect clustering to look *better*.
- **the model gets bigger** (1.5B → 3B).

All runs use PG-19 books (long, continuous text), 16 windows for perplexity, and 25 passkey prompts per config. The configs are identical to the local runs (`kvcluster.presets.scaling_configs`). Every config uses the same keys; only the value storage changes:

| Config | Values |
|---|---|
| `KIVI-2 (K2 + V2)` | 2-bit rounding: the reference |
| `K2 + V4`, `K4 + V2` | scalar variants with more memory |
| `K2 + V VQ` | **clustered** (product VQ, m ∈ {4, 8} chunks × C ∈ {64, 256} codes, 4-bit codebook) |
| `K2 + V VQ cb16` | clustered with a full-precision codebook (as in the 1k notebook) |
| `K4 + V VQ` | 4-bit keys + clustered values |

**Runtime:** about 9 h on a T4 for everything (see the Runs cell for a two-session split). Every run resumes after a disconnect.
""")
md("## Setup")
PKG_HASH = nb.setup_cells()
code(r"""
import glob, json, torch, pandas as pd
import matplotlib.pyplot as plt
import kvcluster as kc
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device, torch.cuda.get_device_name(0) if device == "cuda" else "")
if device != "cuda":
    print("WARNING: no GPU. Pick a GPU runtime (T4 or better).")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
""")
md(r"""
## Runs
Ordered cheapest first, so partial results are useful. Each run resumes after a disconnect, so just re-run the cell. Rough T4 times are in the comments. **All of it is about 9 h**, more than one Colab session usually lasts. A good split is `RUNS = PART_1` in one session and `RUNS = PART_2` in another, so a disconnect costs at most one run.

Qwen2.5-0.5B at 1k is already done (it ran locally), so it's not repeated here.
""")
code(r"""
PART_1 = [
    ("Qwen/Qwen2.5-1.5B", 1024),   # ~0.3 h
    ("Qwen/Qwen2.5-0.5B", 4096),   # ~0.5 h
    ("Qwen/Qwen2.5-3B",   1024),   # ~0.5 h
    ("Qwen/Qwen2.5-0.5B", 8192),   # ~1 h
    ("Qwen/Qwen2.5-1.5B", 4096),   # ~1 h
]
PART_2 = [
    ("Qwen/Qwen2.5-3B",   4096),   # ~1 h
    ("Qwen/Qwen2.5-1.5B", 8192),   # ~1.5 h
    ("Qwen/Qwen2.5-3B",   8192),   # ~2+ h
]
RUNS = PART_1 + PART_2
COMMON = {"dtype": "float16", "dataset": "pg19", "eval_len": 256, "n_samples": 16, "n_books": 8,
          "record_error": True, "passkey": {"n_per_depth": 5, "depths": [0.1, 0.3, 0.5, 0.7, 0.9]},
          "configs": kc.presets.scaling_configs()}
def out_path(model, ctx): return f"{RESULTS_DIR}/scaling_{model.split('/')[-1]}_pg19_{ctx // 1024}k.jsonl"
""")
md("## Run everything\nEach run prints a compact table when it finishes. Re-run this cell after a disconnect and it picks up where it stopped.")
code(r"""
results = {}
model = tok = None
loaded = None
for name, ctx in RUNS:
    if loaded != name:
        model = tok = None; kc.free_memory()
        model, tok = kc.load_model(name, dtype=torch.float16)
        loaded = name
    cfg = {**COMMON, "model": name, "ctx_len": ctx}
    df = kc.runner.run(cfg, out_path(name, ctx), model=model, tok=tok)
    results[(name, ctx)] = df
    print(f"\n##### {name} @ {ctx} tokens")
    print(kc.report.table(df).to_string(index=False))
""")
md(r"""
## Headline: clustered values vs KIVI-2, per run
- **same memory:** the best clustered config using no more memory than KIVI-2. Is its perplexity lower?
- **same quality:** the smallest clustered config with perplexity no worse than KIVI-2. `mem_saving_vs_kivi` is how much less memory it uses (0.17 = 17% less).
""")
code(r"""
all_df = pd.concat([kc.runner.load_results(f) for f in sorted(glob.glob(f"{RESULTS_DIR}/scaling_*.jsonl"))], ignore_index=True)
h2h = kc.report.head_to_head(all_df)
h2h
""")
code(r"""
groups = list(all_df.groupby(["model", "ctx_len"]))
fig, axes = plt.subplots(len(groups), 2, figsize=(12, 3.8 * len(groups)), squeeze=False)
for (key, g), row in zip(groups, axes):
    kc.report.plot_pareto(g, row[0], row[1], title=f"{key[0].split('/')[-1]} @ {key[1]}")
plt.tight_layout(); plt.show()
""")
md("# Save results\nPrints everything as CSV text so it lands in the saved notebook. Save the `.ipynb` after running.")
code(r"""
print("META", json.dumps({"kvcluster": PKG_HASH, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}))
print("\n===== head_to_head =====")
print(h2h.to_csv(index=False))
print("\n===== all_configs =====")
print(kc.report.table(all_df).to_csv(index=False))
""")

nb.write(OUT)
print("wrote", OUT, len(nb.cells), "cells, kvcluster", PKG_HASH)
