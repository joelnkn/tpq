"""Build kv_vq_vs_quant.ipynb: value VQ (our value clustering) vs. scalar KV quantization.

usage: python archive/scripts/build_vq_notebook.py [out.ipynb]
"""
import sys

from nbutil import ROOT, Notebook

OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "archive" / "notebooks" / "kv_vq_vs_quant.ipynb")
nb = Notebook()
md, code = nb.md, nb.code

md(r"""
# Value clustering as vector quantization: a comparison with scalar KV quantization

**Question.** Value clustering replaces every context value with one of C per-sequence, per-head centroids. That is **vector quantization (VQ)**: a codebook plus a log₂C-bit index per token. So its fair comparison is other ways of *approximating* the cache at matched bits, mainly scalar quantization (KIVI-style). Token-eviction methods (snapkv, streaming) answer a different question, which tokens to keep. They compose with either approach, so they are held off here except for one optional section at the end.

**Every config keeps one key per context token**, so the experiments isolate how values and keys are approximated:

| Exp | Keys | Values | What it answers |
|---|---|---|---|
| 1 | exact fp16 | scalar quant (1–4 bits) **vs** VQ / product-VQ (PQ) | Is VQ a better *value* quantizer than rounding, per bit? |
| 2 | per-token vs per-channel scalar quant | exact | How cheap can keys get (KIVI's per-channel finding)? |
| 3 | per-channel 2/4-bit (+ fp16 recent window) | scalar vs VQ/PQ | Full-cache Pareto: does VQ'd values + quantized keys beat KIVI? |
| 4 *(optional)* | + snapkv token selection | | Composition with eviction |

**Terms**
- **Product VQ (PQ):** split each 64-dim value into m sub-vectors and run k-means with C codes in each subspace. Index cost is m·log₂C bits per token; m=1 is plain value clustering.
- **cb_bits:** store the codebook itself in 4 bits instead of 16.
- **Bits/element:** all storage (data, indices, codebooks, scales and zero points) divided by the number of context K (or V) elements. fp16 = 16.
- **mem_ratio:** total cache bits vs. the full fp16 cache (keys and values together).

**What to look at:** perplexity *and* passkey retrieval against bits per element. Per-sequence codebooks cost C·16/P bits per element (1.0 at C=64, P=1024), so VQ is handicapped at short contexts. Watch how the `cb_bits=4` variants close that gap.
""")

md("## Setup")
PKG_HASH = nb.setup_cells()
code(r"""
import json, math, torch, pandas as pd
import matplotlib.pyplot as plt
import kvcluster as kc
from kvcluster.costs import cost_ratios, model_dims

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device, torch.cuda.get_device_name(0) if device == "cuda" else "")
if device != "cuda":
    print("WARNING: no GPU. In Colab: Runtime > Change runtime type > T4 GPU (or pick a GPU runtime in the VS Code kernel picker).")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
""")

md(r"""
## Config
`Qwen/Qwen2.5-0.5B` takes roughly 15–25 min for all three experiments on a T4. For a second data point, set `MODEL = "Qwen/Qwen2.5-1.5B"` (no token needed). `meta-llama/Llama-3.2-1B` needs an HF token on the runtime. Results go to `RESULTS_DIR/<model>_<exp>.jsonl` and **resume** if the runtime disconnects: just re-run the cell.
""")
code(r"""
MODEL     = "Qwen/Qwen2.5-0.5B"
DTYPE     = "float16"           # "bfloat16" on A100/L4
CTX_LEN   = 1024
EVAL_LEN  = 128
N_SAMPLES = 32                  # wikitext windows for perplexity
PASSKEY   = {"n_per_depth": 5, "depths": [0.1, 0.3, 0.5, 0.7, 0.9]}   # 25 prompts / config
N_SINK    = 4                   # attention-sink tokens kept fp16 in every config

TAG = MODEL.split("/")[-1]
BASE = {"model": MODEL, "dtype": DTYPE, "dataset": "wikitext", "ctx_len": CTX_LEN,
        "eval_len": EVAL_LEN, "n_samples": N_SAMPLES, "passkey": PASSKEY, "record_error": True}
def out(name): return f"{RESULTS_DIR}/{TAG}_{name}.jsonl"
""")
code(r"""
model, tok = kc.load_model(MODEL, dtype=getattr(torch, DTYPE))
dims = model_dims(model)
print(dims)
# sanity: the compose method with nothing enabled must reproduce the uncompressed model
w0 = kc.wikitext_windows(tok, CTX_LEN, EVAL_LEN, 1)[0].to(model.device)
with torch.no_grad():
    ref = model(w0).logits.float()
    with kc.compression("compose", prefix_len=CTX_LEN, n_sink=N_SINK):
        same = model(w0).logits.float()
print("compose(no-op) vs plain, max |logit diff| (fp16 noise ~1e-2 is fine):", (same - ref).abs().max().item())
""")

md(r"""
## Experiment configs
Each config is a `compose` pipeline. `grid` sweeps parameters (cartesian product). The table below is **analytic**: cost model only, nothing run yet. It shows where every point lands in bits per element.
""")
code(r"""
S = {"method": "compose", "n_sink": N_SINK}

EXP1 = {  # values only, keys exact
    "V scalar g32":     {**S, "v_mode": "quant", "v_group": 32, "grid": {"v_bits": [1, 2, 3, 4]}},
    "V scalar g64":     {**S, "v_mode": "quant", "v_group": 64, "grid": {"v_bits": [1, 2]}},
    "V VQ":             {**S, "v_mode": "vq", "grid": {"vq_sub": [1, 2, 4, 8], "vq_codes": [16, 64]}},
    "V VQ cb4":         {**S, "v_mode": "vq", "cb_bits": 4, "grid": {"vq_sub": [1, 4], "vq_codes": [16, 64]}},
    "V VQ attn-weighted": {**S, "v_mode": "vq", "vq_weighted": True, "grid": {"vq_sub": [1, 4], "vq_codes": [64]}},
}
EXP2 = {  # keys only, values exact
    "K per-token":      {**S, "k_mode": "token", "grid": {"k_bits": [2, 3, 4]}},
    "K per-channel":    {**S, "k_mode": "channel", "grid": {"k_bits": [2, 3, 4]}},
    "K per-channel +res32": {**S, "k_mode": "channel", "n_recent_fp": 32, "grid": {"k_bits": [2, 4]}},
}
K2 = {**S, "k_bits": 2, "k_mode": "channel", "n_recent_fp": 32}   # KIVI-style keys
K4 = {**S, "k_bits": 4, "k_mode": "channel", "n_recent_fp": 32}
EXP3 = {  # full cache
    "KIVI (K2 + V scalar)":   {**K2, "v_mode": "quant", "grid": {"v_bits": [2, 4]}},
    "K2 + V VQ":              {**K2, "v_mode": "vq", "grid": {"vq_sub": [1, 4, 8], "vq_codes": [16, 64]}},
    "K2 + V VQ cb4":          {**K2, "v_mode": "vq", "cb_bits": 4, "grid": {"vq_sub": [4], "vq_codes": [16, 64]}},
    "K4 + V scalar":          {**K4, "v_mode": "quant", "grid": {"v_bits": [2, 4]}},
    "K4 + V VQ":              {**K4, "v_mode": "vq", "grid": {"vq_sub": [1, 4], "vq_codes": [64]}},
}

def analytic(configs):
    import itertools
    rows = []
    for label, mc in configs.items():
        mc = dict(mc); grid = mc.pop("grid", {}); mc.pop("method")
        names = sorted(grid)
        for vals in itertools.product(*(grid[n] for n in names)):
            pt = dict(zip(names, vals))
            r = cost_ratios("compose", CTX_LEN, dims["d_head"], dims["g"], dims["d_model"], **mc, **pt)
            rows.append({"label": label, "point": ",".join(f"{k}={v}" for k, v in pt.items()), **r})
    return pd.DataFrame(rows).round(3)

for name, ex in [("EXP1", EXP1), ("EXP2", EXP2), ("EXP3", EXP3)]:
    print(f"\n{name}: {sum(1 for _ in analytic(ex).itertuples())} points")
    print(analytic(ex)[["label", "point", "k_bits_per_elem", "v_bits_per_elem", "mem_ratio", "macs_ratio"]].to_string(index=False))
""")

md(r"""
## Plot helpers
`series` sets which grid parameter is drawn as separate lines within a config. For the VQ configs, there's one line per codebook size C, with points along the line for more subspaces m.
""")
code(r"""
SERIES = {"V VQ": "g_vq_codes", "K2 + V VQ": "g_vq_codes", "V VQ cb4": "g_vq_codes"}

def lines(df, x, y, ax, title=None, logx=True, full=None):
    d = df[df.label != "full"]
    for label, g in d.groupby("label", sort=False):
        s = SERIES.get(label)
        groups = g.groupby(s) if (s and s in g) else [(None, g)]
        for key, gg in groups:
            gg = gg.sort_values(x)
            name = label if key is None else f"{label} (C={int(key)})"
            ax.plot(gg[x], gg[y], marker="o", label=name)
    if full is not None:
        ax.axhline(full, color="k", ls="--", lw=1, label="full fp16")
    if logx: ax.set_xscale("log")
    ax.set_xlabel(x); ax.set_ylabel(y); ax.grid(alpha=.3); ax.legend(fontsize=7)
    if title: ax.set_title(title)

def show(df, x, title):
    ppl, pk = df[df.task == "ppl"], df[df.task == "passkey"]
    full_ppl = ppl[ppl.label == "full"].ppl.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    lines(ppl, x, "ppl", axes[0], f"{title}: perplexity", full=full_ppl)
    lines(ppl, x, "attn_err", axes[1], f"{title}: attention-output error")
    lines(pk, x, "passkey_acc", axes[2], f"{title}: passkey accuracy", full=1.0)
    plt.tight_layout(); plt.show()
    cols = list(dict.fromkeys(["label", "point", x, "mem_ratio", "ppl", "attn_err"]))
    t = ppl[cols].merge(pk[["label", "point", "passkey_acc"]], on=["label", "point"], how="left")  # cols has no passkey_acc
    return t.sort_values(x).round(3)
""")

md(r"""
# Experiment 1: Values only (keys exact)
This is the direct test of the value-clustering idea. Is clustering whole value vectors (VQ/PQ) a better use of bits than rounding each number (scalar quantization)? Compare curves at the same `v_bits_per_elem`.
""")
code(r"""
cfg1 = {**BASE, "configs": EXP1}
df1 = kc.runner.run(cfg1, out("exp1_values"), model=model, tok=tok)
show(df1, "v_bits_per_elem", "Exp 1 (values only)")
""")

md(r"""
# Experiment 2: Keys only (values exact)
KIVI's observation is that keys have outlier **channels**, so quantize keys per channel (groups of tokens) rather than per token. `+res32` keeps the most recent 32 tokens in fp16. Note: layer 0 is unusual on Qwen2.5 (per-channel 2-bit key error ≈ 0.94 there vs ≈ 0.3 elsewhere in the dev probes).
""")
code(r"""
cfg2 = {**BASE, "configs": EXP2}
df2 = kc.runner.run(cfg2, out("exp2_keys"), model=model, tok=tok)
show(df2, "k_bits_per_elem", "Exp 2 (keys only)")
""")

md(r"""
# Experiment 3: Full cache (quantized keys + scalar vs VQ values)
KIVI-2 (2-bit per-channel keys, 2-bit per-token values, fp16 recent window) is the strong reference. Does putting VQ/PQ values next to the same keys move the Pareto front?
""")
code(r"""
cfg3 = {**BASE, "configs": EXP3}
df3 = kc.runner.run(cfg3, out("exp3_full"), model=model, tok=tok)
show(df3, "mem_ratio", "Exp 3 (full cache)")
""")

md("### Pareto summary\nBest perplexity achievable by each family under a memory budget (all three experiments pooled; Exp 1 and 2 points use fp16 for the other half of the cache).")
code(r"""
allr = pd.concat([df1.assign(exp=1), df2.assign(exp=2), df3.assign(exp=3)], ignore_index=True)
ppl_all = allr[(allr.task == "ppl") & (allr.label != "full")].drop(columns=["passkey_acc"], errors="ignore")
pk_all = allr[allr.task == "passkey"][["exp", "label", "point", "passkey_acc"]]
ppl_all = ppl_all.merge(pk_all, on=["exp", "label", "point"], how="left")
def family(l):
    if "VQ" in l: return "values VQ"
    if l.startswith("K") and "V" not in l: return "keys only"
    return "scalar"
ppl_all["family"] = ppl_all.label.map(family)
rows = []
for budget in [0.2, 0.3, 0.4, 0.55, 0.7]:
    for fam, g in ppl_all[ppl_all.mem_ratio <= budget].groupby("family"):
        b = g.sort_values("ppl").iloc[0]
        rows.append({"mem_budget": budget, "family": fam, "best_ppl": round(b.ppl, 3),
                     "passkey": b.passkey_acc, "config": f"{b.label} [{b.point}]", "mem": round(b.mem_ratio, 3)})
pd.DataFrame(rows)
""")

md(r"""
# Experiment 4 (optional): composing with token selection
Off by default. It answers whether snapkv selection and VQ values stack, i.e. whether the savings multiply. Set `RUN_EXP4 = True` to run.
""")
code(r"""
RUN_EXP4 = False
EXP4 = {
    "snapkv sel only":        {**S, "select": "snapkv", "select_kwargs": {"n_recent": 16}, "grid": {"keep_ratio": [0.25, 0.5]}},
    "snapkv + KIVI-2":        {**K2, "v_mode": "quant", "v_bits": 2, "select": "snapkv", "select_kwargs": {"n_recent": 16}, "grid": {"keep_ratio": [0.25, 0.5]}},
    "snapkv + K2 + V PQ":     {**K2, "v_mode": "vq", "vq_sub": 4, "vq_codes": 64, "select": "snapkv", "select_kwargs": {"n_recent": 16}, "grid": {"keep_ratio": [0.25, 0.5]}},
}
df4 = None
if RUN_EXP4:
    df4 = kc.runner.run({**BASE, "configs": EXP4}, out("exp4_compose"), model=model, tok=tok)
    show(df4, "mem_ratio", "Exp 4 (with snapkv selection)")
""")

md("# Save results\nPrints every result table as CSV text, so the results live in the notebook's saved outputs. Save the `.ipynb` after running.")
code(r"""
meta = {"model": MODEL, "ctx_len": CTX_LEN, "eval_len": EVAL_LEN, "n_samples": N_SAMPLES,
        "kvcluster": PKG_HASH, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
print("META", json.dumps(meta))
drop = ["attn_err_by_layer", "passkey_acc_by_depth", "kwargs"]
for name, df in [("exp1_values", df1), ("exp2_keys", df2), ("exp3_full", df3), ("exp4_compose", df4)]:
    if df is None: continue
    keep = [c for c in ["task", "label", "point", "ppl", "attn_err", "passkey_acc", "mem_ratio", "read_ratio",
                        "macs_ratio", "k_bits_per_elem", "v_bits_per_elem", "wall_s"] if c in df.columns]
    print(f"\n===== {name} ({out(name)}) =====")
    print(df[keep].to_csv(index=False, float_format="%.5g"))
""")

nb.write(OUT)
print("wrote", OUT, len(nb.cells), "cells, kvcluster", PKG_HASH)
