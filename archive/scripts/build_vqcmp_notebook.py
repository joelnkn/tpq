"""Build kv_codebook_test.ipynb: per-sequence vs shared value codebooks (product VQ), no training.

usage: python archive/scripts/build_vqcmp_notebook.py [out.ipynb]
"""
import sys

from nbutil import ROOT, Notebook

OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "archive" / "notebooks" / "kv_codebook_test.ipynb")
nb = Notebook()
md, code = nb.md, nb.code

md(r"""
# Per-sequence vs shared value codebooks, at equal bits

**Question:** for a product-VQ value cache, does fitting the codebook to each sequence at prefill beat one codebook per layer and KV head learned offline, once the per-sequence codebook's memory is counted? The shared codebook is the CQ / VecInfer setup. If it ties or wins, per-sequence clustering is redundant and we drop it.

**Setup** (no training):
- Qwen2.5-0.5B (head dim 64). Keys stay fp16, so only the values differ. The first 4 tokens stay fp16 in both arms.
- Each value is split into `sub` chunks, and each chunk picks one of 256 entries.
- **Per-sequence:** k-means (10 iterations) on this sequence's context values.
- **Shared:** k-means (20 iterations) on 32k tokens of calibration values. The main arm uses C4 text. A second, in-domain arm uses wikitext-2 *train*, to see whether any per-sequence advantage is just domain adaptation.
- **Generated tokens are also quantized:** each continuation token is assigned to the nearest entry of the same codebook, which for the per-sequence arm is frozen after prefill.
- **Eval:** continuation NLL (256 tokens) after P = 2,048 or 8,192 context tokens, on 8 wikitext-2 test windows and 8 PG-19 windows (one per book).

**Bits per value element** (fp16 = 16):
- index: `sub × 8 / 64`
- per-sequence table: `16 × 256 / P`, i.e. 2.0 at 2k and 0.5 at 8k
- shared table: 0 per sequence
""")
md("## Setup")
PKG_HASH = nb.setup_cells()
code(r"""
import json, math, os, time, torch, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import kvcluster as kc
from kvcluster import vqcmp as vc, vtrain as vt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

MODEL = "Qwen/Qwen2.5-0.5B"
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
CTXS = [2048, 8192]
N_WIN, EVAL_LEN, C, CALIB_TOKENS = 8, 256, 256, 32768
SUB_SEQ = [4, 8, 16]
SUB_GLOBAL = [4, 8, 16, 32]
SUB_WIKI = [8, 16]          # in-domain shared codebook, wikitext only

model, tok = kc.load_model(MODEL, dtype=torch.float16, device_map=DEV)
kc.install(model)
_, N_KV, D = vt.dims(model)
print(DEV, "n_kv", N_KV, "head_dim", D)
""")
md("## Data and shared codebooks")
code(r"""
t0 = time.time()
WIN = {}
for P in CTXS:
    WIN[("wikitext", P)] = kc.wikitext_windows(tok, ctx_len=P, eval_len=EVAL_LEN, n_samples=N_WIN)
    WIN[("pg19", P)] = kc.pg19_windows(tok, ctx_len=P, eval_len=EVAL_LEN, n_samples=N_WIN, n_books=N_WIN)
print({k: len(v) for k, v in WIN.items()}, f"{time.time()-t0:.0f}s")

def calib_values(source):
    chunks = vt.token_chunks(tok, CALIB_TOKENS, 1024, source=source)
    return vt.collect_values(model, chunks, batch=2, max_tokens=CALIB_TOKENS)

t0 = time.time()
CAL = {"c4": calib_values("c4"), "wiki": calib_values("wikitext2")}
CB = {("c4", s): vc.global_codebooks(CAL["c4"], N_KV, D, C, s) for s in SUB_GLOBAL}
CB.update({("wiki", s): vc.global_codebooks(CAL["wiki"], N_KV, D, C, s) for s in SUB_WIKI})
print(f"shared codebooks built in {time.time()-t0:.0f}s")
""")
md("## Run the grid")
code(r"""
rows = []
def run(name, ds, P, **kw):
    vc.TIMING["kmeans_s"] = 0.0
    t0 = time.time()
    nll = vc.window_nll(model, WIN[(ds, P)], P, **kw)
    kind = name.split()[0]
    sub = kw.get("vq_sub")
    idx, table = (0.0, 0.0) if sub is None else vc.bits_per_elem("per-seq" if kind == "per-seq" else "shared", P, D, C, sub)
    rows.append(dict(arm=name, kind=kind, sub=sub, data=ds, ctx=P, idx_bits=idx, table_bits=table,
                     total_bits=(16.0 if sub is None else idx + table), nll=float(np.mean(nll)), win_nll=nll,
                     sec_per_win=(time.time() - t0) / len(nll), kmeans_sec_per_win=vc.TIMING["kmeans_s"] / len(nll)))
    r = rows[-1]
    print(f"{ds:8s} P={P:5d} {name:16s} bits={r['total_bits']:.2f} ppl={math.exp(r['nll']):.3f} {r['sec_per_win']:.1f}s/win")

T0 = time.time()
for P in CTXS:
    for ds in ["wikitext", "pg19"]:
        run("fp16", ds, P, method="full")
        for s in SUB_SEQ:
            run(f"per-seq sub{s}", ds, P, method="vq_cb", vq_sub=s, vq_codes=C)
        for s in SUB_GLOBAL:
            run(f"shared-c4 sub{s}", ds, P, method="vq_cb", vq_sub=s, vq_codes=C, codebooks=CB[("c4", s)])
        if ds == "wikitext":
            for s in SUB_WIKI:
                run(f"shared-wiki sub{s}", ds, P, method="vq_cb", vq_sub=s, vq_codes=C, codebooks=CB[("wiki", s)])
print(f"grid done in {(time.time()-T0)/60:.1f} min")
""")
md("## Results")
code(r"""
df = pd.DataFrame(rows)
df["ppl"] = np.exp(df["nll"])
show = df[["data", "ctx", "arm", "idx_bits", "table_bits", "total_bits", "ppl", "sec_per_win", "kmeans_sec_per_win"]]
for (ds, P), g in show.groupby(["data", "ctx"]):
    print(f"\n== {ds}, context {P} ==")
    display(g.sort_values("total_bits").round(3))

fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for ax, ((ds, P), g) in zip(axes, df.groupby(["data", "ctx"])):
    full = g[g.kind == "fp16"].ppl.iloc[0]
    for kind, mk in [("per-seq", "o-"), ("shared-c4", "s-"), ("shared-wiki", "^--")]:
        h = g[g.arm.str.startswith(kind)].sort_values("total_bits")
        if len(h):
            ax.plot(h.total_bits, h.ppl, mk, label=kind)
    ax.axhline(full, color="gray", ls=":", label="fp16")
    ax.set_title(f"{ds}, P={P}"); ax.set_xlabel("value bits / element (incl. per-seq table)"); ax.set_ylabel("ppl")
    ax.set_yscale("log")
axes[0].legend(); plt.tight_layout(); plt.show()
""")
md(r"""
### Head-to-head at matched bits

For each per-sequence config, find the shared-C4 config with the nearest **total** bits that is not cheaper, i.e. the shared arm gets at least as many bits. Report the paired per-window NLL difference (per-seq − shared). Negative means per-sequence is better. The 95% interval is a bootstrap over windows.
""")
code(r"""
h2h = []
for (ds, P), g in df.groupby(["data", "ctx"]):
    sh = g[g.kind == "shared-c4"]
    for _, r in g[g.kind == "per-seq"].iterrows():
        for label, cand in [("equal index bits", sh[sh["sub"] == r["sub"]]),
                            ("equal total bits", sh[sh.total_bits >= r.total_bits - 1e-9].sort_values("total_bits").head(1))]:
            if not len(cand):
                continue
            s = cand.iloc[0]
            d, lo, hi = vt.paired_ci(r.win_nll, s.win_nll)
            h2h.append(dict(data=ds, ctx=P, match=label, per_seq=r.arm, per_seq_bits=round(r.total_bits, 2),
                            shared=s.arm, shared_bits=round(s.total_bits, 2),
                            per_seq_ppl=round(math.exp(r.nll), 3), shared_ppl=round(math.exp(s.nll), 3),
                            nll_diff=round(d, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
H2H = pd.DataFrame(h2h)
display(H2H)
""")
md("# Save results\nPrints everything as JSON so it lands in the saved notebook.")
code(r"""
dump = {"meta": {"kvcluster": PKG_HASH, "model": MODEL, "device": DEV, "C": C, "eval_len": EVAL_LEN,
                 "n_windows": {f"{k[0]}@{k[1]}": len(v) for k, v in WIN.items()}},
        "rows": rows, "h2h": h2h}
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(f"{RESULTS_DIR}/codebook_test.json", "w") as f:
    json.dump(dump, f)
print("CODEBOOK_RESULTS_JSON")
print(json.dumps(dump))
""")

nb.write(OUT)
print("wrote", OUT, "| kvcluster", PKG_HASH)
