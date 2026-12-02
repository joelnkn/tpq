"""F8 figures and summary from scripts/kv_error_dump.py's output (CPU, seconds).

    .venv/bin/python scripts/kv_error_figures.py [path/to/kv_error.pt]

Writes results/kvb/kv_error_summary.json and results/kvb/figures/kverr_{layers,alignment,tokens}.png.

Alignment numbers (below 1 = the method's error sits where it matters less):
  K channels  sum_c M_c dk_c^2 / sum_c dk_c^2, with M = TaSQ's query importance diag(M) normalized
              to mean 1 per (layer, head)
  K logits    attention-weighted logit MSE / plain logit MSE (is the error on keys that get attended?)
  V tokens    attention-mass-weighted dv^2/v^2 / mean dv^2/v^2 (is the error on tokens that get attended?)
  sink        position 0 of each window, which receives about half of all attention
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kverr", "kv_error.pt")
RES = os.path.join(os.path.dirname(__file__), "..", "results", "kvb")
OUT = os.path.join(RES, "figures")
# reference categorical palette (dataviz skill, light mode), one hue per arm; init = dashed
STYLE = {"fsq_r16_init": ("#257de0", "--", "FSQ, init"), "fsq_r16": ("#257de0", "-", "FSQ, trained"),
         "vq_r16_init": ("#f47230", "--", "VQ, init"), "vq_r16": ("#f47230", "-", "VQ, trained"),
         "vq_r16_frozen": ("#00b894", "-", "VQ, frozen codebook"), "pq_r16": ("#ee7fac", "-", "post-hoc PQ"),
         "tasq_g8b8": ("#6a4ce2", "-", "TaSQ g8b8")}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

d = torch.load(PATH, map_location="cpu", weights_only=False)
L, NW, T = d["layers"], d["n_windows"], d["T"]
NQ = d.get("q_heads", 16)
M = (d["M_num"] / d["M_den"]).float()
Mn = M / M.mean(-1, keepdim=True)                                  # mean 1 per (layer, head)
mass = d["mass"]                                                   # (L, N)
n_queries = NW * T


first = d["position"] == 0


def summarize(r):
    s = {}
    s["rel_k"] = (r["ch_dk2"].sum() / d["ch_k2"].sum()).item()
    s["rel_v"] = (r["ch_dv2"].sum() / d["ch_v2"].sum()).item()
    s["rel_attn_out"] = (r["o_err"].sum() / d["o2"].sum()).item()
    n_pairs = NW * NQ * T * (T + 1) / 2
    s["logit_mse"] = (r["logit_sse"].sum() / n_pairs).item()
    s["logit_mse_attn_weighted"] = (r["logit_att_sse"].sum() / (NQ * n_queries)).item()
    s["align_k_channels"] = ((Mn * r["ch_dk2"]).sum() / r["ch_dk2"].sum()).item()
    s["align_k_logits"] = s["logit_mse_attn_weighted"] / s["logit_mse"]
    dv = r["tok_dv2"].float()
    rv = dv / d["tok_v2"].clamp_min(1e-6)                          # relative V error per token
    s["align_v_tokens"] = ((mass * rv).sum(1) / (mass.sum(1) * rv.mean(1))).mean().item()
    # attention sink: position 0 of each window receives about half of all attention
    e = r["tok_logit"]
    s["sink_logit_err_vs_mean"] = (e[:, first].mean() / e.mean()).item()
    s["sink_share_attn_weighted_logit_err"] = ((mass * e)[:, first].sum() / (mass * e).sum()).item()
    s["sink_rel_v_err_vs_mean"] = (rv[:, first].mean() / rv.mean()).item()
    ch = r["ch_dk2"].reshape(L, -1)
    s["top10pct_channel_share_k"] = (ch.sort(-1, descending=True)[0][:, : ch.shape[1] // 10].sum(-1) / ch.sum(-1)).mean().item()
    tk = r["tok_dk2"].float().sum(0)
    s["top1pct_token_share_k"] = (tk.sort(descending=True)[0][: tk.numel() // 100].sum() / tk.sum()).item()
    tv = dv.sum(0)
    s["top1pct_token_share_v"] = (tv.sort(descending=True)[0][: tv.numel() // 100].sum() / tv.sum()).item()
    per_layer = r["ch_dk2"].sum((1, 2)) / d["ch_k2"].sum((1, 2))
    s["layer_cv_rel_k"] = (per_layer.std() / per_layer.mean()).item()
    if "kl" in r:
        s["mean_kl"] = r["kl"].mean().item()
        s["mean_dnll"] = r["dnll"].mean().item()
    return s


summary = {name: {mode: summarize(res[mode]) for mode in ("local", "e2e")} for name, res in d["methods"].items()}
with open(os.path.join(RES, "kv_error_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)

cols = ["rel_k", "rel_v", "rel_attn_out", "align_k_channels", "align_k_logits", "align_v_tokens",
        "sink_logit_err_vs_mean", "sink_share_attn_weighted_logit_err", "sink_rel_v_err_vs_mean"]
print("| method (local) | " + " | ".join(cols) + " | e2e KL |")
print("|---" * (len(cols) + 2) + "|")
for name, s in summary.items():
    print(f"| {name} | " + " | ".join(f"{s['local'][c]:.3f}" for c in cols) + f" | {s['e2e']['mean_kl']:.4f} |")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


os.makedirs(OUT, exist_ok=True)
names = [n for n in STYLE if n in d["methods"]]

# ---- per-layer relative error (local mode)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
panels = [("K: ||Δk||² / ||k||²", lambda r: r["ch_dk2"].sum((1, 2)) / d["ch_k2"].sum((1, 2))),
          ("V: ||Δv||² / ||v||²", lambda r: r["ch_dv2"].sum((1, 2)) / d["ch_v2"].sum((1, 2))),
          ("attention output: ||Δo||² / ||o||²", lambda r: r["o_err"] / d["o2"])]
for ax, (title, fn) in zip(axes, panels):
    for n in names:
        c, ls, lab = STYLE[n]
        ax.plot(range(L), fn(d["methods"][n]["local"]).numpy(), color=c, linestyle=ls, linewidth=2, label=lab)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("layer", fontsize=9, color=INK2)
    ax.set_yscale("log")
    style(ax)
axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle("F8: each layer's own error at 16× (original input to every layer; held-out C4)",
             fontsize=10, color=INK2, x=0.01, ha="left")
fig.savefig(os.path.join(OUT, "kverr_layers.png"), dpi=160)

# ---- alignment bars
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), constrained_layout=True, sharey=True)
for ax, (key, title) in zip(axes, [("align_k_channels", "K: error on channels queries use"),
                                   ("align_k_logits", "K: logit error on attended keys"),
                                   ("align_v_tokens", "V: error on tokens that get attended")]):
    vals = [summary[n]["local"][key] for n in names]
    ax.barh(range(len(names)), vals, color=[STYLE[n][0] for n in names], height=0.6,
            hatch=None, edgecolor="white", linewidth=2)
    for i, n in enumerate(names):
        if STYLE[n][1] == "--":
            ax.barh(i, vals[i], color="none", edgecolor="white", hatch="//", height=0.6, linewidth=0)
        ax.annotate(f"{vals[i]:.2f}", (vals[i], i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    ax.axvline(1, color=INK2, linewidth=1)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(names)), [STYLE[n][2] for n in names], fontsize=9, color=INK)
axes[0].invert_yaxis()
fig.suptitle("Importance-weighted ÷ raw error (below 1 = error sits where it matters less; hatched = init)",
             fontsize=10, color=INK2, x=0.01, ha="left")
fig.savefig(os.path.join(OUT, "kverr_alignment.png"), dpi=160)

# ---- V error vs attention received (deciles of mass, pooled over layers)
fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
keep = (~first).expand(L, -1).reshape(-1)                         # position 0 (the sink) excluded
m_all = mass.reshape(-1)[keep]
edges = torch.quantile(m_all, torch.linspace(0, 1, 11))
bins = torch.bucketize(m_all, edges[1:-1])
for n in names:
    c, ls, lab = STYLE[n]
    dv = (d["methods"][n]["local"]["tok_dv2"] / d["tok_v2"].clamp_min(1e-6)).reshape(-1)[keep]
    ys = torch.stack([dv[bins == b].mean() for b in range(10)]) / dv.mean()
    ax.plot(range(1, 11), ys.numpy(), color=c, linestyle=ls, linewidth=2, marker="o", markersize=4, label=lab)
ax.axhline(1, color=INK2, linewidth=1)
ax.set_xlabel("decile of attention received (1 = least)", fontsize=9, color=INK2)
ax.set_ylabel("||Δv||²/||v||², relative to the method's mean", fontsize=9, color=INK2)
ax.set_title("F8: relative value error vs attention received (local mode; sink token excluded)", fontsize=10, color=INK, loc="left")
style(ax)
ax.legend(frameon=False, fontsize=8, labelcolor=INK)
fig.savefig(os.path.join(OUT, "kverr_tokens.png"), dpi=160)
print(f"wrote {OUT}/kverr_*.png and {RES}/kv_error_summary.json")
