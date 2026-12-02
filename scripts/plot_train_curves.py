"""Training-loss curves of the KV-bottleneck runs, from train_log in results/kvb/*.json.

  .venv/bin/python scripts/plot_train_curves.py      # -> results/kvb/figures/train_*.png

What exists: the LM loss on each training batch (C4 train, 16 x 1024 tokens per optimizer step),
every step. NOT held-out loss: held-out C4 BPB was only measured at init and at the end.
Per-step loss is dominated by batch difficulty, which every seed-0 run shares (same shard, same
order), so the FSQ − VQ gap at a given step is a paired comparison; the absolute curves are
smoothed with a 50-step trailing mean.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results", "kvb")
OUT = os.path.join(RES, "figures")
TOK_PER_STEP = 4 * 4 * 1024           # micro_bs x accum x seq_len
SMOOTH = 50
# reference categorical palette (dataviz skill, light mode), fixed order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def curve(name):
    d = json.load(open(os.path.join(RES, f"{name}.json")))
    lm = [e["lm"] for e in d["train_log"]]
    sm = [sum(lm[max(0, i - SMOOTH + 1):i + 1]) / len(lm[max(0, i - SMOOTH + 1):i + 1]) for i in range(len(lm))]
    x = [(e["step"]) * TOK_PER_STEP / 1e6 for e in d["train_log"]]
    return x, sm, d["eval_init"]["c4"]["bpb"], d["eval"]["c4"]["bpb"]


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def label_end(ax, x, y, text, color_txt=INK):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=color_txt)


os.makedirs(OUT, exist_ok=True)
T = "t1.5e+07_s0"

# ---- figure 1: smoothed training loss, FSQ vs VQ, one panel per ratio (own y scale each)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
for ax, r in zip(axes, (8, 16, 32)):
    runs = [(f"fsq_r{r}_{T}", "FSQ L=16", BLUE, "-"), (f"vq_r{r}_ds4_{T}", "VQ ds=4", ORANGE, "--")]
    if r == 8:
        runs.append((f"vq_r8_ds2_{T}", "VQ ds=2", AQUA, ":"))
    for name, lab, col, ls in runs:
        x, y, b0, b1 = curve(name)
        ax.plot(x, y, color=col, linestyle=ls, linewidth=2, label=f"{lab}  (held-out BPB {b0:.2f} → {b1:.2f})")
    ax.set_title(f"{r}× compression", fontsize=11, color=INK, loc="left")
    ax.set_xlabel("training tokens (M)", fontsize=9, color=INK2)
    style(ax)
    ax.set_xlim(0, 15.5)
    lo = min(min(curve(n)[1][SMOOTH:]) for n, *_ in runs)
    hi = max(max(curve(n)[1][SMOOTH:]) for n, *_ in runs)
    ax.set_ylim(lo - 0.05, hi + 0.05)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
axes[0].set_ylabel("training LM loss (nats/token, 50-step mean)", fontsize=9, color=INK2)
fig.suptitle("Training loss on C4 train batches (not held out); y-axes clipped so early steps may run off the top",
             fontsize=10, color=INK2, x=0.01, ha="left")
fig.savefig(os.path.join(OUT, "train_loss.png"), dpi=160)

# ---- figure 2: paired gap FSQ − VQ (ds=4) at the same step
fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
for r, col, ls in ((8, BLUE, "-"), (16, ORANGE, "--"), (32, AQUA, ":")):
    xf, yf, *_ = curve(f"fsq_r{r}_{T}")
    _, yv, *_ = curve(f"vq_r{r}_ds4_{T}")
    gap = [a - b for a, b in zip(yf, yv)]
    ax.plot(xf, gap, color=col, linestyle=ls, linewidth=2, label=f"{r}×")
    label_end(ax, xf, gap, f"{r}×  {gap[-1]:+.3f}")
ax.axhline(0, color=INK2, linewidth=1)
ax.set_ylim(-0.15, 1.3)
ax.set_xlim(0, 17.5)
ax.set_xlabel("training tokens (M)", fontsize=9, color=INK2)
ax.set_ylabel("FSQ − VQ training loss (nats/token)", fontsize=9, color=INK2)
ax.set_title("VQ's lead over FSQ during training (same batches; > 0 means VQ is ahead)",
             fontsize=10, color=INK, loc="left")
style(ax)
ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
fig.savefig(os.path.join(OUT, "train_gap.png"), dpi=160)
print(f"wrote {OUT}/train_loss.png, train_gap.png")
