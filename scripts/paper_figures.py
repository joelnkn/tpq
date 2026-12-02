"""Draw the paper's figures into paper/figures/ (PDF for the paper, PNG for a quick look).

    .venv/bin/python scripts/paper_figures.py

Reads results/kvb/*.json only (safe on a login node). Rerun when results land; missing points are skipped.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from kvb_report import load  # noqa: E402
from paper_tables import RUNS, bpb, ruler  # noqa: E402
import palette as P  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")

# Method colors and markers from scripts/palette.py (= paper/palette.tex). TaSQ isn't in the palette:
# it is an outside baseline, drawn neutral (connector grey, diamonds).
C = {"tpq": P.TPQ, "fsq": P.FSQ, "posthoc": P.POSTHOC_PQ, "tasq": P.CONNECTOR}
INK, INK2, GRID = P.INK, P.MUTED, P.GRID

plt.rcParams.update({**P.RC, "font.size": 8})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    print("wrote", os.path.relpath(os.path.join(OUT, name)) + ".{pdf,png}")


# --------------------------------------------------------------------------- Fig. 2: quality vs compression

def fig_rate():
    runs, rul = load()
    fp_bpb, fp_ruler = bpb(runs, "fp16"), ruler(rul, "fp16")

    def ratio(key, r):
        if key == "tasq" and RUNS[key][r] in runs:
            return runs[RUNS[key][r]]["meta"]["spec"]["ratio"]
        return r

    series = [  # key, label, marker
        ("vq4", "tpq", "TPQ", P.MARKER["tpq"]),
        ("fsq16", "fsq", "FSQ", P.MARKER["fsq"]),
        ("tasq", "tasq", "TaSQ (training-free)", "D"),
        ("posthoc", "posthoc", "Post-hoc PQ (training-free)", P.MARKER["posthoc"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, metric, ylab, ref in [(axes[0], "bpb", "C4 bits per byte (lower is better)", fp_bpb),
                                  (axes[1], "ruler", "RULER at 8K (higher is better)", fp_ruler)]:
        ax.axhline(ref, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(22, ref - 0.012 * (1 if metric == "bpb" else 2), "16-bit model", color=INK2, va="top", ha="center", fontsize=7)
        for key, ck, label, mk in series:
            xs, ys = [], []
            for r, name in RUNS[key].items():
                y = bpb(runs, name) if metric == "bpb" else ruler(rul, name)
                if y is not None:
                    xs.append(ratio(key, r))
                    ys.append(y)
            if not xs:
                continue
            ax.plot(xs, ys, color=C[ck], lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=label, zorder=3)
        # exploratory: TPQ with pairs at 8x. Open circles are reserved for TPQ with its codebook kept at
        # the k-means initialization, so a
        # filled blue circle with a short label instead.
        name = RUNS["vq2"][8]
        y = bpb(runs, name) if metric == "bpb" else ruler(rul, name)
        if y is not None:
            ax.plot([8], [y], ls="none", marker="o", ms=4.5, mfc=C["tpq"], mec="white", mew=0.8, zorder=4)
            ax.annotate("pairs†", (8, y), xytext=(6, -3) if metric == "bpb" else (6, 0), textcoords="offset points",
                        va="top" if metric == "bpb" else "center", ha="left",
                        fontsize=6.5, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32], ["8×", "16×", "32×"])
        ax.minorticks_off()
        ax.set_xlim(7, 36)
        ax.set_xlabel("Compression vs 16-bit K/V")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    axes[1].set_ylim(bottom=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=7)
    fig.tight_layout()
    save(fig, "rate")


# --------------------------------------------------------------------------- Fig. 1: method

def fig_method():
    fig, ax = plt.subplots(figsize=(6.8, 2.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=INK2, ls="-", fs=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     color=P.CONNECTOR, lw=1, shrinkA=0, shrinkB=0))

    # shared stages: surface fill; method-specific: method outline + 10% tint; the cache is the one focus highlight
    y, h = 13, 9
    box(1, y, 12, h, "Residual\nstream", P.CANVAS, ec=P.CONNECTOR)
    box(17, y, 11, h, "Encoder", P.SURFACE, ec=P.CONNECTOR, bold=True)
    box(33, y + 5, 22, 5.5, "TPQ: nearest codeword", P.tint(P.TPQ), ec=P.TPQ, fs=6.5)
    box(33, y - 1.5, 22, 5.5, "FSQ: round each number", P.tint(P.FSQ), ec=P.FSQ, fs=6.5)
    box(60, y, 10, h, "Code\n(cached)", P.FOCUS_FILL, ec=P.FOCUS, bold=True)
    box(75, y, 10, h, "Decoder", P.SURFACE, ec=P.CONNECTOR, bold=True)
    box(89.5, y, 9.5, h, "k_norm,\nRoPE,\nattention", P.CANVAS, ec=P.CONNECTOR, fs=6.5)
    ax.text(44, y + 12.5, "quantizer (one of)", ha="center", fontsize=6.5, color=INK2)
    for x0, x1 in [(12.3, 16.7), (28.3, 32.7), (55.3, 59.7), (70.3, 74.7), (85.3, 89.2)]:
        arrow(x0, y + h / 2, x1, y + h / 2)
    ax.text(51, 30.3, "replaces the K and V projections", ha="center", fontsize=7, color=INK2)
    ax.plot([17, 85], [29, 29], color=P.CONNECTOR, lw=0.8)
    ax.text(51, 7.5, "one code per token per layer, shared by K, V and all heads", ha="center",
            fontsize=7, color=INK2)
    # key
    for i, (fc, ec, lab) in enumerate([(P.SURFACE, P.CONNECTOR, "trained"),
                                       (P.CANVAS, P.CONNECTOR, "frozen (pretrained model)"),
                                       (P.FOCUS_FILL, P.FOCUS, "stored in the KV cache")]):
        ax.add_patch(FancyBboxPatch((2 + i * 33, 0.8), 2.5, 2.5, boxstyle="round,pad=0.2", fc=fc, ec=ec, lw=0.8))
        ax.text(5.6 + i * 33, 2, lab, va="center", fontsize=7, color=INK)
    save(fig, "method")


if __name__ == "__main__":
    fig_rate()
    fig_method()
