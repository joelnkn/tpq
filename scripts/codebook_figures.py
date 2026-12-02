"""Codebook cluster figures from $KV_POOL/viz/codebook_viz.pt (made by scripts/codebook_viz_dump.py).

    .venv/bin/python scripts/codebook_figures.py      # -> paper/figures/codebooks_8x.{pdf,png}, codebooks_16x.{pdf,png}

One row per layer, one sub-vector per row.
  8x  (exact 2D): original K/V (post-hoc VQ, flattened from 4D) | VQ pairs untrained | VQ pairs trained | FSQ trained + its grid
  16x (flattened from 4D): original K/V (post-hoc VQ) | VQ untrained | VQ trained | VQ fixed codebook (trained)
Points are held-out C4 tokens (grey); codewords are orange; lines in the exact-2D panels are each codeword's region.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import Voronoi, voronoi_plot_2d  # noqa: E402

DATA = os.path.join(os.environ.get("KV_POOL", os.path.expanduser("~/orcd/pool/tinyml")), "viz", "codebook_viz.pt")
OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
PT, CW, GRIDC, INK2 = "#9c9c9c", "#f47230", "#257de0", "#6b6b6b"
SUB = 0  # which sub-vector to show (0 = first; for the untrained encoder these are the top PCA directions)

plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "pdf.fonttype": 42})


def sub(latent, ds, j=SUB):
    return latent.detach().float().numpy()[:, j * ds:(j + 1) * ds]


def flatten(pts, cws):
    """PCA of the points to 2D; codewords projected with the same map."""
    mu = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    return (pts - mu) @ vt[:2].T, (cws - mu) @ vt[:2].T


def panel(ax, pts, cws=None, title="", regions=False, grid=None, lim=None):
    ax.scatter(pts[:, 0], pts[:, 1], s=1, c=PT, alpha=0.35, lw=0, rasterized=True)
    if cws is not None:
        if regions and len(cws) >= 4:
            voronoi_plot_2d(Voronoi(cws), ax=ax, show_points=False, show_vertices=False,
                            line_colors=CW, line_width=0.4, line_alpha=0.45)
        used = np.zeros(len(cws), bool)
        d = ((pts[:, None, :] - cws[None]) ** 2).sum(-1)
        used[np.unique(d.argmin(1))] = True
        ax.scatter(cws[used, 0], cws[used, 1], s=6, c=CW, lw=0, zorder=3)
        ax.scatter(cws[~used, 0], cws[~used, 1], s=8, marker="x", c=CW, lw=0.6, zorder=3)
        title += f"\n{used.sum()}/{len(cws)} codewords used"
    if grid is not None:
        for g in grid:
            ax.axvline(g, color=GRIDC, lw=0.4, alpha=0.6)
            ax.axhline(g, color=GRIDC, lw=0.4, alpha=0.6)
    lo, hi = np.percentile(pts, [0.5, 99.5], axis=0) if lim is None else lim
    pad = 0.08 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    print("wrote", os.path.relpath(os.path.join(OUT, name)) + ".{pdf,png}")


def main():
    D = torch.load(DATA, map_location="cpu", weights_only=False)
    layers = D["layers"]
    ph = D["posthoc"]
    ph_ds = ph["spec"]["ds"]

    def original(ax, li, title):
        p, c = flatten(sub(D["raw"][li], ph_ds), ph["codebook"][li][SUB].float().numpy())
        panel(ax, p, c, title)

    # ---- 8x: exact 2D
    vq, fsq = D["runs"]["vq_r8_ds2_t1.5e+07_s0"], D["runs"]["fsq_r8_t1.5e+07_s0"]
    fig, axes = plt.subplots(len(layers), 4, figsize=(7, 1.85 * len(layers)))
    for row, li in enumerate(layers):
        original(axes[row, 0], li, f"Layer {li}: original K/V, post-hoc VQ\n(flattened from {ph_ds}D)")
        for col, which in ((1, "untrained"), (2, "trained")):
            d = vq[which][li]
            panel(axes[row, col], sub(d["latent"], 2), d["codebook"][SUB].float().numpy(),
                  f"VQ bottleneck (pairs), {which}", regions=True)
        z = sub(fsq["trained"][li]["latent"], 2)
        cells = len(np.unique(np.round(z), axis=0))
        panel(axes[row, 3], z, None, f"FSQ bottleneck, trained\n16×16 grid (same bits), {cells}/256 cells used",
              grid=np.arange(-8, 8) + 0.5)
    fig.suptitle("8× compression: one sub-vector per layer, held-out C4 tokens", fontsize=8)
    fig.tight_layout()
    save(fig, "codebooks_8x")

    # ---- 16x: groups of 4, flattened
    runs = D["runs"]
    fig, axes = plt.subplots(len(layers), 4, figsize=(7, 1.85 * len(layers)))
    for row, li in enumerate(layers):
        original(axes[row, 0], li, f"Layer {li}: original K/V\n(post-hoc VQ, 8× run)")
        for col, (run, which, lab) in enumerate([("vq_r16_ds4_t1.5e+07_s0", "untrained", "VQ, untrained"),
                                                 ("vq_r16_ds4_t1.5e+07_s0", "trained", "VQ, trained"),
                                                 ("vq_r16_ds4_frozen_t1.5e+07_s0", "trained", "VQ, trained,\nfixed codebook")], 1):
            d = runs[run][which][li]
            p, c = flatten(sub(d["latent"], 4), d["codebook"][SUB].float().numpy())
            panel(axes[row, col], p, c, lab)
    fig.suptitle("16× compression, VQ bottleneck with groups of 4: one sub-vector per layer, held-out C4 tokens.\n"
                 "All panels flattened from 4D to 2D, so codewords that look close may not be.", fontsize=8)
    fig.tight_layout()
    save(fig, "codebooks_16x")


if __name__ == "__main__":
    main()
