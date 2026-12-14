"""Codebook cluster figures from $KV_POOL/viz/codebook_viz.pt (made by scripts/codebook_viz_dump.py).

    .venv/bin/python scripts/codebook_figures.py      # -> results/figures/codebooks_8x.{pdf,png}, codebooks_16x.{pdf,png}

One row per layer, one sub-vector per row.
  8x  (exact 2D): original K/V (post-hoc PQ, flattened from 4D) | TPQ pairs untrained | TPQ pairs trained | FSQ trained + its grid
  16x (flattened from 4D): original K/V (post-hoc PQ) | TPQ untrained | TPQ trained | TPQ trained with its codebook kept at the k-means init
  motivation: one 2D sub-vector, three ways (data | FSQ-style grid | TPQ codebook)
Colors follow scripts/palette.py: codewords in TPQ blue, grids in FSQ orange.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import Voronoi, voronoi_plot_2d  # noqa: E402

import palette as P  # noqa: E402

DATA = os.path.join(os.environ.get("KV_POOL", os.path.expanduser("~/orcd/pool/tinyml")), "viz", "codebook_viz.pt")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
PT, CW, GRIDC, INK2 = P.CONNECTOR, P.TPQ, P.FSQ, P.MUTED
SUB = 0  # which sub-vector to show (0 = first; for the untrained encoder these are the top PCA directions)

plt.rcParams.update({**P.RC, "font.size": 7, "axes.spines.top": True, "axes.spines.right": True})


def sub(latent, ds, j=SUB):
    return latent.detach().float().numpy()[:, j * ds:(j + 1) * ds]


def flatten(pts, cws):
    """PCA of the points to 2D; codewords projected with the same map."""
    mu = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    return (pts - mu) @ vt[:2].T, (cws - mu) @ vt[:2].T


def unused_marks(ax, xy, mode, color):
    """How unused codewords / grid cells are drawn: 'cross', 'faint' (low-opacity dot) or 'none'."""
    if mode == "cross":
        ax.scatter(xy[:, 0], xy[:, 1], s=8, marker="x", c=color, lw=0.6, zorder=3)
    elif mode == "faint":
        ax.scatter(xy[:, 0], xy[:, 1], s=7, marker="o", c=color, alpha=0.25, lw=0, zorder=3)


def panel(ax, pts, cws=None, title="", regions=False, grid=None, lim=None, pt=(PT, 0.35, 1), unused="cross"):
    ax.scatter(pts[:, 0], pts[:, 1], s=pt[2], c=pt[0], alpha=pt[1], lw=0, rasterized=True)
    if cws is not None:
        if regions and len(cws) >= 4:
            voronoi_plot_2d(Voronoi(cws), ax=ax, show_points=False, show_vertices=False,
                            line_colors=CW, line_width=0.4, line_alpha=0.45)
        used = np.zeros(len(cws), bool)
        d = ((pts[:, None, :] - cws[None]) ** 2).sum(-1)
        used[np.unique(d.argmin(1))] = True
        ax.scatter(cws[used, 0], cws[used, 1], s=7, marker=P.MARKER["tpq"], c=CW, lw=0, zorder=3)
        unused_marks(ax, cws[~used], unused, CW)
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
        original(axes[row, 0], li, f"Layer {li}: original K/V, post-hoc PQ\n(flattened from {ph_ds}D)")
        for col, which in ((1, "untrained"), (2, "trained")):
            d = vq[which][li]
            panel(axes[row, col], sub(d["latent"], 2), d["codebook"][SUB].float().numpy(),
                  f"TPQ (pairs), {which}", regions=True)
        z = sub(fsq["trained"][li]["latent"], 2)
        cells = len(np.unique(np.round(z), axis=0))
        panel(axes[row, 3], z, None, f"FSQ, trained\n16×16 grid (same bits), {cells}/256 cells used",
              grid=np.arange(-8, 8) + 0.5)
    fig.suptitle("8× compression: one sub-vector per layer, held-out C4 tokens", fontsize=8)
    fig.tight_layout()
    save(fig, "codebooks_8x")

    # ---- 16x: groups of 4, flattened
    runs = D["runs"]
    fig, axes = plt.subplots(len(layers), 4, figsize=(7, 1.85 * len(layers)))
    for row, li in enumerate(layers):
        original(axes[row, 0], li, f"Layer {li}: original K/V\n(post-hoc PQ, 8× run)")
        for col, (run, which, lab) in enumerate([("vq_r16_ds4_t1.5e+07_s0", "untrained", "TPQ, untrained"),
                                                 ("vq_r16_ds4_t1.5e+07_s0", "trained", "TPQ, trained"),
                                                 ("vq_r16_ds4_frozen_t1.5e+07_s0", "trained", "TPQ, trained with its codebook\nkept at the k-means initialization")], 1):
            d = runs[run][which][li]
            p, c = flatten(sub(d["latent"], 4), d["codebook"][SUB].float().numpy())
            panel(axes[row, col], p, c, lab)
    fig.suptitle("16× compression, TPQ with groups of 4: one sub-vector per layer, held-out C4 tokens.\n"
                 "All panels flattened from 4D to 2D, so codewords that look close may not be.", fontsize=8)
    fig.tight_layout()
    save(fig, "codebooks_16x")


def motivation(layer=2, unused="cross", name="motivation"):
    """Motivation figure: one 2D sub-vector of trained TPQ (pairs, 8x), three ways.
    Data | uniform 16x16 grid over the data's range (FSQ's partition, same 8 bits) | trained TPQ codebook.
    Same points in every panel, so only the partition changes. The grid spans the full range of the points."""
    D = torch.load(DATA, map_location="cpu", weights_only=False)
    d = D["runs"]["vq_r8_ds2_t1.5e+07_s0"]["trained"][layer]
    pts, cws = sub(d["latent"], 2), d["codebook"][SUB].float().numpy()
    lo, hi = pts.min(0), pts.max(0)
    edges = [np.linspace(lo[i], hi[i], 17) for i in range(2)]
    cell = np.stack([np.clip(np.searchsorted(edges[i], pts[:, i]) - 1, 0, 15) for i in range(2)], 1)
    cells = len(np.unique(cell, axis=0))
    lim = (np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0))

    # cells the trained FSQ bottleneck itself uses for its first coordinate pair (its own latent, same layer)
    z = sub(D["runs"]["fsq_r8_t1.5e+07_s0"]["trained"][layer]["latent"], 2)
    fsq_cells = len(np.unique(np.round(z), axis=0))

    pt = (P.NOTE, 0.5, 1.8)  # plum (secondary accent): distinct from the FSQ-orange grid and TPQ-blue codewords
    faint = (P.NOTE, 0.12, 1.4)  # the partition panels: points recede so the subdivisions carry the panel
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
    panel(axes[0], pts, lim=lim, pt=pt)
    panel(axes[1], pts, lim=lim, pt=faint)
    # Not a method-comparison figure: the grid is drawn exactly like the codebook panel (same blue, same line
    # weight, same markers), so the only visible difference is the partition itself.
    for e in edges[0]:
        axes[1].axvline(e, color=CW, lw=0.4, alpha=0.45)
    for e in edges[1]:
        axes[1].axhline(e, color=CW, lw=0.4, alpha=0.45)
    # each used cell's reconstruction point (its centre); empty cells get none
    centre = [(e[:-1] + e[1:]) / 2 for e in edges]
    uc = np.unique(cell, axis=0)
    axes[1].scatter(centre[0][uc[:, 0]], centre[1][uc[:, 1]], s=7, marker=P.MARKER["tpq"], c=CW, lw=0, zorder=3)
    all_c = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2)
    empty = all_c[~(all_c[:, None] == uc[None]).all(-1).any(1)]
    unused_marks(axes[1], np.stack([centre[0][empty[:, 0]], centre[1][empty[:, 1]]], 1), unused, CW)
    panel(axes[2], pts, cws, regions=True, lim=lim, pt=faint, unused=unused)
    used = len(np.unique(((pts[:, None] - cws[None]) ** 2).sum(-1).argmin(1)))
    for ax, t in zip(axes, ["Data", f"Scalar grid (FSQ)\n{cells}/256 cells used",
                            f"Codebook (TPQ)\n{used}/256 codewords used"]):
        ax.set_title(t, fontsize=8)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    caption = (
        f"Draft caption (crop below the line). One 2D sub-vector of the KV latent: layer {layer} of Qwen3-0.6B-Base, "
        f"TPQ at 8× compression (sub-vectors of 2 dims), {len(pts):,} held-out C4 tokens, before rounding. "
        "All three panels show the same points. At the same 8 bits, a uniform 16×16 grid spanning the full range "
        f"of the points leaves {256 - cells} of its 256 cells empty, while the trained TPQ codebook puts its codewords "
        f"where the data is. Dots mark the centre of each used grid cell and each used codeword; "
        + {"none": "unused ones are not drawn; ", "faint": "faint dots mark unused ones; ",
           "cross": "× marks unused ones; "}[unused] +
        f"lines show each cell's or codeword's region. The trained FSQ "
        f"model, in its own latent, uses {fsq_cells}/256 cells for the same layer and coordinate pair.")
    fig.add_artist(plt.Line2D([0.02, 0.98], [0.175, 0.175], color=P.GRID, lw=0.8, ls=(0, (3, 3))))
    import textwrap
    fig.text(0.02, 0.15, textwrap.fill(caption, 140), ha="left", va="top", fontsize=6.5, color=P.MUTED)
    save(fig, name)


def motivation_real(layer=2, unused="faint", name="motivation-real"):
    """Real-quantizer version: each trained model on its own latent, with its own quantization points.
    FSQ (L=16): its first two latent coordinates, bounded, in level units; rounding to integers gives the code, so the
    16x16 = 256 cells (8 bits) are the unit squares around the integers -8..7. The panel shows FSQ's whole value range.
    TPQ (pairs): its first 2-dim sub-vector and that sub-vector's 256 codewords (8 bits). Different encoders, so the two
    panels show different points; both are layer `layer` of the 8x runs on the same held-out tokens."""
    D = torch.load(DATA, map_location="cpu", weights_only=False)
    faint = (P.NOTE, 0.12, 1.4)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4))

    # FSQ: real grid
    z = sub(D["runs"]["fsq_r8_t1.5e+07_s0"]["trained"][layer]["latent"], 2)
    q = np.round(z).astype(int)
    used_c = np.unique(q, axis=0)
    lim = (np.array([-8.5, -8.5]), np.array([7.5, 7.5]))
    panel(axes[0], z, lim=lim, pt=faint)
    pad = 0.08 * 16
    axes[0].set_xlim(-8.5 - pad * 0.1, 7.5 + pad * 0.1)
    axes[0].set_ylim(-8.5 - pad * 0.1, 7.5 + pad * 0.1)
    for g in np.arange(-8.5, 8.0, 1.0):
        axes[0].axvline(g, color=CW, lw=0.4, alpha=0.45)
        axes[0].axhline(g, color=CW, lw=0.4, alpha=0.45)
    axes[0].scatter(used_c[:, 0], used_c[:, 1], s=7, marker=P.MARKER["tpq"], c=CW, lw=0, zorder=3)
    allc = np.stack(np.meshgrid(np.arange(-8, 8), np.arange(-8, 8), indexing="ij"), -1).reshape(-1, 2)
    empty = allc[~(allc[:, None] == used_c[None]).all(-1).any(1)]
    unused_marks(axes[0], empty.astype(float), unused, CW)
    for ax in axes:  # matched square boxes (FSQ's grid has equal units; TPQ's box is square for symmetry)
        ax.set_box_aspect(1)

    # TPQ: real codebook
    d = D["runs"]["vq_r8_ds2_t1.5e+07_s0"]["trained"][layer]
    pts, cws = sub(d["latent"], 2), d["codebook"][SUB].float().numpy()
    panel(axes[1], pts, cws, regions=True, pt=faint, unused=unused)
    used = len(np.unique(((pts[:, None] - cws[None]) ** 2).sum(-1).argmin(1)))

    axes[0].set_title(f"FSQ (trained)\n{len(used_c)}/256 cells used", fontsize=8)
    axes[1].set_title(f"TPQ (trained)\n{used}/256 codewords used", fontsize=8)
    fig.tight_layout(rect=(0, 0.27, 1, 1))
    caption = (
        f"Draft caption (crop below the line). Each trained model at 8× compression, layer {layer} of Qwen3-0.6B-Base, "
        f"{len(pts):,} held-out C4 tokens, before rounding. Left: FSQ's first two latent coordinates. Each coordinate "
        "is rounded to one of 16 levels, so the pair has 256 cells (8 bits); the panel shows FSQ's full value range. "
        "Right: TPQ's first 2-dim sub-vector and its 256 codewords (8 bits). The two models have different encoders, so "
        "the points differ. Dots mark used cells and codewords; "
        + {"none": "unused ones are not drawn; ", "faint": "faint dots mark unused ones; ",
           "cross": "× marks unused ones; "}[unused] +
        "lines show each cell's or codeword's region.")
    fig.add_artist(plt.Line2D([0.02, 0.98], [0.245, 0.245], color=P.GRID, lw=0.8, ls=(0, (3, 3))))
    import textwrap
    fig.text(0.02, 0.22, textwrap.fill(caption, 112), ha="left", va="top", fontsize=6.5, color=P.MUTED)
    save(fig, name)


if __name__ == "__main__":
    main()
    for mode in ("none", "faint", "cross"):  # three treatments of unused cells / codewords, kept as options
        motivation(unused=mode, name=f"motivation_unused-{mode}")
        motivation_real(unused=mode, name=f"motivation-real_unused-{mode}")
