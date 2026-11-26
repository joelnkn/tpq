"""Probe how close each attention head is to the "ideal" regime for value-grouped KV.

Ideal regime (the hypothesis we're testing):
  1. VALUE REDUNDANCY   the context values of a head take few distinct values, so
                        grouping tokens by value and storing one mean value per group
                        loses little.
  2. KEY ORTHOGONALITY  keys are spread out / near-orthogonal (high effective rank,
                        low |cos| between pairs).
  3. ORTHOGONALITY      within each value group the keys are near-orthogonal. Then a
     WITHIN GROUPS      query matches at most one member, and one summed key can stand
                        for the whole group ("OR" of its members).

For every (layer, kv_head) and every number of value groups C we report:

  head-level (independent of C)
    k_erank, v_erank      effective rank of mean-centered keys / values, divided by D
    k_cos, k_cos_c        mean |cos| between key pairs, raw / mean-centered
    v_nn_cos              mean over tokens of the max cosine to any other value
    attn_entropy          entropy of eval queries' attention over the context / log P

  value grouping (k-means on values into C groups; first n_sink tokens get their own group)
    v_unexpl              ||V - Vbar||^2 / ||V - mean V||^2   (value variance not explained)
    v_unexpl_attn         same, weighting tokens by the attention they receive
    k_cos_intra           mean |cos| of mean-centered keys between pairs inside a group
    k_cos_intra_ratio     k_cos_intra / k_cos_c   (< 1: group members more orthogonal than random)
    group_top1_share      attention-mass-weighted share of a group's mass taken by its top
                          member. ~1: "OR" regime, a summed key can work if keys are
                          orthogonal. ~1/n: diffuse regime, centroid + log n works.
                          (Synthetic check: with value-redundant orthogonal keys, `sum`
                          is exact for sharp attention and `centroid` is exact for diffuse
                          attention / identical keys.)
    err_vonly             rel. attention-output error, values -> group mean, keys exact
                          (the "pure clustering" loss, no key simplification)
    err_<rep>, tv_<rep>   one representative key + bias per group (see
                          compress.representative_keys). err = rel. output error,
                          tv = total-variation distance between the true and the
                          approximated attention mass over groups
    err_kmeans_k          reference: the k-means-on-keys + centroid method at the same C

All attention quantities use the continuation ("eval") queries against the
context keys only. Representatives that need fitting (lse_fit) are fitted on the last
`n_fit` context queries and evaluated on the continuation queries (held out).
"""
from __future__ import annotations

import torch

from .attention import capture_qkv
from .compress import cluster_lse, representative_keys
from .kmeans import batched_kmeans, scatter_mean

DEFAULT_REPS = ("centroid", "medoid", "sum", "sum_centered", "lse_fit")


def _erank(x: torch.Tensor) -> torch.Tensor:
    """Effective rank (exp of the singular-value entropy) of mean-centered x: (N,P,D) -> (N,)."""
    s = torch.linalg.svdvals(x - x.mean(1, keepdim=True))
    p = s / s.sum(-1, keepdim=True).clamp_min(1e-12)
    return torch.exp(-(p * (p + 1e-12).log()).sum(-1))


def _offdiag_abs_cos(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean |cos| over pairs i != j (optionally only where mask[i,j]). x: (N,P,D) -> (N,)."""
    xn = torch.nn.functional.normalize(x, dim=-1)
    g = (xn @ xn.transpose(1, 2)).abs()
    eye = torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
    m = (~eye).expand_as(g) if mask is None else (mask & ~eye)
    return (g * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)


def _rel_err(a, b):
    return (a - b).flatten(1).norm(dim=-1) / b.flatten(1).norm(dim=-1).clamp_min(1e-12)


def value_group_assign(v: torch.Tensor, n_groups: int, n_sink: int = 0, n_iter: int = 20,
                       init: str = "uniform", weights=None):
    """k-means on values with the first n_sink tokens as singleton groups. Returns (N,P) ids."""
    n, p, _ = v.shape
    n_sink = min(n_sink, n_groups - 1, p)
    a_mid, _ = batched_kmeans(v[:, n_sink:], n_groups - n_sink, n_iter=n_iter, init=init,
                              weights=None if weights is None else weights[:, n_sink:])
    sink_ids = torch.arange(n_groups - n_sink, n_groups, device=v.device).expand(n, -1)
    return torch.cat([sink_ids, a_mid], 1)


@torch.no_grad()
def probe_layer(cap: dict, ctx_len: int, n_groups=(16, 64), key_reps=DEFAULT_REPS,
                n_sink: int = 4, n_fit: int = 256, group_by: str = "v", device=None) -> list[dict]:
    """Probe every kv head of one captured layer (output of capture_qkv[layer])."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q, k, v = (cap[x][0].to(device).float() for x in ("q", "k", "v"))  # batch item 0
    s = cap["scaling"]
    hq, t, d = q.shape
    hkv = k.shape[0]
    g = hq // hkv
    p = ctx_len
    kc, vc = k[:, :p], v[:, :p]                                            # (N,P,D)
    q_eval = q[:, p:].reshape(hkv, g, t - p, d).reshape(hkv, -1, d)       # (N,Me,D)
    nf = min(n_fit, p)
    q_fit = q[:, p - nf:p].reshape(hkv, g, nf, d).reshape(hkv, -1, d)

    logits = torch.einsum("nmd,npd->nmp", q_eval, kc) * s                 # (N,Me,P)
    attn = logits.softmax(-1)
    exact = attn @ vc
    tok_mass = attn.mean(1)                                                # (N,P) attention received

    head = {
        "k_erank": (_erank(kc) / d).tolist(),
        "v_erank": (_erank(vc) / d).tolist(),
        "k_cos": _offdiag_abs_cos(kc).tolist(),
        "k_cos_c": _offdiag_abs_cos(kc - kc.mean(1, keepdim=True)).tolist(),
        "attn_entropy": (-(attn * (attn + 1e-12).log()).sum(-1).mean(1) / torch.log(torch.tensor(float(p)))).tolist(),
    }
    vn = torch.nn.functional.normalize(vc, dim=-1)
    gv = vn @ vn.transpose(1, 2)
    gv.diagonal(dim1=1, dim2=2).fill_(-2)
    head["v_nn_cos"] = gv.amax(-1).mean(-1).tolist()
    k_centered = kc - kc.mean(1, keepdim=True)

    rows = []
    for c in n_groups:
        feats = {"v": vc, "k": kc}[group_by]
        a = value_group_assign(feats, c, n_sink=n_sink)
        vbar, _ = scatter_mean(vc, a, c)
        vhat = torch.gather(vbar, 1, a.unsqueeze(-1).expand(-1, -1, d))
        var_tot = ((vc - vc.mean(1, keepdim=True)) ** 2).sum(-1)          # (N,P)
        var_res = ((vc - vhat) ** 2).sum(-1)
        res = {
            "v_unexpl": (var_res.sum(-1) / var_tot.sum(-1)).tolist(),
            "v_unexpl_attn": ((tok_mass * var_res).sum(-1) / (tok_mass * var_tot).sum(-1)).tolist(),
            "k_cos_intra": _offdiag_abs_cos(k_centered, a.unsqueeze(2) == a.unsqueeze(1)).tolist(),
            "err_vonly": _rel_err(attn @ vhat, exact).tolist(),
        }
        res["k_cos_intra_ratio"] = [x / y for x, y in zip(res["k_cos_intra"], head["k_cos_c"])]

        lse = cluster_lse(logits, a, c)                                    # (N,Me,C)
        p_true = lse.softmax(-1)
        # share of each group's mass carried by its single best-matching member, weighted by
        # group mass: ~1 => "OR" regime (one member answers; summed key works),
        # ~1/n => diffuse regime (centroid + log n works)
        idx = a.unsqueeze(1).expand_as(logits)
        gmax = torch.full_like(lse, float("-inf")).scatter_reduce(2, idx, logits, "amax", include_self=True)
        top1 = torch.where(torch.isfinite(lse), (gmax - lse).exp(), torch.zeros_like(lse))
        res["group_top1_share"] = (p_true * top1).sum(-1).mean(-1).tolist()
        for rep in key_reps:
            kr, br = representative_keys(kc, a, c, rep, importance=tok_mass, q_fit=q_fit, scaling=s)
            lh = torch.einsum("nmd,ncd->nmc", q_eval, kr) * s + br.unsqueeze(1)
            p_hat = lh.softmax(-1)
            res[f"err_{rep}"] = _rel_err(p_hat @ vbar, exact).tolist()
            res[f"tv_{rep}"] = (0.5 * (p_hat - p_true).abs().sum(-1).mean(-1)).tolist()

        # reference: cluster on KEYS, centroid + log n (the original kmeans method)
        ak = value_group_assign(kc, c, n_sink=n_sink)
        kr, br = representative_keys(kc, ak, c, "centroid")
        vk, _ = scatter_mean(vc, ak, c)
        lh = torch.einsum("nmd,ncd->nmc", q_eval, kr) * s + br.unsqueeze(1)
        res["err_kmeans_k"] = _rel_err(lh.softmax(-1) @ vk, exact).tolist()

        for h in range(hkv):
            row = {"kv_head": h, "C": c}
            row.update({kk: vv[h] for kk, vv in head.items()})
            row.update({kk: vv[h] for kk, vv in res.items()})
            rows.append(row)
    return rows


@torch.no_grad()
def probe_model(model, windows, ctx_len: int, layers=None, n_groups=(16, 64), key_reps=DEFAULT_REPS,
                n_sink: int = 4, n_fit: int = 256, group_by: str = "v", progress: bool = True):
    """Run probe_layer on every layer for each window; average over windows. Returns a DataFrame."""
    import pandas as pd
    import tqdm.auto as tqdm
    n_layers = getattr(model.config, "text_config", model.config).num_hidden_layers
    layers = list(range(n_layers)) if layers is None else list(layers)
    rows = []
    for wi, w in enumerate(tqdm.tqdm(windows, desc="probing") if progress else windows):
        caps = capture_qkv(model, w, layers)
        for l in layers:
            for r in probe_layer(caps[l], ctx_len, n_groups, key_reps, n_sink, n_fit, group_by):
                r.update(layer=l, window=wi)
                rows.append(r)
        del caps
    df = pd.DataFrame(rows)
    return df.groupby(["layer", "kv_head", "C"], as_index=False).mean(numeric_only=True).drop(columns="window")


# --------------------------------------------------------------------------- plots

def plot_head_heatmaps(df, metrics, C=None, cmap="viridis", ncols=3):
    """Layer x kv_head heatmap per metric (rows filtered to one C for group metrics)."""
    import math
    import matplotlib.pyplot as plt
    if C is not None:
        df = df[df.C == C]
    else:
        df = df[df.C == df.C.min()]
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False)
    for ax, m in zip(axes.ravel(), metrics):
        pv = df.pivot(index="layer", columns="kv_head", values=m)
        im = ax.imshow(pv.values, aspect="auto", cmap=cmap, origin="lower")
        ax.set_title(m); ax.set_xlabel("kv head"); ax.set_ylabel("layer")
        plt.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    fig.suptitle(f"per-head probes (C={C if C is not None else df.C.min()})")
    fig.tight_layout()
    return fig


def plot_ideal_scatter(df, C, x="v_unexpl_attn", y="k_cos_intra_ratio", color="layer", ax=None):
    """Each point is a (layer, kv_head). Ideal heads sit bottom-left: values redundant
    (little unexplained value variance) AND keys inside a value group near-orthogonal."""
    import matplotlib.pyplot as plt
    d = df[df.C == C]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(d[x], d[y], c=d[color], cmap="viridis", s=25)
    plt.colorbar(sc, ax=ax, label=color)
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(f"C={C}: bottom-left = ideal")
    ax.grid(alpha=0.3)
    return ax


def summarize(df, cols=None):
    """Mean over heads of each metric, per C."""
    cols = cols or [c for c in df.columns if c not in ("layer", "kv_head", "C")]
    return df.groupby("C")[cols].mean().T
