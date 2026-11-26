"""Offline analysis on captured q/k/v (no model forward needed per trial).

Typical loop:
    qkv = capture_qkv(model, window, layers=[0, 8, 16])
    errs = method_attention_errors(qkv[8], ctx_len=1024, methods={...}, ratios=[...])
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .compress import CompressedKV, get_method


def _rep(x, g):
    return x if g == 1 else x.repeat_interleave(g, dim=1)


@torch.no_grad()
def attention_error(q, k, v, ctx_len: int, method: str, budget: int, scaling: float,
                    obs_window: int = 32, device=None, per_head: bool = False, **kw):
    """Relative L2 error of continuation-query attention outputs, compressed vs exact.

    q: (B,Hq,T,D), k/v: (B,Hkv,T,D) from capture_qkv. Context = first ctx_len tokens.
    Returns a float, or a (Hq,) tensor when per_head=True.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q, k, v = (x.to(device).float() for x in (q, k, v))
    b, hq, t, d = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    p, s = ctx_len, t - ctx_len

    w = min(obs_window, p)
    q_obs = q[:, :, p - w:p].reshape(b * hkv, g * w, d) if w else None
    comp: CompressedKV = get_method(method)(
        k[:, :, :p].reshape(b * hkv, p, d), v[:, :, :p].reshape(b * hkv, p, d), q_obs,
        budget=budget, scaling=scaling, **kw)
    c = comp.n_slots
    kc, vc = comp.k.reshape(b, hkv, c, d).float(), comp.v.reshape(b, hkv, c, d).float()
    bias = comp.bias.reshape(b, hkv, 1, c).float()

    qs = q[:, :, p:]
    k_all = torch.cat([kc, k[:, :, p:]], 2)
    v_all = torch.cat([vc, v[:, :, p:]], 2)
    causal = torch.full((s, s), float("-inf"), device=device).triu(1)
    mask = _rep(torch.cat([bias.expand(b, hkv, s, c), causal.expand(b, hkv, s, s)], -1), g)
    approx = F.scaled_dot_product_attention(qs, _rep(k_all, g), _rep(v_all, g), attn_mask=mask, scale=scaling)
    exact = F.scaled_dot_product_attention(q, _rep(k, g), _rep(v, g), is_causal=True, scale=scaling)[:, :, p:]
    if per_head:
        return ((approx - exact).flatten(2).norm(dim=-1) / exact.flatten(2).norm(dim=-1)).mean(0).cpu()
    return ((approx - exact).norm() / exact.norm()).item()


def method_attention_errors(captured: dict, ctx_len: int, methods: dict[str, dict], ratios,
                            obs_window: int = 32):
    """Grid of attention errors for one captured layer. Returns a DataFrame."""
    import pandas as pd
    rows = []
    for label, cfg in methods.items():
        cfg = dict(cfg)
        m = cfg.pop("method")
        for r in ratios:
            budget = max(1, int(round(r * ctx_len)))
            e = attention_error(captured["q"], captured["k"], captured["v"], ctx_len, m, budget,
                                captured["scaling"], obs_window=obs_window, **cfg)
            rows.append({"label": label, "ratio": r, "attn_err": e})
    return pd.DataFrame(rows)


@torch.no_grad()
def cluster_tightness(k: torch.Tensor, assign: torch.Tensor, n_clusters: int):
    """Within-cluster key variance relative to total variance (lower = tighter). k: (N,P,D)."""
    from .kmeans import scatter_mean
    k = k.float()
    cent, _ = scatter_mean(k, assign, n_clusters)
    within = ((k - torch.gather(cent, 1, assign.unsqueeze(-1).expand(-1, -1, k.shape[-1]))) ** 2).sum(-1).mean()
    total = ((k - k.mean(1, keepdim=True)) ** 2).sum(-1).mean()
    return (within / total).item()


def plot_key_pca(k_head: torch.Tensor, assign: torch.Tensor | None = None, ax=None, title=None):
    """2-D PCA of one head's keys (P, D), optionally colored by cluster assignment."""
    import matplotlib.pyplot as plt
    x = k_head.float() - k_head.float().mean(0)
    _, _, vt = torch.linalg.svd(x, full_matrices=False)
    xy = (x @ vt[:2].T).cpu().numpy()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    c = assign.cpu().numpy() if assign is not None else range(len(xy))
    ax.scatter(xy[:, 0], xy[:, 1], c=c, s=4, cmap="tab20" if assign is not None else "viridis")
    ax.set_title(title or ("keys colored by cluster" if assign is not None else "keys colored by position"))
    return ax
