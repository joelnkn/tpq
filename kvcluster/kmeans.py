"""Batched k-means in pure torch.

All functions operate on a batch of independent point sets, e.g. one set per
(batch, kv_head): X has shape (N, P, F) -> N independent clusterings of P points.
"""
from __future__ import annotations

import torch


def _init_centroids(x: torch.Tensor, k: int, init, generator=None) -> torch.Tensor:
    n, p, f = x.shape
    if isinstance(init, torch.Tensor):  # explicit (N, k, F) starting centroids
        assert init.shape == (n, k, f), (tuple(init.shape), (n, k, f))
        return init.to(x).clone()
    if init == "uniform":
        # evenly spaced along the sequence axis -- a cheap, deterministic init that
        # exploits the temporal locality of keys
        idx = torch.linspace(0, p - 1, k, device=x.device).round().long()
        return x[:, idx].clone()
    if init == "random":
        idx = torch.stack([torch.randperm(p, device=x.device, generator=generator)[:k] for _ in range(n)])
        return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, f)).clone()
    if init == "kmeans++":
        return _kmeanspp(x, k, generator)
    raise ValueError(f"unknown init {init!r}")


def _kmeanspp(x: torch.Tensor, k: int, generator=None) -> torch.Tensor:
    n, p, f = x.shape
    ar = torch.arange(n, device=x.device)
    first = torch.randint(0, p, (n,), device=x.device, generator=generator)
    cents = [x[ar, first]]
    d2 = ((x - cents[0].unsqueeze(1)) ** 2).sum(-1)
    for _ in range(1, k):
        probs = d2.clamp_min(0) + 1e-12
        nxt = torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=generator).squeeze(-1)
        c = x[ar, nxt]
        cents.append(c)
        d2 = torch.minimum(d2, ((x - c.unsqueeze(1)) ** 2).sum(-1))
    return torch.stack(cents, 1)


@torch.no_grad()
def batched_kmeans(
    x: torch.Tensor,
    k: int,
    n_iter: int = 10,
    init: str = "uniform",
    metric: str = "l2",
    weights: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
):
    """Cluster each of N point sets independently.

    Args:
        x: (N, P, F) points.
        k: number of clusters (same for every set).
        metric: "l2" or "cosine" (spherical k-means on normalized points).
        weights: optional (N, P) non-negative point weights for the centroid update.

    Returns:
        assign: (N, P) long, cluster id of every point.
        centroids: (N, k, F) in the clustering feature space.
    """
    x = x.float()
    if metric == "cosine":
        x = torch.nn.functional.normalize(x, dim=-1)
    n, p, f = x.shape
    k = min(k, p)
    c = _init_centroids(x, k, init, generator)
    w = torch.ones(n, p, device=x.device) if weights is None else weights.float()

    assign = None
    for _ in range(n_iter):
        if metric == "cosine":
            new_assign = torch.einsum("npf,nkf->npk", x, c).argmax(-1)
        else:
            new_assign = torch.cdist(x, c).argmin(-1)
        if assign is not None and torch.equal(new_assign, assign):
            break
        assign = new_assign
        one_hot = torch.zeros(n, p, k, device=x.device)
        one_hot.scatter_(2, assign.unsqueeze(-1), 1.0)
        one_hot = one_hot * w.unsqueeze(-1)
        mass = one_hot.sum(1)  # (N, k)
        new_c = torch.einsum("npk,npf->nkf", one_hot, x) / mass.clamp_min(1e-12).unsqueeze(-1)
        # keep the old centroid for empty clusters
        c = torch.where((mass > 0).unsqueeze(-1), new_c, c)
        if metric == "cosine":
            c = torch.nn.functional.normalize(c, dim=-1)
    if assign is None:  # n_iter == 0
        assign = torch.cdist(x, c).argmin(-1)
    return assign, c


def scatter_mean(src: torch.Tensor, assign: torch.Tensor, k: int, weights: torch.Tensor | None = None):
    """Per-cluster (weighted) mean of src.

    src: (N, P, D), assign: (N, P), weights: (N, P) or None.
    Returns (mean (N, k, D), mass (N, k)).
    """
    n, p, d = src.shape
    w = torch.ones(n, p, device=src.device, dtype=torch.float32) if weights is None else weights.float()
    sums = torch.zeros(n, k, d, device=src.device, dtype=torch.float32)
    sums.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, d), src.float() * w.unsqueeze(-1))
    mass = torch.zeros(n, k, device=src.device, dtype=torch.float32)
    mass.scatter_add_(1, assign, w)
    return sums / mass.clamp_min(1e-12).unsqueeze(-1), mass


def cluster_counts(assign: torch.Tensor, k: int) -> torch.Tensor:
    n, p = assign.shape
    counts = torch.zeros(n, k, device=assign.device, dtype=torch.float32)
    counts.scatter_add_(1, assign, torch.ones(n, p, device=assign.device))
    return counts
