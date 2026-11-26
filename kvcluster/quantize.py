"""Approximation primitives for the KV cache: scalar (uniform) quantization and
vector / product quantization of per-token vectors.

Shapes follow compress.py: x is (N, T, D) = (batch*kv_head, tokens, head_dim).
"""
from __future__ import annotations

import torch

from .kmeans import batched_kmeans, scatter_mean


def _pq_groups(x: torch.Tensor, n_bit: int) -> torch.Tensor:
    """Asymmetric min/max fake-quantization along the LAST dim of x (any leading shape).

    x_hat = s * (clamp(round(x / s) + z, 0, 2^b - 1) - z),  z = -round(mn / s)  (NOT clamped),
    with (s, z) stored per group (both counted as fp16 in costs.py).

    Integer zero point => the grid is aligned to 0, so near-zero entries stay ~0 (unbiased);
    a float offset (x_hat = mn + s*q) biases them and measurably hurts per-token key quant.
    The lab's pseudo_quantize_tensor CLAMPS z to [0, 2^b-1], which assumes every group's range
    contains 0 and silently clips all-positive / all-negative groups (e.g. a key channel with a
    large constant offset under KIVI-style per-channel grouping). We don't clamp z.
    """
    mx, mn = x.amax(-1, keepdim=True), x.amin(-1, keepdim=True)
    max_int = 2 ** n_bit - 1
    s = (mx - mn).clamp(min=1e-5) / max_int
    z = -torch.round(mn / s)
    return s * (torch.clamp(torch.round(x / s) + z, 0, max_int) - z)


def fake_quant(x: torch.Tensor, n_bit: int, group: int = 32, axis: str = "token") -> torch.Tensor:
    """Uniform fake quantization (quantize then dequantize) of x: (N, T, D).

    axis="token":   groups of `group` consecutive channels within each token (per-token,
                    as usually done for values; the lab's pseudo_quantize_tensor).
    axis="channel": groups of `group` consecutive TOKENS within each channel (per-channel,
                    as KIVI does for keys, whose outliers live in fixed channels).
    The last partial group is quantized on its own. Scale + zero point are fp16 per group.
    """
    if n_bit >= 16:
        return x
    xf = x.float()
    n, t, d = xf.shape
    if axis == "token":
        g = d if group <= 0 else min(group, d)
        full = (d // g) * g
        parts = [_pq_groups(xf[..., :full].reshape(n, t, d // g, g), n_bit).reshape(n, t, full)]
        if full < d:
            parts.append(_pq_groups(xf[..., full:], n_bit))
        out = torch.cat(parts, -1)
    elif axis == "channel":
        g = t if group <= 0 else min(group, t)
        full = (t // g) * g
        xt = xf.transpose(1, 2)                                   # (N, D, T)
        parts = [_pq_groups(xt[..., :full].reshape(n, d, t // g, g), n_bit).reshape(n, d, full)]
        if full < t:
            parts.append(_pq_groups(xt[..., full:], n_bit))
        out = torch.cat(parts, -1).transpose(1, 2)
    else:
        raise ValueError(f"axis must be 'token' or 'channel', got {axis!r}")
    return out.to(x.dtype)


@torch.no_grad()
def product_vq(x: torch.Tensor, n_codes: int, n_sub: int = 1, n_iter: int = 10, init: str = "uniform",
               weights: torch.Tensor | None = None, codebook_bits: int = 16, metric: str = "l2"):
    """Per-sequence (product) vector quantization of x: (N, T, D).

    Splits D into `n_sub` equal sub-vectors and runs k-means with `n_codes` centroids in each
    subspace (n_sub=1 is plain VQ = the value clustering of `value_cluster`). Every token is
    replaced by its concatenated nearest centroids.

    weights: (N, T) point weights for the centroid update (e.g. attention received).
    codebook_bits < 16 additionally fake-quantizes the centroids (per centroid).
    Returns (x_hat (N,T,D), assign (N, n_sub, T)).
    """
    n, t, d = x.shape
    assert d % n_sub == 0, f"head dim {d} not divisible by n_sub={n_sub}"
    ds = d // n_sub
    c = min(n_codes, t)
    xs = x.float().reshape(n, t, n_sub, ds).permute(0, 2, 1, 3).reshape(n * n_sub, t, ds)
    w = None if weights is None else weights.float().repeat_interleave(n_sub, 0)
    assign, _ = batched_kmeans(xs, c, n_iter=n_iter, init=init, metric=metric, weights=w)
    cent, _ = scatter_mean(xs, assign, c, weights=w)                 # (N*n_sub, C, ds)
    if codebook_bits < 16:
        cent = _pq_groups(cent, codebook_bits)
    xh = torch.gather(cent, 1, assign.unsqueeze(-1).expand(-1, -1, ds))
    xh = xh.reshape(n, n_sub, t, ds).permute(0, 2, 1, 3).reshape(n, t, d)
    return xh.to(x.dtype), assign.reshape(n, n_sub, t)
