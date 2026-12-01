"""KV-cache compression methods.

Every method takes the context (prefix) keys/values of ONE layer, flattened over
(batch, kv_head), and returns a fixed-size compressed cache plus a per-slot
additive attention-logit bias:

    fn(k, v, q_obs, budget, scaling, **kw) -> CompressedKV
        k, v   : (N, P, D)   post-RoPE keys and values of the P context tokens
        q_obs  : (N, M, D)   "observation" queries (the last few context queries,
                             all query heads of the GQA group stacked) - lets a
                             method estimate which keys future queries will hit
        budget : int         number of KV slots to keep per head
        scaling: float       attention softmax scale (1/sqrt(D) usually)

    CompressedKV.k, .v : (N, C, D), C <= budget
    CompressedKV.bias  : (N, C) float, added to q.k*scale before the softmax

Why the bias: if a cluster of n keys collapses to one representative key c
with value = mean of the cluster's values, then

    sum_i exp(q.k_i) v_i  ~=  exp(q.c + log n) * mean(v_i)

so the representative must carry `log n` in the logits to keep its share of
the softmax mass. Exact tokens get bias 0; empty clusters get -inf.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from .kmeans import batched_kmeans, cluster_counts, scatter_mean
from .quantize import fake_quant, product_vq

NEG_INF = float("-inf")


@dataclass
class CompressedKV:
    k: torch.Tensor
    v: torch.Tensor
    bias: torch.Tensor
    # optional: maps continuation (decode-time) values (N, S, D) to what the cache would store
    encode_v: Callable[[torch.Tensor], torch.Tensor] | None = None

    @property
    def n_slots(self) -> int:
        return self.k.shape[1]


METHODS: dict[str, Callable[..., CompressedKV]] = {}


def register(name: str):
    def deco(fn):
        METHODS[name] = fn
        return fn
    return deco


def get_method(name: str):
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; available: {sorted(METHODS)}")
    return METHODS[name]


# --------------------------------------------------------------------------- helpers

def _gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x: (N, P, D), idx: (N, C) -> (N, C, D)"""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _zeros_bias(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=torch.float32)


def obs_attention(k: torch.Tensor, q_obs: torch.Tensor | None, scaling: float) -> torch.Tensor | None:
    """Mean softmax attention each key receives from the observation queries: (N, P)."""
    if q_obs is None or q_obs.shape[1] == 0:
        return None
    logits = torch.einsum("nmd,npd->nmp", q_obs.float(), k.float()) * scaling
    return logits.softmax(-1).mean(1)


def _protected_split(p: int, budget: int, n_sink: int, n_recent: int):
    """Indices of the exact-kept sink/recent tokens and of the compressible middle."""
    # protected tokens never exceed the budget (sinks take priority over recent)
    n_sink = min(n_sink, p, budget)
    n_recent = min(n_recent, p - n_sink, budget - n_sink)
    sink = torch.arange(0, n_sink)
    recent = torch.arange(p - n_recent, p)
    middle = torch.arange(n_sink, p - n_recent)
    middle_budget = max(budget - n_sink - n_recent, 0)
    return sink, middle, recent, middle_budget


def _assemble(k, v, sink, recent, middle_kv: CompressedKV | None) -> CompressedKV:
    """Concatenate [sink | compressed middle | recent] (order is irrelevant to attention)."""
    parts_k, parts_v, parts_b = [], [], []
    for idx in (sink,):
        if len(idx):
            parts_k.append(k[:, idx]); parts_v.append(v[:, idx]); parts_b.append(_zeros_bias(k[:, idx]))
    if middle_kv is not None and middle_kv.n_slots:
        parts_k.append(middle_kv.k.to(k.dtype)); parts_v.append(middle_kv.v.to(v.dtype)); parts_b.append(middle_kv.bias)
    if len(recent):
        parts_k.append(k[:, recent]); parts_v.append(v[:, recent]); parts_b.append(_zeros_bias(k[:, recent]))
    return CompressedKV(torch.cat(parts_k, 1), torch.cat(parts_v, 1), torch.cat(parts_b, 1))


def cluster_lse(logits: torch.Tensor, assign: torch.Tensor, n_clusters: int) -> torch.Tensor:
    """Per-cluster log-sum-exp of attention logits.

    logits: (N, M, P) logits of M queries against P keys; assign: (N, P).
    Returns (N, M, C): log sum_{i in c} exp(logit_i), -inf for empty clusters.
    """
    n, m, p = logits.shape
    idx = assign.unsqueeze(1).expand(n, m, p)
    mx = torch.full((n, m, n_clusters), NEG_INF, device=logits.device, dtype=logits.dtype)
    mx = mx.scatter_reduce(2, idx, logits, reduce="amax", include_self=True)
    mx_safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    ex = torch.zeros_like(mx).scatter_add_(2, idx, (logits - torch.gather(mx_safe, 2, idx)).exp())
    return ex.log() + mx_safe


KEY_REPS = ("centroid", "attn_centroid", "medoid", "sum", "sum_centered", "lse_fit")


def representative_keys(
    k: torch.Tensor,
    assign: torch.Tensor,
    n_clusters: int,
    key_rep: str = "centroid",
    importance: torch.Tensor | None = None,
    q_fit: torch.Tensor | None = None,
    scaling: float = 1.0,
    use_bias: bool = True,
    ridge: float = 1e-3,
):
    """One representative key + logit bias per cluster.

    The target is  s*q.k_rep + bias  ~=  log sum_{i in c} exp(s*q.k_i)  for the queries
    we care about (s = attention scale). Options:

      centroid       mean key,          bias log n   (exact when member keys are identical)
      attn_centroid  attention-weighted mean key, bias log n
      medoid         real member nearest the centroid, bias log n
      sum            sum of member keys, bias 0   ("OR" of near-orthogonal keys)
      sum_centered   mu + sum_i (k_i - mu) with mu = mean of ALL keys of the head, bias 0
                     (keys share a big common component; only sum the deviations)
      lse_fit        ridge least-squares fit of (k_rep, bias) so that s*q.k_rep + bias
                     matches the true cluster LSE on q_fit (N, M, D) queries

    use_bias=False drops the log n bias (ignored by lse_fit, whose bias is fitted).
    Returns kc (N, C, D) float, bias (N, C) float (-inf for empty clusters).
    """
    k = k.float()
    counts = cluster_counts(assign, n_clusters)
    logn = counts.log() if use_bias else torch.zeros_like(counts)
    zero = torch.zeros_like(counts)

    if key_rep == "centroid":
        kc, _ = scatter_mean(k, assign, n_clusters); bias = logn
    elif key_rep == "attn_centroid":
        assert importance is not None, "attn_centroid needs observation queries"
        kc, _ = scatter_mean(k, assign, n_clusters, weights=importance + 1e-8); bias = logn
    elif key_rep == "medoid":
        kc_mean, _ = scatter_mean(k, assign, n_clusters)
        d = (k - _gather(kc_mean, assign)).norm(dim=-1)  # (N, P) distance to own centroid
        big = torch.full((k.shape[0], k.shape[1], n_clusters), float("inf"), device=k.device)
        big.scatter_(2, assign.unsqueeze(-1), d.unsqueeze(-1))
        kc = _gather(k, big.argmin(1)); bias = logn
    elif key_rep == "sum":
        kc, _ = scatter_mean(k, assign, n_clusters); kc = kc * counts.unsqueeze(-1); bias = zero
    elif key_rep == "sum_centered":
        mu = k.mean(1, keepdim=True)
        kc, _ = scatter_mean(k - mu, assign, n_clusters)
        kc = mu + kc * counts.unsqueeze(-1); bias = zero
    elif key_rep == "lse_fit":
        assert q_fit is not None and q_fit.shape[1] > 0, "lse_fit needs fitting queries"
        qf = q_fit.float() * scaling                                    # (N, M, D)
        target = cluster_lse(torch.einsum("nmd,npd->nmp", qf, k), assign, n_clusters)  # (N, M, C)
        target = torch.where(torch.isfinite(target), target, torch.zeros_like(target))
        x = torch.cat([qf, torch.ones_like(qf[..., :1])], -1)          # (N, M, D+1)
        xtx = x.transpose(1, 2) @ x
        lam = ridge * xtx.diagonal(dim1=1, dim2=2).mean(-1).view(-1, 1, 1)
        eye = torch.eye(x.shape[-1], device=x.device)
        w = torch.linalg.solve(xtx + lam * eye, x.transpose(1, 2) @ target)  # (N, D+1, C)
        kc, bias = w[:, :-1].transpose(1, 2), w[:, -1]
    else:
        raise ValueError(f"unknown key_rep {key_rep!r}; options {KEY_REPS}")
    bias = torch.where(counts > 0, bias, torch.full_like(bias, NEG_INF))
    return kc, bias


def merge_clusters(
    k: torch.Tensor,
    v: torch.Tensor,
    assign: torch.Tensor,
    n_clusters: int,
    importance: torch.Tensor | None = None,
    key_rep: str = "centroid",
    value_agg: str = "mean",
    use_bias: bool = True,
    q_fit: torch.Tensor | None = None,
    scaling: float = 1.0,
) -> CompressedKV:
    """Collapse each cluster to one (representative key, aggregated value, bias) slot.

    key_rep:   see representative_keys
    value_agg: "mean" | "attn" (weighted by observation attention)
    """
    kc, bias = representative_keys(k, assign, n_clusters, key_rep, importance, q_fit, scaling, use_bias)
    if value_agg == "mean":
        vc, _ = scatter_mean(v, assign, n_clusters)
    elif value_agg == "attn":
        assert importance is not None, "value_agg='attn' needs observation queries"
        vc, _ = scatter_mean(v, assign, n_clusters, weights=importance + 1e-8)
    else:
        raise ValueError(f"unknown value_agg {value_agg!r}")
    return CompressedKV(kc, vc, bias)


# --------------------------------------------------------------------------- methods

@register("full")
def full(k, v, q_obs=None, budget=None, scaling=None, **_):
    return CompressedKV(k, v, _zeros_bias(k))


@register("streaming")
def streaming(k, v, q_obs=None, budget=0, scaling=None, n_sink: int = 4, **_):
    """StreamingLLM-style: keep `n_sink` attention-sink tokens + the most recent ones."""
    p = k.shape[1]
    if budget >= p:
        return full(k, v)
    n_sink = min(n_sink, budget)
    sink = torch.arange(n_sink)
    recent = torch.arange(p - (budget - n_sink), p)
    return _assemble(k, v, sink, recent, None)


@register("random")
def random_evict(k, v, q_obs=None, budget=0, scaling=None, n_sink: int = 0, n_recent: int = 0, seed: int = 0, **_):
    p = k.shape[1]
    if budget >= p:
        return full(k, v)
    sink, middle, recent, mb = _protected_split(p, budget, n_sink, n_recent)
    g = torch.Generator(device="cpu").manual_seed(seed)
    keep = middle[torch.randperm(len(middle), generator=g)[:mb]].sort().values
    idx = torch.cat([sink, keep, recent]).to(k.device)
    return CompressedKV(k[:, idx], v[:, idx], _zeros_bias(k[:, idx]))


@register("snapkv")
def snapkv(k, v, q_obs=None, budget=0, scaling=1.0, n_sink: int = 0, n_recent: int = 32,
           pool_kernel: int = 7, **_):
    """Eviction by observation-window attention (SnapKV / H2O flavour): keep top-`budget` keys."""
    p = k.shape[1]
    if budget >= p:
        return full(k, v)
    sink, middle, recent, mb = _protected_split(p, budget, n_sink, n_recent)
    score = obs_attention(k, q_obs, scaling)
    if score is None:
        raise ValueError("snapkv needs observation queries (obs_window > 0)")
    if pool_kernel > 1:  # smooth scores so neighbouring tokens are kept together
        score = F.max_pool1d(score.unsqueeze(1), pool_kernel, stride=1, padding=pool_kernel // 2).squeeze(1)
    mid_score = score[:, middle.to(k.device)]
    top = mid_score.topk(mb, dim=-1).indices.sort(-1).values + len(sink)  # (N, mb)
    n = k.shape[0]
    idx = torch.cat([sink.to(k.device).expand(n, -1), top, recent.to(k.device).expand(n, -1)], 1)
    kk, vv = _gather(k, idx), _gather(v, idx)
    return CompressedKV(kk, vv, _zeros_bias(kk))


@register("pool")
def pool(k, v, q_obs=None, budget=0, scaling=1.0, n_sink: int = 4, n_recent: int = 0,
         key_rep: str = "centroid", value_agg: str = "mean", use_bias: bool = True, **_):
    """Merge contiguous runs of tokens (clusters defined purely by position).

    The natural ablation for k-means: same merge rule, no learned assignment.
    """
    p = k.shape[1]
    if budget >= p:
        return full(k, v)
    sink, middle, recent, mb = _protected_split(p, budget, n_sink, n_recent)
    if mb == 0:
        return _assemble(k, v, sink, recent, None)
    m = len(middle)
    assign = (torch.arange(m, device=k.device) * mb // m).expand(k.shape[0], -1).contiguous()
    mid = middle.to(k.device)
    imp = obs_attention(k, q_obs, scaling)
    imp = imp[:, mid] if imp is not None else None
    merged = merge_clusters(k[:, mid], v[:, mid], assign, mb, imp, key_rep, value_agg, use_bias,
                            q_fit=q_obs, scaling=scaling)
    return _assemble(k, v, sink, recent, merged)


@register("kmeans")
def kmeans(k, v, q_obs=None, budget=0, scaling=1.0,
           n_sink: int = 4, n_recent: int = 0,
           feature: str = "k", kv_lambda: float = 1.0, pos_lambda: float = 0.0,
           metric: str = "l2", n_iter: int = 10, init: str = "uniform",
           key_rep: str = "centroid", value_agg: str = "mean", use_bias: bool = True,
           weight_by_attn: bool = False, seed: int = 0, **_):
    """Cluster the context keys (optionally keys+values) per head; one slot per cluster.

    feature:        "k"  cluster on keys only
                    "kv" cluster on [k/|k|_avg, kv_lambda * v/|v|_avg]
                    "v"  cluster on values only (ablation)
    pos_lambda:     >0 appends a scaled normalized position, nudging clusters to be contiguous
    weight_by_attn: weight points by observation attention in the k-means centroid update
    """
    p = k.shape[1]
    if budget >= p:
        return full(k, v)
    sink, middle, recent, mb = _protected_split(p, budget, n_sink, n_recent)
    if mb == 0:
        return _assemble(k, v, sink, recent, None)
    mid = middle.to(k.device)
    km, vm = k[:, mid].float(), v[:, mid].float()

    def _norm(x):
        return x / x.norm(dim=-1).mean(-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)

    if feature == "k":
        feats = km
    elif feature == "v":
        feats = vm
    elif feature == "kv":
        feats = torch.cat([_norm(km), kv_lambda * _norm(vm)], -1)
    else:
        raise ValueError(f"unknown feature {feature!r}")
    if pos_lambda > 0:
        pos = torch.linspace(0, 1, len(mid), device=k.device).view(1, -1, 1).expand(km.shape[0], -1, 1)
        scale = feats.norm(dim=-1).mean() if feature == "k" else 1.0
        feats = torch.cat([feats, pos_lambda * scale * pos], -1)

    imp = obs_attention(k, q_obs, scaling)
    imp = imp[:, mid] if imp is not None else None
    g = torch.Generator(device=k.device).manual_seed(seed) if init != "uniform" else None
    assign, _ = batched_kmeans(feats, mb, n_iter=n_iter, init=init, metric=metric,
                               weights=imp if (weight_by_attn and imp is not None) else None,
                               generator=g)
    merged = merge_clusters(km, vm, assign, mb, imp, key_rep, value_agg, use_bias,
                            q_fit=q_obs, scaling=scaling)
    return _assemble(k, v, sink, recent, merged)


@register("value_cluster")
def value_cluster(k, v, q_obs=None, budget=0, scaling=1.0, n_sink: int = 0, n_recent: int = 0,
                  feature: str = "v", n_iter: int = 10, init: str = "uniform", metric: str = "l2",
                  value_agg: str = "mean", **_):
    """PURE value clustering: keys stay exact, each value is replaced by its cluster's mean.

    `budget` = number of value clusters (per head). Isolates the loss from sharing values,
    with no key simplification. Grouping feature: "v" (values) or "k" / "kv".
    Memory if stored as (P keys + C values + P cluster ids) ~ (P + C) / 2P of the full cache.
    """
    p = k.shape[1]
    if budget >= p:
        return full(k, v)
    sink, middle, recent, mb = _protected_split(p, budget, n_sink, n_recent)
    mid = middle.to(k.device)
    km, vm = k[:, mid].float(), v[:, mid].float()
    feats = {"v": vm, "k": km, "kv": torch.cat([km / km.norm(dim=-1).mean(), vm / vm.norm(dim=-1).mean()], -1)}[feature]
    assign, _ = batched_kmeans(feats, mb, n_iter=n_iter, init=init, metric=metric)
    imp = obs_attention(k, q_obs, scaling)
    w = imp[:, mid] + 1e-8 if (value_agg == "attn" and imp is not None) else None
    vbar, _ = scatter_mean(vm, assign, mb, weights=w)
    v_new = v.clone()
    v_new[:, mid] = _gather(vbar, assign).to(v.dtype)
    return CompressedKV(k, v_new, _zeros_bias(k))


@register("quant")
def quant(k, v, q_obs=None, budget=None, scaling=None, n_bit: int = 4, group_size: int = 32,
          quantize_values: bool = True, **_):
    """Uniform per-token-group KV quantization (the lab's pseudo_quantize_tensor).

    Ignores `budget`; equivalent memory ratio is ~ (n_bit + 32/group_size) / 16.
    """
    def pq(x):  # per-token groups of `group_size` channels (see quantize._pq_groups)
        return fake_quant(x, n_bit, group_size, axis="token")

    kq = pq(k).to(k.dtype)
    vq = pq(v).to(v.dtype) if quantize_values else v
    return CompressedKV(kq, vq, _zeros_bias(k))


@register("compose")
def compose(k, v, q_obs=None, budget=None, scaling=1.0,
            select: str = "none", keep_ratio: float = 1.0, select_kwargs: dict | None = None,
            n_sink: int = 4, n_recent_fp: int = 0,
            k_bits: int = 16, k_mode: str = "channel", k_group: int = 32,
            v_mode: str = "exact", v_bits: int = 4, v_group: int = 32,
            vq_codes: int = 64, vq_sub: int = 1, vq_iter: int = 10, vq_weighted: bool = False,
            vq_init: str = "uniform", cb_bits: int = 16, **_):
    """Composable approximation pipeline:  [select tokens] -> [quantize keys] -> [values].

    select:      "none" | "snapkv" | "streaming" | ... (any registered slot method) keeping
                 round(keep_ratio * P) tokens. Exact subset, no merging.
    n_sink, n_recent_fp: first / last tokens of the (selected) context stay fp16 (K and V).
                 n_recent_fp is KIVI's full-precision residual window.
    keys:        k_bits < 16 -> uniform fake-quant; k_mode "channel" (KIVI: groups of
                 k_group tokens per channel) or "token" (groups of k_group channels per token).
    values:      v_mode "exact" | "quant" (per-token, v_bits, groups of v_group channels)
                 | "vq" (per-sequence product VQ: vq_sub subspaces x vq_codes centroids,
                 optional attention-weighted k-means and cb_bits-bit centroids).
    Every kept token keeps its own (possibly quantized) key, so no logit bias is needed.
    Costs: kvcluster.costs.compose_costs.
    """
    p = k.shape[1]
    if select != "none" and keep_ratio < 1.0:
        sel = get_method(select)(k, v, q_obs, budget=max(1, round(keep_ratio * p)), scaling=scaling,
                                 n_sink=n_sink, **(select_kwargs or {}))
        k, v = sel.k, sel.v
    t = k.shape[1]
    e0 = min(n_sink, t)
    e1 = max(e0, t - n_recent_fp)
    mid = slice(e0, e1)
    k_new, v_new = k.clone(), v.clone()
    if e1 > e0:
        if k_bits < 16:
            k_new[:, mid] = fake_quant(k[:, mid], k_bits, k_group, axis=k_mode)
        if v_mode == "quant":
            v_new[:, mid] = fake_quant(v[:, mid], v_bits, v_group, axis="token")
        elif v_mode == "vq":
            w = None
            if vq_weighted:
                imp = obs_attention(k, q_obs, scaling)
                w = imp[:, mid] + 1e-8 if imp is not None else None
            v_new[:, mid], _ = product_vq(v[:, mid], vq_codes, vq_sub, n_iter=vq_iter, init=vq_init,
                                          weights=w, codebook_bits=cb_bits)
        elif v_mode != "exact":
            raise ValueError(f"unknown v_mode {v_mode!r}")
    return CompressedKV(k_new, v_new, _zeros_bias(k_new))
