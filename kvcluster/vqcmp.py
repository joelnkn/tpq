"""Per-sequence vs shared (global) value codebooks for product-VQ value caches. No training.

Question: at equal bits, does fitting the value codebook to each sequence at prefill beat one
codebook per (layer, kv head) learned offline on calibration text (the CQ / VecInfer setup)?

Method "vq_cb" (simulator, see attention.py):
  * context values (after n_sink fp16 tokens) -> product VQ: n_sub chunks x C entries;
    codebook = k-means on THIS sequence's context values (codebooks=None) or the given global one
  * continuation (decode-time) values are assigned to the same codebook (encode_v), so the
    decode story is tested: a per-sequence codebook is frozen after prefill.
  * keys stay fp16.

Bits per value element (D channels):
  index:          n_sub * log2(C) / D
  per-seq table:  16 * C / P      (C entries x D dims x fp16, amortised over the P context tokens)
  global table:   0 per sequence  (shared by every sequence; counted once in the weights)
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .attention import STATE, compression
from .compress import CompressedKV, _zeros_bias, register
from .kmeans import batched_kmeans, scatter_mean


def _split(x, n_sub):            # (N, T, D) -> (N*n_sub, T, D/n_sub)
    n, t, d = x.shape
    return x.float().reshape(n, t, n_sub, d // n_sub).permute(0, 2, 1, 3).reshape(n * n_sub, t, d // n_sub)


def _merge(x, n, n_sub):         # inverse of _split
    m, t, ds = x.shape
    return x.reshape(n, n_sub, t, ds).permute(0, 2, 1, 3).reshape(n, t, n_sub * ds)


def _quantize(x, cb, n_sub):     # x (N,T,D), cb (N*n_sub, C, ds) -> nearest-entry reconstruction
    xs = _split(x, n_sub)
    d2 = (xs * xs).sum(-1, keepdim=True) - 2 * xs @ cb.transpose(1, 2) + (cb * cb).sum(-1).unsqueeze(1)
    a = d2.argmin(-1)
    xh = torch.gather(cb, 1, a.unsqueeze(-1).expand(-1, -1, cb.shape[-1]))
    return _merge(xh, x.shape[0], n_sub).to(x.dtype)


TIMING = {"kmeans_s": 0.0}


@register("vq_cb")
def vq_cb(k, v, q_obs=None, budget=None, scaling=1.0, codebooks=None, vq_codes=256, vq_sub=8,
          vq_iter=10, n_sink=4, **_):
    n, p, d = v.shape
    e0 = min(n_sink, p)
    if codebooks is None:
        sync = torch.mps.synchronize if v.device.type == "mps" else (
            torch.cuda.synchronize if v.device.type == "cuda" else (lambda: None))
        sync(); t0 = time.perf_counter()
        xs = _split(v[:, e0:], vq_sub)
        c = min(vq_codes, xs.shape[1])
        assign, _ = batched_kmeans(xs, c, n_iter=vq_iter, init="uniform")
        cb, _ = scatter_mean(xs, assign, c)
        sync(); TIMING["kmeans_s"] += time.perf_counter() - t0
    else:
        cb = codebooks[STATE.layer].to(v.device)
    v_new = v.clone()
    v_new[:, e0:] = _quantize(v[:, e0:], cb, vq_sub)
    return CompressedKV(k, v_new, _zeros_bias(k), encode_v=lambda x: _quantize(x, cb, vq_sub))


@torch.no_grad()
def global_codebooks(calib: dict, n_kv: int, d: int, vq_codes=256, vq_sub=8, n_iter=20, seed=0):
    """calib {layer: (N, n_kv*d)} v_proj outputs -> {layer: (n_kv*vq_sub, C, d/vq_sub)} on CPU."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for li, x in calib.items():
        x = x.float().reshape(-1, n_kv, d).transpose(0, 1).contiguous()     # (n_kv, N, d)
        x = x[:, torch.randperm(x.shape[1], generator=g)]
        xs = _split(x, vq_sub)
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        cbs = []
        for j in range(0, xs.shape[0], 8):   # 8 point sets at a time bounds the (sets, N, C) buffers
            xj = xs[j:j + 8].to(dev)
            assign, _ = batched_kmeans(xj, vq_codes, n_iter=n_iter, init="uniform")  # shuffled -> random init
            cbs.append(scatter_mean(xj, assign, vq_codes)[0].cpu())
        out[li] = torch.cat(cbs)
    return out


def bits_per_elem(kind, ctx, d, vq_codes, vq_sub):
    idx = vq_sub * math.log2(vq_codes) / d
    table = 16 * vq_codes / ctx if kind == "per-seq" else 0.0
    return idx, table


@torch.no_grad()
def window_nll(model, windows, ctx_len, method="full", **kw):
    """Per-window mean NLL of the continuation tokens (positions ctx_len+1 ..)."""
    out = []
    for w in windows:
        ids = w.to(model.device)
        s = ids.shape[1] - ctx_len
        with compression(method, prefix_len=ctx_len, **kw):
            logits = model(ids, use_cache=False, logits_to_keep=s).logits
        logits = logits[:, :-1].float()
        out.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, ctx_len + 1:].reshape(-1)).item())
    return out
