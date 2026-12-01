"""A drop-in HF attention function that simulates a compressed KV cache.

How the simulation works
------------------------
Each eval sequence is [context (P tokens) | continuation (S tokens)] and is run
in ONE forward pass. Inside every attention layer:

  * context queries attend exactly, with a causal mask (this is the prefill), and
  * continuation queries attend to  compress(context K/V)  +  exact causal
    continuation K/V.

This is exactly what you'd get from "prefill the context -> compress the
cache -> decode the continuation with teacher forcing (continuation tokens
appended uncompressed)", but it needs no cache surgery or position-id
bookkeeping, so it works with any HF model that uses the AttentionInterface
(Llama, Qwen2/3, Mistral, Gemma*, OPT in recent versions, ...). Keys reach us
post-RoPE, which is also what a real cache stores.

Assumptions: batch has no padding; dropout ignored; logit softcapping
(Gemma-2) and sliding-window layers are not modelled.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .compress import get_method

ATTN_NAME = "kvcluster"


@dataclass
class CompressionConfig:
    method: str = "full"
    prefix_len: int = 0               # P: number of context tokens whose KV gets compressed
    ratio: float | None = None        # budget = round(ratio * P) slots per head ...
    budget: int | None = None         # ... or an absolute budget
    obs_window: int = 32              # last context queries handed to the method as q_obs
    layers: set[int] | None = None    # layers to compress (None = all)
    record_error: bool = False        # also compute exact attention & log relative output error
    upcast: bool = True               # do the compressed-attention softmax in fp32
    method_kwargs: dict[str, Any] = field(default_factory=dict)

    def budget_for(self, p: int) -> int:
        if self.budget is not None:
            return int(self.budget)
        if self.ratio is not None:
            return max(1, int(round(self.ratio * p)))
        return p


@dataclass
class Stats:
    """Filled during a forward pass under `compression(...)`."""
    slots: list[tuple[int, int, int]] = field(default_factory=list)       # (layer, n_slots, P)
    attn_err: list[tuple[int, float]] = field(default_factory=list)       # (layer, rel L2 err of attn output)
    captured: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)

    def reset(self):
        self.slots.clear(); self.attn_err.clear(); self.captured.clear()


class _State:
    cfg: CompressionConfig | None = None
    stats: Stats = Stats()
    capture_layers: set[int] | None = None
    layer: int | None = None          # layer currently being compressed (for per-layer methods)


STATE = _State()


# --------------------------------------------------------------------------- core

def _rep(x: torch.Tensor, g: int) -> torch.Tensor:
    return x if g == 1 else x.repeat_interleave(g, dim=1)


def _sdpa(q, k, v, scale, mask=None, is_causal=False):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale)


def kvcluster_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """HF AttentionInterface signature. query (B,Hq,Tq,D), key/value (B,Hkv,Tk,D).

    Returns (attn_output (B,Tq,Hq,D), None).
    """
    b, hq, tq, d = query.shape
    hkv, tk = key.shape[1], key.shape[2]
    g = hq // hkv
    scale = scaling if scaling is not None else d ** -0.5
    layer = getattr(module, "layer_idx", None)
    cfg = STATE.cfg

    if STATE.capture_layers is not None and layer in STATE.capture_layers:
        STATE.stats.captured[layer] = {"q": query.detach(), "k": key.detach(), "v": value.detach(), "scaling": scale}

    p = cfg.prefix_len if cfg is not None else 0
    use_compression = (
        cfg is not None and tq == tk and 0 < p < tq
        and (cfg.layers is None or layer in cfg.layers)
    )

    if not use_compression:
        # plain attention (also covers cached generation where tq != tk)
        if tq == tk:
            out = _sdpa(query, _rep(key, g), _rep(value, g), scale, is_causal=tq > 1)
        else:
            mask = attention_mask
            if mask is not None and mask.dtype != torch.bool:
                mask = mask[..., :tk].to(query.dtype)
            elif mask is not None:
                mask = mask[..., :tk]
            out = _sdpa(query, _rep(key, g), _rep(value, g), scale, mask=mask)
        return out.transpose(1, 2).contiguous(), None

    # ---- prefill part: exact causal attention over the context
    kp, vp = key[:, :, :p], value[:, :, :p]
    out_pre = _sdpa(query[:, :, :p], _rep(kp, g), _rep(vp, g), scale, is_causal=True)

    # ---- compress context KV, per (batch, kv_head)
    w = min(cfg.obs_window, p)
    q_obs = query[:, :, p - w:p]                                    # (B,Hq,w,D)
    q_obs = q_obs.reshape(b, hkv, g * w, d).reshape(b * hkv, g * w, d) if w > 0 else None
    method = get_method(cfg.method)
    STATE.layer = layer
    comp = method(
        kp.reshape(b * hkv, p, d), vp.reshape(b * hkv, p, d), q_obs,
        budget=cfg.budget_for(p), scaling=scale, **cfg.method_kwargs,
    )
    c = comp.n_slots
    kc = comp.k.reshape(b, hkv, c, d).to(key.dtype)
    vc = comp.v.reshape(b, hkv, c, d).to(value.dtype)
    bias = comp.bias.reshape(b, hkv, 1, c)
    STATE.stats.slots.append((layer, c, p))

    # ---- continuation queries: [compressed context | exact causal continuation]
    s = tq - p
    qs = query[:, :, p:]
    k_all = torch.cat([kc, key[:, :, p:]], 2)
    v_suf = value[:, :, p:]
    if comp.encode_v is not None:  # decode-time tokens are stored compressed too
        v_suf = comp.encode_v(v_suf.reshape(b * hkv, tq - p, d)).reshape(b, hkv, tq - p, d).to(value.dtype)
    v_all = torch.cat([vc, v_suf], 2)
    dtype = torch.float32 if cfg.upcast else query.dtype
    causal = torch.full((s, s), float("-inf"), device=query.device).triu(1)
    mask = torch.cat([bias.float().expand(b, hkv, s, c), causal.expand(b, hkv, s, s)], -1)
    mask = _rep(mask, g).to(dtype)
    out_suf = _sdpa(qs.to(dtype), _rep(k_all, g).to(dtype), _rep(v_all, g).to(dtype), scale, mask=mask).to(query.dtype)

    if cfg.record_error:
        exact = _sdpa(query, _rep(key, g), _rep(value, g), scale, is_causal=True)[:, :, p:]
        err = ((out_suf.float() - exact.float()).norm() / exact.float().norm().clamp_min(1e-12)).item()
        STATE.stats.attn_err.append((layer, err))

    out = torch.cat([out_pre, out_suf], 2)
    return out.transpose(1, 2).contiguous(), None


# --------------------------------------------------------------------------- install / context

def register_attention():
    """Register `kvcluster` with transformers' attention (and mask) interfaces."""
    from transformers import AttentionInterface
    AttentionInterface.register(ATTN_NAME, kvcluster_attention)
    try:  # transformers >= 4.53 builds masks per attention implementation
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)
    except ImportError:
        pass


def install(model):
    """Switch an already-loaded model to the kvcluster attention function."""
    register_attention()
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(ATTN_NAME)
            return model
        except Exception:
            pass
    cfgs = [model.config] + [getattr(model.config, a) for a in ("text_config",) if hasattr(model.config, a)]
    for c in cfgs:
        c._attn_implementation = ATTN_NAME
    return model


@contextlib.contextmanager
def compression(method: str = "kmeans", prefix_len: int = 0, ratio: float | None = None,
                budget: int | None = None, obs_window: int = 32, layers=None,
                record_error: bool = False, upcast: bool = True, **method_kwargs):
    """Within this block, forward passes simulate a compressed context KV cache.

    >>> with compression("kmeans", prefix_len=1024, ratio=0.1, n_sink=4) as stats:
    ...     logits = model(ids).logits
    """
    cfg = CompressionConfig(method=method, prefix_len=prefix_len, ratio=ratio, budget=budget,
                            obs_window=obs_window, layers=set(layers) if layers is not None else None,
                            record_error=record_error, upcast=upcast, method_kwargs=method_kwargs)
    prev = STATE.cfg
    STATE.cfg = cfg
    STATE.stats = Stats()
    try:
        yield STATE.stats
    finally:
        STATE.cfg = prev


@torch.no_grad()
def capture_qkv(model, input_ids: torch.Tensor, layers) -> dict[int, dict[str, torch.Tensor]]:
    """Run an exact forward pass and return post-RoPE q/k/v of the given layers.

    Each entry: {"q": (B,Hq,T,D), "k": (B,Hkv,T,D), "v": (B,Hkv,T,D), "scaling": float}.
    Useful for iterating on compression methods offline (see analysis.attention_error).
    """
    prev_cfg, prev_cap = STATE.cfg, STATE.capture_layers
    STATE.cfg, STATE.capture_layers = None, set(layers)
    STATE.stats = Stats()
    try:
        model(input_ids.to(model.device), use_cache=False)
        return {l: {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in d.items()}
                for l, d in STATE.stats.captured.items()}
    finally:
        STATE.cfg, STATE.capture_layers = prev_cfg, prev_cap
