"""Analytic cost model of the compressed context cache, per decode step.

Counts are per layer and per KV head, for ONE decode query step against a context
of P tokens (continuation tokens are ignored: they are the same for every method).

    D   head dim            g   query heads per KV head (GQA group size)
    d   model width          C   kept slots (eviction / clustering) or value groups
    b   bits per element of an uncompressed cache entry (16 for fp16/bf16)

method                 stored & read per step (bits)                  MACs per step
---------------------  ---------------------------------------------  -----------------------------
full                   2PDb                                            g(2PD + Dd)
slot methods (C)       2CDb (+ Cb log-count bias if clustered)         g(2CD + Dd)
value_cluster          PDb + CDb + P*ceil(log2 C)                      g(PD + P + CD + Dd)
value_cluster +pre     PDb + P*ceil(log2 C) + gCdb   (U = vbar W_O)    g(PD + P + Cd)
quant (n bits, grp G)  2PD*n + 2P(D/G)*2b   (scale + zero per group)   g(2PD + Dd)

* "MACs" includes the per-head share of the output projection W_O (Dd per query head)
  because the precomputed variant folds it away. The group sum in value_cluster
  (sum the attention probabilities of each value group) is counted as P adds.
* "+pre" is the precompute trick: o W_O = sum_c A_c (vbar_c W_O); the table
  U_c = vbar_c W_O (d floats per group and query head) replaces both the values
  and the W_O matmul. It saves MACs when C < D, and saves memory only when
  P*D >> g*C*d, i.e. for long contexts. With a GLOBAL value codebook (shared across
  sequences) U is computed offline and shared by the batch, so its bytes drop out
  (shared_codebook=True).
* Decode is memory-bound, so `read` is the number that predicts speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SLOT_METHODS = {"streaming", "random", "snapkv", "pool", "kmeans"}
CLUSTERED_SLOT_METHODS = {"pool", "kmeans"}


@dataclass
class Costs:
    bits_stored: float
    bits_read: float
    macs: float

    def ratio_to(self, ref: "Costs") -> dict:
        return {"mem_ratio": self.bits_stored / ref.bits_stored,
                "read_ratio": self.bits_read / ref.bits_read,
                "macs_ratio": self.macs / ref.macs}


def _idx_bits(c: int) -> int:
    return max(1, math.ceil(math.log2(max(c, 2))))


def kv_costs(method: str, p: int, d_head: int, g: int, d_model: int, c: int | None = None,
             bits: int = 16, precompute: bool = False, shared_codebook: bool = False,
             n_bit: int = 4, group_size: int = 32) -> Costs:
    """Per-(layer, kv head) cost of one decode step. See module docstring."""
    D, b = d_head, bits
    wo = d_head * d_model  # per query head
    if method == "full" or (c is not None and c >= p and method in SLOT_METHODS):
        return Costs(2 * p * D * b, 2 * p * D * b, g * (2 * p * D + wo))
    if method in SLOT_METHODS:
        st = 2 * c * D * b + (c * b if method in CLUSTERED_SLOT_METHODS else 0)
        return Costs(st, st, g * (2 * c * D + wo))
    if method == "value_cluster":
        idx = p * _idx_bits(c)
        if precompute:
            table = 0 if shared_codebook else g * c * d_model * b
            st = p * D * b + idx + table
            return Costs(st, st, g * (p * D + p + c * d_model))
        st = p * D * b + idx + (0 if shared_codebook else c * D * b)
        return Costs(st, st, g * (p * D + p + c * D + wo))
    if method == "quant":
        gs = group_size if group_size > 0 else D
        st = 2 * p * D * n_bit + 2 * p * (D / gs) * 2 * b
        return Costs(st, st, g * (2 * p * D + wo))
    raise ValueError(f"no cost model for method {method!r}")


def cost_ratios(method: str, p: int, d_head: int, g: int, d_model: int, c: int | None = None,
                **kw) -> dict:
    """Ratios vs. the full fp16 cache: mem_ratio, read_ratio, macs_ratio (+ _pre for value_cluster)."""
    ref = kv_costs("full", p, d_head, g, d_model)
    if method == "compose":
        cst, per_elem = compose_costs(p, d_head, g, d_model, **kw)
        return {**cst.ratio_to(ref), **per_elem}
    kw = {k: v for k, v in kw.items() if k in ("n_bit", "group_size", "bits")}
    out = kv_costs(method, p, d_head, g, d_model, c, **kw).ratio_to(ref)
    if method == "value_cluster":
        pre = kv_costs(method, p, d_head, g, d_model, c, precompute=True).ratio_to(ref)
        out.update({f"{k}_pre": v for k, v in pre.items()})
    return out


def model_dims(model) -> dict:
    c = getattr(model.config, "text_config", model.config)
    hq = c.num_attention_heads
    hkv = getattr(c, "num_key_value_heads", None) or hq
    d_head = getattr(c, "head_dim", None) or c.hidden_size // hq
    return {"d_head": d_head, "g": hq // hkv, "d_model": c.hidden_size,
            "n_layers": c.num_hidden_layers, "n_kv_heads": hkv}


def precompute_table(model, p_values=(1024, 4096, 32768), c_values=(8, 16, 32, 64, 128)):
    """DataFrame of value_cluster cost ratios (with / without the W_O precompute) for a model."""
    import pandas as pd
    dims = model_dims(model)
    rows = []
    for p in p_values:
        for c in c_values:
            r = cost_ratios("value_cluster", p, dims["d_head"], dims["g"], dims["d_model"], c)
            shared = kv_costs("value_cluster", p, dims["d_head"], dims["g"], dims["d_model"], c,
                              precompute=True, shared_codebook=True).ratio_to(
                kv_costs("full", p, dims["d_head"], dims["g"], dims["d_model"]))
            rows.append({"P": p, "C": c, **r, **{f"{k}_pre_shared": v for k, v in shared.items()}})
    return pd.DataFrame(rows)


def compose_costs(p: int, d_head: int, g: int, d_model: int, bits: int = 16,
                  select: str = "none", keep_ratio: float = 1.0, n_sink: int = 4, n_recent_fp: int = 0,
                  k_bits: int = 16, k_mode: str = "channel", k_group: int = 32,
                  v_mode: str = "exact", v_bits: int = 4, v_group: int = 32,
                  vq_codes: int = 64, vq_sub: int = 1, cb_bits: int = 16, **_) -> tuple[Costs, dict]:
    """Costs of the `compose` method (per layer, per kv head, per decode step).

    Scale/zero overhead: 2 fp16 numbers per quantization group (and per quantized centroid).
    Returns (Costs, {"k_bits_per_elem", "v_bits_per_elem"}) with bits per element averaged
    over the ORIGINAL P*D context elements (so selection shows up as a saving too).
    """
    D, b = d_head, bits
    t = p if (select == "none" or keep_ratio >= 1.0) else max(1, round(keep_ratio * p))
    e = min(n_sink, t) + max(0, min(n_recent_fp, t - min(n_sink, t)))  # exact fp16 tokens
    q = t - e
    # keys
    kb = e * D * b
    if k_bits >= 16:
        kb += q * D * b
    elif k_mode == "channel":
        kb += q * D * k_bits + math.ceil(q / max(1, min(k_group, max(q, 1)))) * D * 2 * b
    else:
        kb += q * D * k_bits + q * math.ceil(D / max(1, min(k_group, D))) * 2 * b
    # values
    vb = e * D * b
    v_macs = t * D
    if v_mode == "exact":
        vb += q * D * b
    elif v_mode == "quant":
        vb += q * D * v_bits + q * math.ceil(D / max(1, min(v_group, D))) * 2 * b
    elif v_mode == "vq":
        c = min(vq_codes, max(q, 1))
        cb_overhead = (vq_sub * c * 2 * b) if cb_bits < 16 else 0
        vb += q * vq_sub * _idx_bits(c) + c * D * cb_bits + cb_overhead
        v_macs = e * D + vq_sub * q + c * D   # group-sum probabilities, then C x D per subspace total
    else:
        raise ValueError(v_mode)
    st = kb + vb
    macs = g * (t * D + v_macs + D * d_model)
    return Costs(st, st, macs), {"k_bits_per_elem": kb / (p * D), "v_bits_per_elem": vb / (p * D)}
