"""Named config sets shared by the notebooks and the local sweep configs."""
from __future__ import annotations


def scaling_configs(n_sink: int = 4) -> dict:
    """Focused head-to-head for scaling runs: KIVI-style scalar vs clustered (VQ) values.

    Every config keeps one key per token with KIVI keys (per-channel, fp16 recent 32 tokens)
    at 2 or 4 bits; only the VALUE treatment differs. Larger codebooks (C=256) are included
    because the per-sequence codebook cost (C * cb_bits / P bits per element) shrinks as the
    context P grows.
    """
    s = {"method": "compose", "n_sink": n_sink}
    k2 = {**s, "k_bits": 2, "k_mode": "channel", "n_recent_fp": 32}
    k4 = {**s, "k_bits": 4, "k_mode": "channel", "n_recent_fp": 32}
    return {
        "KIVI-2 (K2 + V2)":   {**k2, "v_mode": "quant", "v_bits": 2},
        "K2 + V4":            {**k2, "v_mode": "quant", "v_bits": 4},
        "K4 + V2":            {**k4, "v_mode": "quant", "v_bits": 2},
        "K2 + V VQ":          {**k2, "v_mode": "vq", "cb_bits": 4,
                               "grid": {"vq_sub": [4, 8], "vq_codes": [64, 256]}},
        "K2 + V VQ cb16":     {**k2, "v_mode": "vq", "vq_sub": 8, "vq_codes": 64},
        "K4 + V VQ":          {**k4, "v_mode": "vq", "cb_bits": 4, "vq_sub": 4,
                               "grid": {"vq_codes": [64, 256]}},
    }
