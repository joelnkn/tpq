"""CPU smoke test of kvcluster.tasq on a tiny random Qwen3 (seconds; safe on a login node).

  python scripts/tasq_smoke.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import tasq  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(2)
cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)


def fresh():
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).float().eval()
    m.config.use_cache = False
    return m


# 1. closed-form causal diag(M) == brute force (make_tasq.py's own check)
m = fresh()
T = 24
cos, sin = m.model.rotary_emb(torch.zeros(1, T, 64), torch.arange(T).unsqueeze(0))
q = torch.randn(4, T, 16)
q = q * cos[0] + tasq._rotate_half(q) * sin[0]
a, b = tasq.causal_diag_m(q, cos[0], sin[0], 2), tasq.causal_diag_m_reference(q, cos[0], sin[0], 2)
assert (a - b).abs().max() / b.abs().max() < 1e-10, (a - b).abs().max()

# 2. bit accounting at Qwen3-0.6B shape (8 KV heads x 128)
for g, bits, ratio in [(8, 8, 15.875), (8, 10, 12.72), (4, 8, 7.969), (16, 8, 31.51)]:
    r = tasq.bits_per_element(g, bits, 8, 128)["ratio"]
    assert abs(r - ratio) < 0.01, (g, bits, r)

# 3. calibrate, install: lossy at a small codebook, near-lossless when entries >= calibration points
ids = torch.randint(0, 512, (4, 32))
with torch.no_grad():
    ref = m(ids).logits
for bits, lossless in [(2, False), (8, True)]:          # 4*32 = 128 points per problem < 256 entries
    m = fresh()
    st = tasq.calibrate(m, ids, g=4, bits=bits, iters=10, layer_block=1, verbose=False)
    assert all(p.requires_grad for p in m.parameters()), "calibrate must restore requires_grad"
    assert st["perm"].shape == (2, 2, 16) and st["k_cb"].shape == (2, 2 * 16 // 4, 1 << bits, 4)
    for li in range(2):
        for h in range(2):
            pr = st["perm"][li, h].view(-1, 4)
            assert all(((j + 8) in set(g_.tolist())) for g_ in pr for j in g_.tolist() if j < 8), "RoPE pair split"
    undo = tasq.install(m, st)
    with torch.no_grad():
        out = m(ids).logits
    err = ((out - ref).norm() / ref.norm()).item()
    assert torch.isfinite(out).all()
    assert (err < 2e-2) if lossless else (err > 1e-3), (bits, err)

    # cached incremental decoding == full forward (each new token is quantized as it is appended)
    m.config.use_cache = True
    with torch.no_grad():
        full = m(ids[:1, :24]).logits
        o = m(ids[:1, :16], use_cache=True)
        pkv, steps = o.past_key_values, [o.logits[:, -1]]
        for t in range(16, 24):
            o = m(ids[:1, t:t + 1], past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            steps.append(o.logits[:, -1])
    assert torch.allclose(torch.stack(steps[:-1], 1), full[:, 15:23], atol=1e-4)
    m.config.use_cache = False
    undo()
    with torch.no_grad():
        assert torch.allclose(m(ids).logits, ref, atol=1e-5), "uninstall did not restore the model"
    print(f"bits={bits}: logits rel err {err:.4f}")

print("tasq smoke OK")
