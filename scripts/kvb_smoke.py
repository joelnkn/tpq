"""CPU smoke test of kvcluster.kvb on a tiny random Qwen3 (seconds; safe on a login node).

  python scripts/kvb_smoke.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb  # noqa: E402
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


ids = torch.randint(0, 512, (8, 64))
ref = fresh()
with torch.no_grad():
    ref_logits = ref(ids[:2]).logits
assert kvb.fp16_bytes(ref) == 128

for quant, ratio, ds in [("fsq", 8, 2), ("vq", 8, 2), ("vq", 4, 4), ("pq", 8, 2)]:  # vq r4: G'=128 > hidden=64
    model = fresh()
    spec = kvb.make_spec(model, quant, ratio, ds=ds)
    assert spec["bits"] == 1024 // ratio, spec
    calib = kvb.collect_inputs(model, ids, max_tokens=512)
    bns, errs = kvb.install(model, spec, calib, n_per_update=128, verbose=False)
    assert len(bns) == 2 and all(0 <= e < 1.5 for e in errs), errs

    with torch.no_grad():
        with kvb.bypass():
            assert torch.allclose(model(ids[:2]).logits, ref_logits, atol=1e-5), "bypass != original"
        comp = model(ids[:2]).logits
    assert not torch.allclose(comp, ref_logits, atol=1e-3), "bottleneck has no effect?"

    # cached incremental decoding == full forward (the cache holds decoded k/v of the codes)
    model.config.use_cache = True
    with torch.no_grad():
        full = model(ids[:1, :24]).logits
        out = model(ids[:1, :16], use_cache=True)
        pkv, steps = out.past_key_values, [out.logits[:, -1]]
        for t in range(16, 24):
            out = model(ids[:1, t:t + 1], past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            steps.append(out.logits[:, -1])
    model.config.use_cache = False
    inc = torch.stack(steps[:-1], 1)
    assert torch.allclose(inc, full[:, 15:23], atol=1e-4), (inc - full[:, 15:23]).abs().max()

    if quant == "pq":  # post-hoc: without the quantizer, the bottleneck is exactly the original k/v
        attn = model.model.layers[0].self_attn
        x = calib[0][:32]
        with torch.no_grad():
            ident = bns[0].dec(bns[0].enc(x))
            ref_kv = torch.cat([attn.k_proj.orig(x), attn.v_proj.orig(x)], -1)
        assert torch.allclose(ident, ref_kv, atol=1e-5), "pq encoder/decoder != original k/v projections"
    before = [bn.enc.weight.clone() for bn in bns]
    cb_before = bns[0].quant.codebook.clone() if quant == "vq" else None
    if quant != "pq":
        log = kvb.train(model, ids, bns, micro_bs=2, accum=2, lr=1e-3, log_every=1)
        assert len(log) == 2
        assert any(not torch.equal(b, bn.enc.weight) for b, bn in zip(before, bns)), "encoder did not train"
    if quant == "vq":
        assert not torch.equal(cb_before, bns[0].quant.codebook), "codebook did not update"
        assert log[-1]["aux"] > 0

    # save -> load into a fresh model gives identical outputs
    st = kvb.bottleneck_state(bns)
    m2 = fresh()
    bns2, _ = kvb.install(m2, spec, calib=None, verbose=False)
    kvb.load_state(bns2, st)
    with torch.no_grad():
        assert torch.allclose(model(ids[:2]).logits, m2(ids[:2]).logits, atol=1e-5), "reload mismatch"

    ev = kvb.window_nll(model, ids[:2], head_chunk=16)
    print(f"ok  {quant} r{ratio} ds{ds}: G={spec['G']} bits={spec['bits']} init_err={sum(errs) / 2:.3f} "
          f"nll={sum(ev[0]) / sum(ev[1]):.3f}")

print("smoke test passed")
