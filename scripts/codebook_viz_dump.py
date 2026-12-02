"""Dump what the codebook figures need (GPU job, a few minutes):

    sbatch -J kvb-vizdump --time=0:45:00 slurm/run.sbatch python scripts/codebook_viz_dump.py

For a few layers, on 4,096 held-out C4 tokens:
  - raw: the unmodified model's [k_proj x; v_proj x] (what post-hoc VQ quantizes), plus post-hoc VQ codewords
  - for each bottleneck run: encoder outputs before rounding and the codebook, untrained and trained.
    Untrained = closed-form init recomputed the way kvb_train.py does it (C4 train shard 0, 32K tokens, seed 0 + layer).
    FSQ is stored as the bounded latent in level units (rounding to integers gives the code).
Writes $KV_POOL/viz/codebook_viz.pt.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb  # noqa: E402

LAYERS = [2, 14, 26]
N_POINTS = 4096
MODEL = "Qwen/Qwen3-0.6B-Base"
POOL = os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb")
RUNS = ["vq_r8_ds2_t1.5e+07_s0", "vq_r16_ds4_t1.5e+07_s0", "vq_r16_ds4_frozen_t1.5e+07_s0", "fsq_r8_t1.5e+07_s0"]
POSTHOC = "pq_r8_s0"


@torch.no_grad()
def latent(bn, x):
    """Encoder output before rounding. VQ: raw encoder output. FSQ: bounded value in level units."""
    u = bn.enc(x)
    if isinstance(bn.quant, kvb.FSQ):
        q = bn.quant
        u = torch.tanh(u + q.shift) * q.half - q.offset
    return u.half().cpu()


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.config.use_cache = False
    model.eval()
    attns = kvb._attn_layers(model)
    hidden = kvb.dims(model)["hidden"]

    # points: held-out C4 validation windows (the first eval windows)
    val = kvb.pack(tok, kvb.c4_texts("validation", 0), N_POINTS + 1024, 1024)[: N_POINTS // 1024]
    xs = kvb.collect_inputs(model, val, max_tokens=N_POINTS)
    # calibration, as in kvb_train.py for seed 0
    calib = kvb.collect_inputs(model, kvb.pack(tok, kvb.c4_texts("train", 0), 32768, 1024), max_tokens=32768)

    out = {"layers": LAYERS, "n_points": N_POINTS, "raw": {}, "runs": {}}
    for li in LAYERS:
        a = attns[li]
        x = xs[li].to(dev)
        with torch.no_grad():
            y = torch.cat([a.k_proj(x.to(a.k_proj.weight.dtype)), a.v_proj(x.to(a.v_proj.weight.dtype))], 1)
        out["raw"][li] = y.half().cpu()

    ck = torch.load(os.path.join(POOL, POSTHOC, "bottleneck.pt"), map_location="cpu", weights_only=False)
    out["posthoc"] = {"name": POSTHOC, "spec": ck["spec"],
                      "codebook": {li: ck["state"][li]["quant.codebook"].half() for li in LAYERS}}

    for run in RUNS:
        ck = torch.load(os.path.join(POOL, run, "bottleneck.pt"), map_location="cpu", weights_only=False)
        spec = ck["spec"]
        r = {"spec": spec, "untrained": {}, "trained": {}}
        for li in LAYERS:
            a = attns[li]
            x = xs[li].to(dev).float()
            n_k, n_v = a.k_proj.out_features, a.v_proj.out_features
            for which in ("untrained", "trained"):
                bn = kvb.KVBottleneck(hidden, n_k, n_v, kvb.make_quant(spec, ck.get("beta", 0.25))).to(dev).eval()
                if which == "untrained":
                    kvb.init_bottleneck(bn, calib[li], a.k_proj, a.v_proj, n_per_update=4 * 1024, seed=0 + li)
                else:
                    bn.load_state_dict(ck["state"][li])
                d = {"latent": latent(bn, x)}
                if isinstance(bn.quant, kvb.ProductVQ):
                    d["codebook"] = bn.quant.codebook.half().cpu()
                r[which][li] = d
                print(f"{run} layer {li} {which}: latent {tuple(d['latent'].shape)}", flush=True)
        out["runs"][run] = r

    # check: the run trained with its codebook kept at the k-means init stores that init. Codeword order is arbitrary, so compare by
    # how well each codebook quantizes our recomputed untrained latents; equal errors = equivalent codebooks.
    fr = out["runs"]["vq_r16_ds4_frozen_t1.5e+07_s0"]
    for li in LAYERS:
        u = fr["untrained"][li]["latent"].float()
        x = u.reshape(u.shape[0], -1, 4).transpose(0, 1)
        err = lambda cb: ((torch.cdist(x, cb.float()).min(-1).values ** 2).sum() / (x ** 2).sum()).item()
        print(f"check layer {li}: quantization error with recomputed init codebook "
              f"{err(fr['untrained'][li]['codebook']):.4f}, with saved init codebook "
              f"{err(fr['trained'][li]['codebook']):.4f}", flush=True)

    os.makedirs(os.path.join(os.path.dirname(POOL), "viz"), exist_ok=True)
    path = os.path.join(os.path.dirname(POOL), "viz", "codebook_viz.pt")
    torch.save(out, path)
    print("wrote", path, f"({os.path.getsize(path) / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
