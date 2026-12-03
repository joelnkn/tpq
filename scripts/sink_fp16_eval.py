"""F9 (PLAN.md): keep the attention-sink token (position 0) in fp16, everything else through the
bottleneck. Eval-time only: no retraining. GPU job, ~15 min.

    sbatch -J kvb-sink --time=0:45:00 slurm/run.sbatch python scripts/sink_fp16_eval.py

For each method, evaluates the standard C4 / wikitext / PG-19 sets twice in the same job, without
and with the fp16 sink, and writes results/kvb/sink_fp16.json with per-window values and paired
bootstrap CIs on C4 BPB. Position 0 of every eval window is the sink (F8: it receives ~50% of
attention). Cost of the fp16 sink: one token per sequence, e.g. 16x -> 15.8x at 1024 tokens.
Not for RULER as is: there the batch is left-padded, so the first real token is not at index 0.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B-Base"
POOL = os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb")
T15 = "t1.5e+07_s0"
METHODS = {  # name -> (kind, run)
    "fsq_r8": ("ckpt", f"fsq_r8_{T15}"),
    "fsq_r16": ("ckpt", f"fsq_r16_{T15}"),
    "fsq_r32": ("ckpt", f"fsq_r32_{T15}"),
    "fsq_r16_init": ("init", f"fsq_r16_{T15}"),
    "vq_r16": ("ckpt", f"vq_r16_ds4_{T15}"),
    "vq_r16_init": ("init", f"vq_r16_ds4_{T15}"),
}
SINK = [False]


def keep_sink(mod, args, out):
    """Forward hook on kvb._Proj: replace position 0 with the original projection.
    Only on multi-token forwards (full windows start at position 0; no cache, no padding here)."""
    x = args[0]
    if not SINK[0] or x.shape[1] < 2:
        return out
    out = out.clone()
    out[:, 0] = mod.orig(x[:, :1])[:, 0]
    return out


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    evalsets = kvb.make_evalsets(tok, ["c4", "wikitext", "pg19"])
    calib = None
    res = {"meta": {"model": MODEL, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, "methods": {}}
    for name, (kind, run) in METHODS.items():
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        model.config.use_cache = False
        model.eval()
        ck = torch.load(os.path.join(POOL, run, "bottleneck.pt"), map_location="cpu", weights_only=False)
        if kind == "init":
            if calib is None:
                calib = kvb.collect_inputs(model, kvb.pack(tok, kvb.c4_texts("train", 0), 32768 + 1024, 1024),
                                           max_tokens=32768)
            bns, _ = kvb.install(model, ck["spec"], calib, n_per_update=4 * 1024, beta=ck.get("beta", 0.25),
                                 seed=0, verbose=False)
        else:
            bns, _ = kvb.install(model, ck["spec"], calib=None, beta=ck.get("beta", 0.25), verbose=False)
            kvb.load_state(bns, ck["state"])
        for bn in bns:
            bn.eval()
        hooks = [m.register_forward_hook(keep_sink) for m in model.modules() if isinstance(m, kvb._Proj)]
        r = {"spec": ck["spec"]}
        with torch.no_grad():
            for sink in (False, True):
                SINK[0] = sink
                print(f"[sink] {name} sink_fp16={sink}", flush=True)
                r["sink" if sink else "base"] = kvb.evaluate(model, evalsets)
        for h in hooks:
            h.remove()
        a, b = r["sink"]["c4"]["win_bpb"], r["base"]["c4"]["win_bpb"]
        r["c4_bpb_delta"] = kvb.paired_ci(a, b)
        res["methods"][name] = r
        print(f"[sink] {name}: C4 BPB {r['base']['c4']['bpb']:.4f} -> {r['sink']['c4']['bpb']:.4f} "
              f"delta {r['c4_bpb_delta']}", flush=True)
        del model, bns
        torch.cuda.empty_cache()
    res["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = os.path.join(os.path.dirname(__file__), "..", "results", "kvb", "sink_fp16.json")
    with open(path, "w") as f:
        json.dump(res, f)
    print(f"[sink] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
