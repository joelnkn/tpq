"""Does decoding from the code cache change quality? Teacher-forced loss on the tail of each eval window, three ways.

  python scripts/kvb_stream_quality.py --ckpt $KV_POOL/kvb/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt
  python scripts/kvb_stream_quality.py --tasq $KV_POOL/kvb/tasq_g8b8_s0_repro/tasq.pt

The eval windows are the ones every run uses (kvb.make_evalsets: C4, WikiText-2, PG-19). For each window the
loss is summed over its last `tail` tokens only, because a cache is only read after a prompt:

  ref     reference bottleneck (fp32 multiplies, reference search), one full forward pass
  fast    kernel coding path (kvb_fast: fused search, bf16 multiplies), one full forward pass
  stream  kernel coding path; the first T - tail tokens are a prompt pass into a code cache (kvb_real, pool
          mode), then the tail is fed one token at a time: scores straight from the codes, values pooled as
          latents and decoded once. Nothing dense is cached.

fast - ref is the cost of the kernels, stream - fast the cost of streamed attention (rounding only, in theory).
Paired 95% bootstrap intervals over windows. Writes <res-dir>/stream_quality_<name>.json.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb, kvb_fast, kvb_real, tasq  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--ckpt")
p.add_argument("--tasq")
p.add_argument("--sets", default="c4,wikitext,pg19")
p.add_argument("--batch", type=int, default=32, help="windows per batch for the 1,024-token sets")
p.add_argument("--pg19-batch", type=int, default=16)
p.add_argument("--pg19-tail", type=int, default=2048)
p.add_argument("--n-c4", type=int, default=128)
p.add_argument("--n-wiki", type=int, default=64)
p.add_argument("--n-pg19", type=int, default=16)
p.add_argument("--tune-file", action="append", default=[])
p.add_argument("--name")
p.add_argument("--res-dir", default=os.path.join(os.path.dirname(__file__), "..", "results", "kvb_struct"))
p.add_argument("--force", action="store_true")
a = p.parse_args()
assert bool(a.ckpt) != bool(a.tasq), "exactly one of --ckpt, --tasq"
name = a.name or os.path.basename(os.path.dirname(a.ckpt or a.tasq))
os.makedirs(a.res_dir, exist_ok=True)
res_path = os.path.join(a.res_dir, f"stream_quality_{name}.json")
if os.path.exists(res_path) and not a.force:
    print(f"{res_path} exists; skipping (use --force)")
    sys.exit(0)
for t in a.tune_file:
    kvb_real.apply_tune(t)
print("tuning:", kvb_real.CHUNK_STREAM, kvb_real.TUNE, flush=True)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

dev = "cuda"
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
if a.ckpt:
    ck = torch.load(a.ckpt, map_location="cpu")
    assert ck["model"] == a.model, (ck["model"], a.model)
    spec = ck["spec"]
    bns, _ = kvb.install(model, spec, calib=None, beta=ck.get("beta", 0.25), verbose=False)
    kvb.load_state(bns, ck["state"])
    for bn in bns:
        bn.eval()
        bn.quant.track_usage = False
else:
    st = torch.load(a.tasq, map_location="cpu")
    assert st["model"] == a.model, (st["model"], a.model)
    spec = {"quant": "tasq", "g": st["g"], "bits": st["bits"], "ratio": st["ratio"]}
    tasq.install(model, st)
evalsets = kvb.make_evalsets(tok, [s for s in a.sets.split(",") if s], a.n_c4, a.n_wiki, a.n_pg19)


def ce(logits, target):                       # (B, V), (B,) -> (B,) nats
    return F.cross_entropy(logits.float(), target, reduction="none")


@torch.inference_mode()
def full_tail(wins, tail, batch):
    """Summed NLL of each window's last `tail` tokens, one teacher-forced forward pass (no cache)."""
    out = []
    for i in range(0, len(wins), batch):
        ids = wins[i:i + batch].to(dev).long()
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -tail - 1:-1]
        tgt = ids[:, -tail:]
        s = torch.zeros(ids.shape[0], device=dev)
        for j in range(0, tail, 256):
            lg = model.lm_head(h[:, j:j + 256]).float()
            s += F.cross_entropy(lg.transpose(1, 2), tgt[:, j:j + 256], reduction="none").sum(1)
        out += s.tolist()
    return out


@torch.inference_mode()
def stream_tail(wins, tail, batch):
    """The same sum with the tail decoded one token at a time from a code cache in streamed mode."""
    out, T = [], wins.shape[1]
    P = T - tail
    for i in range(0, len(wins), batch):
        ids = wins[i:i + batch].to(dev).long()
        cache = kvb_real.make_code_cache(model, T, ids.shape[0], pool=True)
        lg = model(input_ids=ids[:, :P], cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        s = ce(lg, ids[:, P])
        for t in range(P, T - 1):
            lg = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
            s += ce(lg, ids[:, t + 1])
        out += s.tolist()
        del cache
    return out


def paired(x, y, n_boot=4000, seed=0):
    """Mean of x - y per token-normalised window value, with a 95% bootstrap interval over windows."""
    d = torch.tensor(x, dtype=torch.float64) - torch.tensor(y, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(d), (n_boot, len(d)), generator=g)
    m = d[idx].mean(1).sort().values
    return {"diff": d.mean().item(), "lo": m[int(0.025 * n_boot)].item(), "hi": m[int(0.975 * n_boot) - 1].item()}


res = {"meta": {"name": name, "model": a.model, "ckpt": a.ckpt or a.tasq, "spec": spec, "args": vars(a),
                "device": torch.cuda.get_device_name(), "torch": torch.__version__,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}, "sets": {}}
plan = {}
for sname, (wins, _) in evalsets.items():
    T = wins.shape[1]
    tail = a.pg19_tail if sname == "pg19" else T // 2
    plan[sname] = (wins, tail, a.pg19_batch if sname == "pg19" else a.batch)
    nbytes = [len(tok.decode(w[-tail:].tolist()).encode("utf-8")) for w in wins]
    res["sets"][sname] = {"n_windows": len(wins), "seq_len": T, "tail": tail, "tail_bytes": nbytes, "win_nll": {}}

modes = ["ref", "fast", "stream"]
for mode in modes:
    if mode == "fast":                        # the kernel coding path stays installed for "stream"
        if a.ckpt:
            kvb_fast.accelerate(model)
        else:
            kvb_fast.accelerate_tasq(model)
    for sname, (wins, tail, batch) in plan.items():
        t0 = time.time()
        fn = stream_tail if mode == "stream" else full_tail
        s = fn(wins, tail, batch if mode == "stream" else (1 if wins.shape[1] > 2048 else 8))
        r = res["sets"][sname]
        r["win_nll"][mode] = [v / tail for v in s]                         # nats per token, per window
        nll = sum(s) / (tail * len(s))
        r[mode] = {"nll": nll, "ppl": math.exp(nll), "sec": time.time() - t0,
                   "bpb": sum(s) / math.log(2) / sum(r["tail_bytes"])}
        print(f"[{name}] {sname:9s} {mode:6s} tail {tail}: nll {nll:.5f}  ppl {math.exp(nll):.3f}  "
              f"bpb {r[mode]['bpb']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        with open(res_path + ".tmp", "w") as f:
            json.dump(res, f)

for sname, r in res["sets"].items():
    w = r["win_nll"]
    r["paired_nll_per_token"] = {"fast-ref": paired(w["fast"], w["ref"]), "stream-fast": paired(w["stream"], w["fast"]),
                                 "stream-ref": paired(w["stream"], w["ref"])}
    print(f"[{name}] {sname}: " + "  ".join(f"{k} {v['diff']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]"
                                           for k, v in r["paired_nll_per_token"].items()), flush=True)
res["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
with open(res_path + ".tmp", "w") as f:
    json.dump(res, f)
os.replace(res_path + ".tmp", res_path)
print(f"wrote {res_path}")
