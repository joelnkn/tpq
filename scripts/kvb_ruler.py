"""RULER (lm-eval-harness) for the fp16 model or a trained bottleneck checkpoint (PLAN.md).

  python scripts/kvb_ruler.py --fp16
  python scripts/kvb_ruler.py --ckpt $KV_POOL/kvb/fsq_r16_t1.5e+07_s0/bottleneck.pt
  python scripts/kvb_ruler.py --tasq $KV_POOL/kvb/tasq_g8b8_s0/tasq.pt      # F7 baseline

Writes results/kvb/ruler_<name>.json with aggregate scores and per-item scores (for paired CIs).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb, tasq  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--fp16", action="store_true")
p.add_argument("--ckpt")
p.add_argument("--tasq", help="a TaSQ calibration from scripts/tasq_bench.py")
p.add_argument("--seq-len", type=int, default=8192)
p.add_argument("--limit", type=int, default=50, help="items per task (paper: 50)")
p.add_argument("--tasks", default="ruler")
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--name")
p.add_argument("--force", action="store_true")
a = p.parse_args()
if sum(map(bool, (a.fp16, a.ckpt, a.tasq))) != 1:
    p.error("exactly one of --fp16, --ckpt, --tasq")

name = a.name or ("fp16" if a.fp16 else os.path.basename(os.path.dirname(a.ckpt or a.tasq)))
res_dir = os.path.join(os.path.dirname(__file__), "..", "results", "kvb")
os.makedirs(res_dir, exist_ok=True)
res_path = os.path.join(res_dir, f"ruler_{name}.json")
if os.path.exists(res_path) and not a.force:
    print(f"{res_path} exists; skipping (use --force)")
    sys.exit(0)

from lm_eval import simple_evaluate  # noqa: E402
from lm_eval.models.huggingface import HFLM  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
model.eval()
spec = None
if a.ckpt:
    ck = torch.load(a.ckpt, map_location="cpu")
    assert ck["model"] == a.model, (ck["model"], a.model)
    spec = ck["spec"]
    bns, _ = kvb.install(model, spec, calib=None, beta=ck.get("beta", 0.25), verbose=False)
    kvb.load_state(bns, ck["state"])
    for bn in bns:
        bn.eval()
if a.tasq:
    st = torch.load(a.tasq, map_location="cpu")
    assert st["model"] == a.model, (st["model"], a.model)
    spec = {"quant": "tasq", "g": st["g"], "bits": st["bits"], "ratio": st["ratio"]}
    tasq.install(model, st)
model.config.use_cache = True  # generation keeps decoded k/v in the HF cache (= decoding the stored codes)

t0 = time.time()
lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch_size, max_length=a.seq_len + 512)
res = simple_evaluate(model=lm, tasks=a.tasks.split(","), limit=a.limit, log_samples=True,
                      metadata={"max_seq_lengths": [a.seq_len], "pretrained": a.model, "tokenizer": a.model})

per_item = {}
for task, samples in (res.get("samples") or {}).items():
    per_item[task] = [{"doc_id": s.get("doc_id"),
                       **{k: v for k, v in s.items() if isinstance(v, (int, float)) and k != "doc_id"}}
                      for s in samples]
out = {"meta": {"name": name, "model": a.model, "ckpt": a.ckpt or a.tasq, "spec": spec, "seq_len": a.seq_len,
                "limit": a.limit, "sec": time.time() - t0, "device": torch.cuda.get_device_name()},
       "results": res["results"], "per_item": per_item}
with open(res_path, "w") as f:
    json.dump(out, f, default=str)
print(json.dumps(res["results"], indent=1, default=str)[:3000])
print(f"wrote {res_path}")
