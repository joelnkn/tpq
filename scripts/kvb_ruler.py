"""RULER (lm-eval-harness) for the fp16 model or a trained bottleneck checkpoint (PLAN.md).

  python scripts/kvb_ruler.py --fp16
  python scripts/kvb_ruler.py --ckpt $KV_POOL/kvb/fsq_r16_t1.5e+07_s0/bottleneck.pt
  python scripts/kvb_ruler.py --tasq $KV_POOL/kvb/tasq_g8b8_s0/tasq.pt      # F7 baseline

Writes results/kvb/ruler_<name>.json with aggregate scores and per-item scores (for paired CIs).

--loop ref,fast,stream runs the same items through this script's own greedy loop, one sequence at a time, once
per mode, and writes ruler_<name>_loop-<mode>.json each:
  ref     reference bottleneck, decoded keys/values kept in the cache
  fast    kernel coding path (kvcluster/kvb_fast.py), decoded keys/values kept in the cache
  stream  kernel coding path, code cache in streamed mode (kvcluster/kvb_real.py): nothing dense is cached
The loop generates at most the task's max_gen_toks tokens, so its scores are comparable across the three modes
but not with the default path, where the model's generation config lets every item run to 2,048 new tokens.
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
p.add_argument("--loop", help="comma-separated modes of the own greedy loop: ref, fast, stream (see above)")
p.add_argument("--tune-file", action="append", default=[], help="kvb_real tuning file(s) for --loop stream")
p.add_argument("--force", action="store_true")
p.add_argument("--res-dir", help="where the result JSON goes (default results/kvb); use a separate directory for other base models so results/kvb stays one model")
a = p.parse_args()
if sum(map(bool, (a.fp16, a.ckpt, a.tasq))) != 1:
    p.error("exactly one of --fp16, --ckpt, --tasq")

name = a.name or ("fp16" if a.fp16 else os.path.basename(os.path.dirname(a.ckpt or a.tasq)))
res_dir = a.res_dir or os.path.join(os.path.dirname(__file__), "..", "results", "kvb")
os.makedirs(res_dir, exist_ok=True)
res_path = os.path.join(res_dir, f"ruler_{name}.json")
modes = [m for m in (a.loop or "").split(",") if m]
assert all(m in ("ref", "fast", "stream") for m in modes), modes
if not modes and os.path.exists(res_path) and not a.force:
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



def run(lm, path, extra=None):
    t0 = time.time()
    res = simple_evaluate(model=lm, tasks=a.tasks.split(","), limit=a.limit, log_samples=True,
                          metadata={"max_seq_lengths": [a.seq_len], "pretrained": a.model, "tokenizer": a.model})
    per_item = {}
    for task, samples in (res.get("samples") or {}).items():
        per_item[task] = [{"doc_id": s.get("doc_id"),
                           **{k: v for k, v in s.items() if isinstance(v, (int, float)) and k != "doc_id"}}
                          for s in samples]
    out = {"meta": {"name": name, "model": a.model, "ckpt": a.ckpt or a.tasq, "spec": spec, "seq_len": a.seq_len,
                    "limit": a.limit, "sec": time.time() - t0, "device": torch.cuda.get_device_name(), **(extra or {})},
           "results": res["results"], "per_item": per_item}
    with open(path, "w") as f:
        json.dump(out, f, default=str)
    print(json.dumps(res["results"], indent=1, default=str)[:3000])
    print(f"wrote {path}", flush=True)


if not modes:
    run(HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch_size, max_length=a.seq_len + 512), res_path)
    sys.exit(0)

# ---- own greedy loop, one sequence at a time (the streamed step has no padding mask)
sys.path.insert(0, os.path.dirname(__file__))
import kvb_ttft_tpot as tt  # noqa: E402
from kvcluster import kvb_fast, kvb_real  # noqa: E402

for t in a.tune_file:
    kvb_real.apply_tune(t)
if a.ckpt:
    for bn in bns:
        bn.quant.track_usage = False
STATE = {"kind": "prealloc", "steps": 0, "items": 0}


class LoopLM(HFLM):
    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        B, P = context.shape
        assert B == 1, "the loop runs one sequence at a time"
        steps = max(1, max_length - P)                       # the task's max_gen_toks
        eos = self.tokenizer.eos_token_id
        with torch.inference_mode():
            cache = tt.make_cache(model, STATE["kind"], P + steps + 1, batch=B)
            nxt = model(input_ids=context, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
            toks = [nxt]
            while len(toks) < steps and nxt.item() != eos:
                if stop and len(toks) % 8 == 0:              # the harness cuts the text at these strings anyway
                    text = self.tokenizer.decode(torch.cat(toks, 1)[0].tolist())
                    if any(s and s in text for s in stop):
                        break
                nxt = model(input_ids=nxt, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
                toks.append(nxt)
            del cache
        STATE["steps"] += len(toks)
        STATE["items"] += 1
        return torch.cat([context] + toks, 1).clone()


accelerated = False
for mode in ("ref", "fast", "stream"):                       # this order: the kernel path stays on once installed
    if mode not in modes:
        continue
    if mode != "ref" and not accelerated:
        if a.fp16:
            raise SystemExit("--loop fast/stream need a compressed method")
        if a.ckpt:
            kvb_fast.accelerate(model)
        else:
            kvb_fast.accelerate_tasq(model)
        accelerated = True
    path = os.path.join(res_dir, f"ruler_{name}_loop-{mode}.json")
    if os.path.exists(path) and not a.force:
        print(f"{path} exists; skipping (use --force)")
        continue
    STATE.update(kind="codes-pool" if mode == "stream" else "prealloc", steps=0, items=0)
    lm = LoopLM(pretrained=model, tokenizer=tok, batch_size=1, max_length=a.seq_len + 512)
    run(lm, path, {"loop": mode})
    print(f"[loop {mode}] {STATE['items']} items, {STATE['steps']} generated tokens", flush=True)
