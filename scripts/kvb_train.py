"""One run of the KV-bottleneck experiment (PLAN.md): calibrate -> init -> [eval init] -> train -> save -> eval.

  python scripts/kvb_train.py --quant fsq --ratio 16
  python scripts/kvb_train.py --quant vq  --ratio 16 --ds 4 --tokens 3e6 --name sel_vq_ds4
  python scripts/kvb_train.py --fp16                      # reference: the unmodified model

Writes results/kvb/<name>.json; bottleneck weights to $KV_POOL/kvb/<name>/bottleneck.pt.
Skips if the result JSON already exists (pass --force to redo).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--fp16", action="store_true", help="evaluate the unmodified model only")
p.add_argument("--quant", choices=["fsq", "vq", "pq"],
               help="pq = post-hoc baseline: k-means product VQ on the unmodified model's [k; v], no training")
p.add_argument("--ratio", type=float, help="compression vs fp16 K+V (8, 16, 32)")
p.add_argument("--L", type=int, default=16)
p.add_argument("--C", type=int, default=256)
p.add_argument("--ds", type=int, default=2)
p.add_argument("--beta", type=float, default=0.25)
p.add_argument("--key-dec", choices=["free", "band", "commute"], default="free",
               help="VQ: key half of the decoder. band/commute = per-RoPE-frequency structure (kvcluster/kvb_struct.py)")
p.add_argument("--freeze-codebook", action="store_true", help="VQ: keep the k-means init codebook fixed during training")
p.add_argument("--tokens", type=float, default=15e6)
p.add_argument("--seq-len", type=int, default=1024)
p.add_argument("--micro-bs", type=int, default=4)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--wd", type=float, default=0.28)
p.add_argument("--calib-tokens", type=int, default=32768)
p.add_argument("--no-eval-init", action="store_true")
p.add_argument("--evals", default="c4,wikitext,pg19")
p.add_argument("--n-c4", type=int, default=128)
p.add_argument("--n-wiki", type=int, default=64)
p.add_argument("--n-pg19", type=int, default=16)
p.add_argument("--pg19-len", type=int, default=8192)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name")
p.add_argument("--force", action="store_true")
p.add_argument("--res-dir", help="where the result JSON goes (default results/kvb); use a separate directory for other base models so results/kvb stays one model")
a = p.parse_args()

if not a.fp16 and (a.quant is None or a.ratio is None):
    p.error("--quant and --ratio are required unless --fp16")
name = a.name or ("fp16" if a.fp16 else
                  f"{a.quant}_r{a.ratio:g}" + (f"_ds{a.ds}" if a.quant == "vq" else "") + ("" if a.quant == "pq" else f"_t{a.tokens:g}") + f"_s{a.seed}")
res_dir = a.res_dir or os.path.join(os.path.dirname(__file__), "..", "results", "kvb")
os.makedirs(res_dir, exist_ok=True)
res_path = os.path.join(res_dir, f"{name}.json")
if os.path.exists(res_path) and not a.force:
    with open(res_path) as f:
        done = "finished" in json.load(f).get("meta", {})
    if done:
        print(f"{res_path} is complete; skipping (use --force)")
        sys.exit(0)
    print(f"{res_path} is from an unfinished run; redoing it", flush=True)

if a.quant == "pq":  # nothing to train: fit the codebook, evaluate once
    a.tokens, a.no_eval_init = 0, True
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
model.config.use_cache = False
model.eval()

# ---- eval sets (same windows for every run)
evalsets = kvb.make_evalsets(tok, [e for e in a.evals.split(",") if e], a.n_c4, a.n_wiki, a.n_pg19, a.pg19_len)

meta = {"name": name, "args": vars(a), "model": a.model, "device": torch.cuda.get_device_name() if dev == "cuda" else dev,
        "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "fp16_bytes_per_token_layer": kvb.fp16_bytes(model), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
out = {"meta": meta}


def dump():
    with open(res_path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(res_path + ".tmp", res_path)


if a.fp16:
    out["eval"] = kvb.evaluate(model, evalsets)
    dump()
    sys.exit(0)

spec = kvb.make_spec(model, a.quant, a.ratio, L=a.L, C=a.C, ds=a.ds)
meta["spec"] = spec
print(f"[kvb] {name}: {spec}", flush=True)

# ---- data: training chunks from C4 train shard <seed>; calibration = first chunks of the same stream
t0 = time.time()
chunks = kvb.pack(tok, kvb.c4_texts("train", a.seed), int(a.tokens) + a.calib_tokens, a.seq_len)
print(f"[kvb] {len(chunks)} x {a.seq_len} tokens packed in {time.time() - t0:.0f}s", flush=True)
calib = kvb.collect_inputs(model, chunks, max_tokens=a.calib_tokens)

t0 = time.time()
if a.key_dec != "free":
    from kvcluster import kvb_struct  # noqa: E402
    spec["key_dec"] = a.key_dec
    bns, errs = kvb_struct.install(model, spec, a.key_dec, calib, n_per_update=a.micro_bs * a.seq_len, beta=a.beta,
                                   seed=a.seed)
else:
    bns, errs = kvb.install(model, spec, calib, n_per_update=a.micro_bs * a.seq_len, beta=a.beta, seed=a.seed)
del calib
if a.freeze_codebook:
    assert a.quant == "vq", "--freeze-codebook is VQ-only"
    for bn in bns:
        bn.quant.frozen = True
meta["init_sec"] = time.time() - t0
meta["init_kv_rel_err"] = errs
meta["n_params"] = sum(p.numel() for bn in bns for p in bn.parameters())

if not a.no_eval_init:
    out["eval_init"] = kvb.evaluate(model, evalsets, bns)
    dump()

if a.tokens > 0:
    t0 = time.time()
    out["train_log"] = kvb.train(model, chunks, bns, micro_bs=a.micro_bs, accum=a.accum, lr=a.lr, wd=a.wd)
    meta["train_sec"] = time.time() - t0
if a.key_dec != "free":
    for bn in bns:      # write the projected key decoder back: the checkpoint is then an ordinary bottleneck state
        bn.bake()
if a.tokens > 0 or a.quant == "pq":
    ck_dir = os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb", name)
    os.makedirs(ck_dir, exist_ok=True)
    torch.save({"spec": spec, "model": a.model, "beta": a.beta, "state": kvb.bottleneck_state(bns)},
               os.path.join(ck_dir, "bottleneck.pt"))
    meta["checkpoint"] = os.path.join(ck_dir, "bottleneck.pt")
    out["eval"] = kvb.evaluate(model, evalsets, bns)
meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
dump()
print(f"[kvb] wrote {res_path}", flush=True)
