"""F7 (PLAN.md): TaSQ, the published training-free KV VQ baseline, on the same model and evals as
the KV-bottleneck runs. Calibrate (or load a cached calibration), install, evaluate.

  python scripts/tasq_bench.py --g 8 --bits 8      # ~15.9x  (1.008 bits/element), vs our 16x
  python scripts/tasq_bench.py --g 8 --bits 10     # ~12.7x  TaSQ's published 1-bit-regime config
  python scripts/tasq_bench.py --g 4 --bits 8      # ~7.97x  (exploratory: not a published setting)
  python scripts/tasq_bench.py --g 16 --bits 8     # ~31.5x  (exploratory)

Writes results/kvb/tasq_g<g>b<bits>_s<seed>.json in the same format as scripts/kvb_train.py, and
the calibration to $KV_POOL/kvb/<name>/tasq.pt (RULER: scripts/kvb_ruler.py --tasq <that file>).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvcluster import kvb, tasq  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--g", type=int, default=8, help="channels per codebook group")
p.add_argument("--bits", type=int, default=8, help="log2 of codebook entries")
p.add_argument("--n-calib", type=int, default=64, help="calibration windows (TaSQ: 64)")
p.add_argument("--calib-len", type=int, default=2048, help="tokens per calibration window (TaSQ: 2048)")
p.add_argument("--kmeans-iters", type=int, default=100)
p.add_argument("--layer-block", type=int, default=4, help="layers calibrated per pass (memory knob)")
p.add_argument("--evals", default="c4,wikitext,pg19")
p.add_argument("--n-c4", type=int, default=128)
p.add_argument("--n-wiki", type=int, default=64)
p.add_argument("--n-pg19", type=int, default=16)
p.add_argument("--pg19-len", type=int, default=8192)
p.add_argument("--seed", type=int, default=0, help="calibration shard (C4 train shard <seed>) and k-means seed")
p.add_argument("--name")
p.add_argument("--force", action="store_true")
a = p.parse_args()

name = a.name or f"tasq_g{a.g}b{a.bits}_s{a.seed}"
res_dir = os.path.join(os.path.dirname(__file__), "..", "results", "kvb")
os.makedirs(res_dir, exist_ok=True)
res_path = os.path.join(res_dir, f"{name}.json")
if os.path.exists(res_path) and not a.force and "finished" in json.load(open(res_path)).get("meta", {}):
    print(f"{res_path} is complete; skipping (use --force)")
    sys.exit(0)

dev = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
model.config.use_cache = False
model.eval()
evalsets = kvb.make_evalsets(tok, [e for e in a.evals.split(",") if e], a.n_c4, a.n_wiki, a.n_pg19, a.pg19_len)

meta = {"name": name, "args": vars(a) | {"quant": "tasq"}, "model": a.model,
        "device": torch.cuda.get_device_name() if dev == "cuda" else dev,
        "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "fp16_bytes_per_token_layer": kvb.fp16_bytes(model), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port_of": "github.com/mscheong01/tasq@28532bc (see kvcluster/tasq.py)"}
out = {"meta": meta}

ck_dir = os.path.join(os.environ.get("KV_POOL", "checkpoints"), "kvb", name)
ck_path = os.path.join(ck_dir, "tasq.pt")
if os.path.exists(ck_path) and not a.force:
    state = torch.load(ck_path, map_location="cpu")
    assert (state["model"], state["g"], state["bits"]) == (a.model, a.g, a.bits), ck_path
    print(f"[tasq] loaded calibration {ck_path}", flush=True)
else:
    # calibration windows: C4 train shard <seed>, the stream the bottleneck runs train/calibrate on
    t0 = time.time()
    windows = kvb.pack(tok, kvb.c4_texts("train", a.seed), a.n_calib * a.calib_len, a.calib_len)[: a.n_calib]
    assert len(windows) == a.n_calib, len(windows)
    print(f"[tasq] {len(windows)} x {a.calib_len} calibration tokens packed in {time.time() - t0:.0f}s", flush=True)
    state = tasq.calibrate(model, windows, g=a.g, bits=a.bits, iters=a.kmeans_iters, layer_block=a.layer_block,
                           seed=a.seed)
    state["model"] = a.model
    os.makedirs(ck_dir, exist_ok=True)
    torch.save(state, ck_path)
meta["checkpoint"] = ck_path
meta["spec"] = {"quant": "tasq", "g": a.g, "bits": a.bits, "k_bits": state["k_bits"], "v_bits": state["v_bits"],
                "ratio": state["ratio"], "codebook_bytes": tasq.codebook_bytes(state)}
meta["calib_sec"] = state.get("calib_sec")
print(f"[tasq] {name}: {meta['spec']}", flush=True)

tasq.install(model, state)
out["eval"] = kvb.evaluate(model, evalsets)
meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
with open(res_path + ".tmp", "w") as f:
    json.dump(out, f)
os.replace(res_path + ".tmp", res_path)
print(f"[tasq] wrote {res_path}", flush=True)
