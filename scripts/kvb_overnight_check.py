"""Gate for slurm/kvb_overnight.sh: fail the smoke job if a code-cache path gives the wrong logits.

  python scripts/kvb_overnight_check.py smoke

Reads results/kvb_smoke/ttft_*.json (scripts/kvb_ttft_tpot.py). For every method it compares the logits with the
code cache against the logits with decoded keys/values kept in the cache (same weights, same prompt):
  *-real  rebuild every step: must agree to 2% of the logit scale (it is exact by construction)
  *-pool  streamed: rounding only, must agree to 25% of the logit scale (a packing bug gives ~100%), or, when a
          ttft_*torchref*.json run of the same checkpoint exists (the streamed step done with plain torch ops, no
          kernels), to 1.5x that run's difference: the smoke checkpoints are barely trained and amplify rounding
"""
import glob
import json
import os
import sys

root = os.path.join(os.path.dirname(__file__), "..", "results", "kvb_smoke")
runs = {}
for path in sorted(glob.glob(os.path.join(root, "ttft_*.json"))):
    with open(path) as f:
        runs[os.path.basename(path)] = json.load(f)
# the same streamed step done with plain torch ops, per checkpoint: what rounding alone does on these weights
torch_ref = {}
for name, d in runs.items():
    if "torchref" in name:
        for method, info in d["methods"].items():
            if info.get("real_vs_simulated_max_logit_diff") is not None:
                torch_ref[(info["weights"], method)] = info["real_vs_simulated_max_logit_diff"]
bad, seen = [], 0
for name, d in runs.items():
    for method, info in d["methods"].items():
        diff, scale = info.get("real_vs_simulated_max_logit_diff"), info.get("real_vs_simulated_logit_scale")
        if diff is None:
            continue
        seen += 1
        lim = (0.02 if method.endswith("-real") else 0.25) * scale
        ref = torch_ref.get((info["weights"], method))
        if ref is not None and not method.endswith("-real"):     # barely trained weights: compare with the torch path
            lim = max(lim, 1.5 * ref + 0.5)
        ok = diff <= lim and bool(d["cells"])
        print(f"{name:34s} {method:10s} max logit diff {diff:.4f} of scale {scale:.2f} (limit {lim:.2f}"
              + (f", torch-ops path {ref:.4f}" if ref is not None else "") + f"), top-1 same "
              f"{info.get('real_vs_simulated_top1_same')}, cells {len(d['cells'])}: {'ok' if ok else 'FAIL'}")
        if not ok:
            bad.append((name, method))
if not seen or bad:
    print("FAILED:", bad or "no methods found")
    sys.exit(1)
print(f"all {seen} code-cache checks passed")
