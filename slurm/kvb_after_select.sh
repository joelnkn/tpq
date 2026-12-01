#!/bin/bash
# Pick the VQ chunk dim from the select runs (lower C4 bits-per-byte wins) and submit `main`.
# Meant to run as a small CPU job with --dependency=afterany:<select jobs>:
#   sbatch -p mit_normal --gres=none -J kvb-decide --dependency=afterany:A:B slurm/run.sbatch bash slurm/kvb_after_select.sh
# Writes results/kvb/select_decision.json. Aborts (no main) if neither select run finished.
set -euo pipefail
cd "$(dirname "$0")/.."

ds=$(python - <<'EOF'
import json, math, os, sys
res = {}
for ds in (2, 4):
    p = f"results/kvb/sel_vq_r16_ds{ds}.json"
    if not os.path.exists(p):
        print(f"ds={ds}: no result file", file=sys.stderr); continue
    r = json.load(open(p))
    if "finished" not in r["meta"] or "eval" not in r:
        print(f"ds={ds}: run did not finish", file=sys.stderr); continue
    bpb = r["eval"]["c4"]["bpb"]
    if not math.isfinite(bpb):
        print(f"ds={ds}: non-finite bpb", file=sys.stderr); continue
    res[ds] = {"c4_bpb": bpb, "c4_bpb_init": r.get("eval_init", {}).get("c4", {}).get("bpb"),
               "wikitext_ppl": r["eval"].get("wikitext", {}).get("ppl"),
               "code_usage": r["eval"]["c4"].get("code_usage")}
    print(f"ds={ds}: {res[ds]}", file=sys.stderr)
if not res:
    print("no usable select result; not submitting main", file=sys.stderr); sys.exit(1)
best = min(res, key=lambda d: res[d]["c4_bpb"])
json.dump({"chosen_ds": best, "rule": "lower C4 validation bpb at 16x, 3M tokens", "runs": res},
          open("results/kvb/select_decision.json", "w"), indent=1)
print(best)
EOF
)
echo "chosen ds=$ds; submitting main"
slurm/kvb_submit.sh main "$ds"
