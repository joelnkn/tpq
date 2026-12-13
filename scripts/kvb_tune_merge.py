"""Overlay the kernel launch settings a tune sweep found on a validated settings file.

  python scripts/kvb_tune_merge.py <validated.json> <sweep.json> <out.json> [--path dot|matmul]

Only TUNE entries are taken from the sweep (pool, dot, band, score, unpack, lookup). Chunk sizes stay as validated:
the sweep runs one shape and has picked chunk sizes that were several times slower in the full model at batch 32.
"""
import json
import sys

base, sweep, out = sys.argv[1:4]
path = sys.argv[sys.argv.index("--path") + 1] if "--path" in sys.argv else None
with open(base) as f:
    best = json.load(f)["best"]
with open(sweep) as f:
    tuned = json.load(f).get("best", {}).get("TUNE", {})
for k, v in tuned.items():
    if k in ("score_path", "dot_below"):
        continue
    if isinstance(v, dict):
        best["TUNE"].setdefault(k, {}).update(v)
    else:
        best["TUNE"][k] = v
if path:
    best["TUNE"]["score_path"] = {"tpq": path, "fsq": path}
    if path == "dot":
        best["TUNE"]["dot_below"] = 0
with open(out, "w") as f:
    json.dump({"best": best, "note": f"{base} with the TUNE launch settings of {sweep}; chunk sizes as validated"}, f, indent=1)
print(out, best)
