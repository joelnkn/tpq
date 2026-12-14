"""usage: python archive/scripts/sweep.py archive/configs/<name>.json [archive/results/<name>.jsonl]

Resumable: rerun the same command after a crash / disconnect.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from kvcluster.runner import run  # noqa: E402

cfg = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    "results", os.path.splitext(os.path.basename(cfg))[0] + ".jsonl")
df = run(cfg, out)
print(df.groupby(["task", "label"]).size())
