"""Download everything the KV-bottleneck runs need into $HF_HOME (run once, CPU only).

  python scripts/kvb_prefetch.py [--model Qwen/Qwen3-0.6B-Base] [--train-shards 0]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--train-shards", default="0")
a = p.parse_args()

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from datasets import load_dataset  # noqa: E402

print("model:", snapshot_download(a.model, allow_patterns=["*.json", "*.safetensors", "*.txt", "merges*", "vocab*"]))
for s in a.train_shards.split(","):
    print("c4 train:", hf_hub_download("allenai/c4", f"en/c4-train.{int(s):05d}-of-01024.json.gz", repo_type="dataset"))
print("c4 val:", hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset"))
print("wikitext:", load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"))
print("pg19:", load_dataset("emozilla/pg19-test", split="test"))
print("done")
