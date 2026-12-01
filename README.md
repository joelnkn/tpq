# kvcluster

Simulating and probing compressed KV caches in Hugging Face causal LMs. The main question is whether clustering the value cache (per-sequence vector or product quantization) beats scalar KV quantization such as KIVI at the same memory.

## Layout

| Path | What it is |
|---|---|
| `kvcluster/` | The library. It has these parts: <ul><li>`attention.py`: a drop-in HF attention function that simulates a compressed cache in one forward pass.</li><li>`compress.py`: the compression methods. These are eviction, merging, k-means, value clustering, quantization and the `compose` pipeline.</li><li>`quantize.py`: scalar and product quantization.</li><li>`costs.py`: a memory and MAC cost model.</li><li>`eval.py`: perplexity on wikitext or PG-19, plus passkey retrieval.</li><li>`probe.py`: per-head structure probes.</li><li>`runner.py`: a resumable JSONL sweep runner.</li><li>`report.py`: tables and plots.</li><li>`vtrain.py`: trained discrete vs low-rank value caches (see `PLAN.md`).</li></ul> |
| `scripts/` | `build_*notebook.py` generates the Colab notebooks with the package embedded. The other scripts are local entry points. `sweep.py` runs a `configs/*.json` file. |
| `configs/` | Sweep configs for `scripts/sweep.py`. |
| `*.ipynb` | Generated Colab notebooks. Their saved outputs are the experiment record. |
| `PLAN.md` | Current research plan: idea, baseline, decision rule. |
| `results/` | Results from local runs (JSONL), and CSVs copied out of the Colab notebook outputs. |

## Setup

```bash
uv sync                      # creates .venv from pyproject.toml / uv.lock
uv run python scripts/sweep.py configs/smoke_local.json results/smoke_local.jsonl
```

## Engaging cluster (Slurm)

```bash
source slurm/env.sh                 # module + uv; all caches on ~/orcd/scratch/.cache, checkpoints in ~/orcd/pool/tinyml
sbatch slurm/sync.sbatch            # (re)build .venv after dependency changes; also runs the CPU smoke test
sbatch slurm/run.sbatch python ...  # any command on 1 GPU (mit_normal_gpu); pin a type with --gres=gpu:h200:1
slurm/interactive.sh [h200] [4:00:00]   # interactive GPU shell
sbatch slurm/jupyter.sbatch         # Jupyter on a GPU node; tunnel command in logs/jupyter-<id>.out
slurm/kvb_submit.sh <stage>         # KV-bottleneck experiment stages (PLAN.md): prefetch, smoke, select, main, ruler
```

Don't run `uv sync` on the login node: uv's per-wheel file locks on NFS make it crawl. `sync.sbatch` puts the uv cache on the node's local disk. Logs go to `logs/`.

## Notebooks (Colab)

Colab can't see local files, so each notebook embeds the `kvcluster` package. After changing the library, rebuild the notebook:

```bash
uv run python scripts/build_scaling_notebook.py   # -> kv_vq_scaling.ipynb
```

Rebuilding overwrites saved outputs, so copy any results you need into `results/` first.

## Caveats

Quantization is simulated: values are quantized and then dequantized in fp16. Memory comes from the cost model in `costs.py`, not from measurement. Continuation tokens stay exact. Timings measure the simulator, not real kernels.
