# kvcluster

Compressed KV caches in Hugging Face causal LMs.

**Current project: Trained Product Quantization (TPQ) vs FSQ for KV-cache compression** (Qwen3-0.6B-Base). In every layer the K/V projections are replaced by `encoder → quantizer → decoder`, and one code per token per layer is cached. Only that module is trained; the two quantizers are compared at equal bits per token.

Naming: the paper says **TPQ** (trained bottleneck with product quantization), **FSQ** and **post-hoc PQ**. Code, run names and `PLAN.md` still use the older `vq` / `fsq` / `pq` and F1–F10.

| To find | Read |
|---|---|
| The paper: claims, sections, tables and figures planned | `paper/OUTLINE.md` |
| The method, written up for the paper | `paper/METHOD.md` |
| Paper tables (Markdown and LaTeX) and figures | `paper/TABLES.md`, `paper/tables/`, `paper/figures/`; colors in `paper/palette.tex` |
| The question, setup, pre-registered rules and experiments F1–F10 (F10 planned) | `PLAN.md` |
| Current results, with paired CIs and the outcome of each rule | `results/kvb/SUMMARY.md` (regenerate with `.venv/bin/python scripts/kvb_report.py`) |
| What the result files and their fields mean | `results/kvb/README.md` |
| Prior work, how our methods relate to it, systems caveats | `LITREVIEW.md`, `METHODS.md` |

Earlier phases, kept for the record:
- value clustering vs KIVI scaling runs
- per-sequence vs shared codebooks
- trained discrete vs low-rank values

They use the rest of the library, the notebooks and the other files in `results/`. `METHODS.md` "Our methods" summarizes their outcomes.

## Layout

| Path | What it is |
|---|---|
| `kvcluster/` | The library. It has these parts: <ul><li>`kvb.py`: **current project**: the trained KV bottleneck (FSQ, product VQ = TPQ, post-hoc PQ), its closed-form initialization, training and evals.</li><li>`tasq.py`: port of TaSQ, the published training-free baseline (F7).</li><li>`kmeans.py`: batched k-means used for codebooks.</li><li>`attention.py`: a drop-in HF attention function that simulates a compressed cache in one forward pass.</li><li>`compress.py`: the earlier compression methods: eviction, merging, k-means, value clustering, quantization and the `compose` pipeline.</li><li>`quantize.py`: scalar and product quantization.</li><li>`costs.py`: a memory and MAC cost model.</li><li>`eval.py`: perplexity on wikitext or PG-19, plus passkey retrieval.</li><li>`probe.py`: per-head structure probes.</li><li>`runner.py`: a resumable JSONL sweep runner.</li><li>`report.py`: tables and plots.</li><li>`vtrain.py`: trained discrete vs low-rank value caches (earlier phase).</li></ul> |
| `scripts/` | Current project: <ul><li>runs: `kvb_train.py` (one training run), `kvb_ruler.py` (RULER at 8K), `tasq_bench.py` (TaSQ), `sink_fp16_eval.py` (F9), `kv_error_dump.py` (F8, GPU) and `codebook_viz_dump.py` (data for the codebook figures, GPU)</li><li>checks and setup: `kvb_smoke.py`, `tasq_smoke.py`, `kvb_prefetch.py`</li><li>reports and figures (CPU, seconds): `kvb_report.py` (`results/kvb/SUMMARY.md`), `paper_tables.py`, `paper_figures.py` (rate, method), `codebook_figures.py` (codebook and motivation figures; needs `$KV_POOL/viz/codebook_viz.pt`), `kv_error_figures.py` and `plot_train_curves.py` (`results/kvb/figures/`), `palette.py` (figure colors)</li></ul> Earlier phases: `build_*notebook.py` generates the Colab notebooks with the package embedded; `sweep.py` runs a `configs/*.json` file. |
| `paper/` | Paper drafts: `OUTLINE.md`, `METHOD.md`, `TABLES.md`, generated `tables/` and `figures/`, `palette.tex`. |
| `configs/` | Sweep configs for `scripts/sweep.py`. |
| `*.ipynb` | Generated Colab notebooks (earlier phases). Their saved outputs are the experiment record. |
| `PLAN.md` | Research plan and log: question, setup, decision rules, follow-ups F1–F10 with results. |
| `METHODS.md`, `LITREVIEW.md` | Prior work, our methods so far, and systems caveats. |
| `slurm/` | Engaging job scripts. `kvb_submit.sh <stage>` submits the current project's runs. |
| `results/` | `kvb/` holds the current project's results (see its README) and `kvb/figures/`. Everything else comes from earlier phases: local-run JSONL and CSVs copied out of the Colab notebooks. Checkpoints are not in git: they live in `$KV_POOL` (`~/orcd/pool/tinyml`). |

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
slurm/kvb_submit.sh <stage>         # current-project stages (PLAN.md): prefetch, smoke, select, main, followup, posthoc, tasq, f6, ruler
```

Don't run `uv sync` on the login node: uv's per-wheel file locks on NFS make it crawl. `sync.sbatch` puts the uv cache on the node's local disk. Logs go to `logs/`.

## Notebooks (Colab)

Colab can't see local files, so each notebook embeds the `kvcluster` package. After changing the library, rebuild the notebook:

```bash
uv run python scripts/build_scaling_notebook.py   # -> kv_vq_scaling.ipynb
```

Rebuilding overwrites saved outputs, so copy any results you need into `results/` first.

## Caveats

Quantization is simulated everywhere: values are quantized and then decoded in floating point, so storage is counted, not measured, and there are no speed claims.
- Current project: bits per token are counted from the code size; `paper/METHOD.md` section 6 and `METHODS.md` "Systems caveats" cover what would and wouldn't carry over to a real cache (decoding cost, RoPE on the key side).
- Earlier phases: memory comes from the cost model in `costs.py`, continuation tokens stay exact, and timings measure the simulator, not real kernels.
