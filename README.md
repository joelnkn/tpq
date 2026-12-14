# kvcluster: Trained Product Quantization (TPQ) for KV-cache compression

At 16× and 32× KV-cache compression, a small **trained bottleneck with product quantization (TPQ)** keeps far more of a language model's quality than the same bottleneck with **finite scalar quantization (FSQ)**, given the same bits per token. It also beats the published training-free method TaSQ.

## Push-the-button reproduction

One script, `reproduce.sh`, regenerates everything. Pick the level you need:

```bash
git clone https://github.com/joelnkn/tpq.git && cd tpq

# 1. Rebuild every summary, table and figure from the committed results. Any machine, CPU, ~1 min.
./reproduce.sh

# 2. Check that the code runs: the method and the TaSQ baseline on tiny random models. Any machine, CPU, ~30 s.
./reproduce.sh check

# 3. Rerun every experiment the paper uses, from scratch, on the Engaging cluster: ~55 GPU-hours, 45 Slurm jobs.
source slurm/env.sh && sbatch --wait slurm/sync.sbatch    # once: build the environment on a compute node
./reproduce.sh experiments --dry-run                      # preview every job; submits nothing
./reproduce.sh experiments                                # submit; the last job reruns step 1 on the new results
```

- **Requirements:** [`uv`](https://docs.astral.sh/uv/) and bash. On Linux, `uv` builds `.venv` from `uv.lock`. On macOS or Windows, where `uv.lock`'s CUDA torch doesn't install, the script makes a temporary CPU environment instead. Step 3 also needs Slurm with GPUs (written for MIT Engaging, partition `mit_normal_gpu`).
- **Results:** step 1 writes the paper's tables (`results/TABLES.md` for quality, `results/SPEED.md` for speed and memory, LaTeX in `results/tables/`), its figures (`results/figures/`), and `results/kvb/SUMMARY.md` (every comparison, with 95% paired CIs and the outcome of each pre-registered rule).
- **Step 3 reruns everything the paper uses, from scratch.** Every training, baseline, RULER, figure-data and speed job behind a number in the paper is redone (except three timing items in Section 5.2; see [Caveats](#caveats)), even though our results are committed. When each job is submitted, our committed result for it moves to `results/kvb/previous/`. The new result takes its place, and the final job rebuilds the tables and figures from the new results only. To compare your rerun with our numbers, run `git diff results/TABLES.md results/SPEED.md results/kvb/SUMMARY.md`, or compare the files in `results/kvb/previous/` directly. If jobs fail or time out partway, `./reproduce.sh experiments --resume` resubmits only the runs that have no result yet.
- **Changing parameters:** every option defaults to the paper's setting, so step 3 can also run your own variants: model, training tokens, learning rate, ratios, seeds, group size, RULER settings, subsets of stages. See [Changing the parameters](#changing-the-parameters) or `./reproduce.sh --help`.

## Results

**Setup.** Model: Qwen3-0.6B-Base. In every layer, the K/V projections are replaced by `encoder → quantizer → decoder`, and only one code per token per layer is cached. Only that module is trained (15M C4 tokens, backbone frozen). Both quantizers get identical training and the same bit budget.

| Trained, held-out | 8× | 16× | 32× |
|---|---|---|---|
| C4 bits/byte ↓: FSQ / **TPQ** (fp16 model: 0.937) | 0.941 / **0.930** | 1.011 / **0.955** | 1.162 / **1.018** |
| RULER@8K ↑: FSQ / **TPQ** (fp16 model: 0.750) | 0.642 / **0.697** | 0.365 / **0.536** | 0.144 / **0.298** |

Full tables, with baselines (post-hoc PQ, TaSQ) and ablations: [`results/TABLES.md`](results/TABLES.md). Speed and memory on one L40S: [`results/SPEED.md`](results/SPEED.md). Every comparison, with 95% paired CIs: [`results/kvb/SUMMARY.md`](results/kvb/SUMMARY.md).

> **Naming.** The paper says **TPQ**, **FSQ** and **post-hoc PQ**. Code, file names and `PLAN.md` use the older `vq`, `fsq` and `pq`, and number the experiments F1–F13.

---

## `reproduce.sh` in detail

| Command | Where | Cost | What it does |
|---|---|---|---|
| `./reproduce.sh` (= `results`) | anywhere | ~1 min CPU | Runs `kvb_report.py`, `paper_tables.py`, `paper_figures.py`, `speed_tables.py`, `plot_train_curves.py`, `kv_error_figures.py` and `codebook_figures.py` on `results/kvb/`. The F8 and codebook figures also need GPU dumps from `$KV_POOL`, which aren't in git; without them, the committed figures are kept. |
| `./reproduce.sh check` | anywhere | ~30 s CPU | Runs `scripts/kvb_smoke.py` and `scripts/tasq_smoke.py`. |
| `./reproduce.sh experiments [options]` | Engaging (Slurm) | **~55 GPU-hours** | Submits every run the paper uses as one Slurm dependency graph (below). It ends with a CPU job that runs `./reproduce.sh results`. |
| `./reproduce.sh experiments --dry-run` | anywhere | none | Prints every `sbatch` command, submits nothing. |
| `./reproduce.sh --help` | anywhere | none | Lists every mode and option. |

What `experiments` submits by default (45 jobs, only what the paper uses):

```
prefetch (CPU) ─► smoke (GPU) ─► everything below; a failed smoke test cancels the rest
   ├─ main      fp16 + {FSQ, TPQ} × {8, 16, 32}×                        ─► RULER@8K for each
   ├─ followup  FSQ 4 levels at 16×, TPQ groups of 2 at 8×, seed 1 at 16×,
   │            frozen codebook (F1–F4)                                 ─► RULER@8K for each
   ├─ posthoc   post-hoc PQ at 8/16/32× (F5)                            ─► RULER@8K for each
   ├─ tasq      TaSQ at ~8/16/32× (F7)                                  ─► RULER@8K for each
   ├─ f6        TPQ 16×, groups of 6, 4,096 codewords (C4 only)
   ├─ viz       codebook / motivation figure data (after the checkpoints it reads)
   ├─ speed     on one L40S, after the 16× checkpoints: TTFT, TPOT and memory (2 jobs), and
   │            loss and RULER@8k through the reference, kernel and streamed paths (2 jobs)
   └─ report (CPU, after all jobs end): ./reproduce.sh results
```

Stages from `PLAN.md` that the paper doesn't use can be added with `--stages`: `select` (group size 2 vs 4 at 16×), `f11`, `f12`, `kverr` (F8), `sink` (F9) and `extras` (FSQ 4 levels at 32×, TaSQ's published g8b10).

- **Fresh by default.** Every job runs with `--force`. Any existing result for it moves to `results/kvb/previous/` when the job is submitted, so the reports and `--resume` only ever see new results. Our numbers stay in git and in `previous/` for comparison.
- **`--resume`** finishes an interrupted rerun: runs whose results exist exit in seconds, and only the missing ones do real work.
- **Watch progress** with `squeue --me`. Job IDs are listed in `logs/reproduce-<timestamp>.jobs`, and each job's log goes to `logs/<jobname>-<id>.out`.
- **What sits underneath.** `reproduce.sh` calls `slurm/kvb_submit.sh <stage>` once per stage. Each job goes through `slurm/run.sbatch` (one GPU, project environment) and runs one Python script from `scripts/`. Every layer can also be used on its own (see the tutorial below).

### Changing the parameters

Every option defaults to the paper's setting. `./reproduce.sh --help` lists them all.

| Option | Default | What it changes |
|---|---|---|
| `--stages LIST` | the paper's | Which parts to submit. Default: `smoke,main,followup,posthoc,tasq,f6,viz,speed`. Also: `select,f11,f12,kverr,sink,extras`. Prefetch and the final report always run. |
| `--model NAME` | `Qwen/Qwen3-0.6B-Base` | The Hugging Face model. Shapes come from its config, so any Qwen3-family model works. |
| `--tokens N` | `15e6` | Training tokens per run. |
| `--lr X` | `1e-5` | Peak learning rate. |
| `--ratios LIST` | `8,16,32` | Compression ratios in the main grid and post-hoc PQ. |
| `--seeds LIST` | `0` | Seeds in the main grid. |
| `--ds N` | `4` | TPQ group size in the main grid. |
| `--select-tokens N` | `3e6` | Tokens per group-size selection run. |
| `--no-ruler`, `--ruler-limit N`, `--ruler-len N` | on, `50`, `8192` | Skip RULER, or change items per task and the context length. |
| `--eval-args "..."` | none | Extra eval flags for every run, e.g. `"--n-c4 32 --evals c4"`. Needs `--tag`. |
| `--train-args "..."` | none | Extra `kvb_train.py` flags, e.g. `"--micro-bs 2 --accum 8 --wd 0.1"`. Needs `--tag`. |
| `--tag NAME` | none | A suffix added to every run name. |
| `--gpu TYPE`, `--train-time T`, `--ruler-time T` | any GPU, `5:00:00`, `6:00:00` | Slurm GPU type and time limits. |
| `--resume` | off | Skip runs whose results already exist, instead of rerunning everything. |
| `--dry-run` | | Print the `sbatch` commands without submitting. |

Examples:

```bash
./reproduce.sh experiments --stages main --ratios 16 --seeds 0,1,2          # more seeds at 16x
./reproduce.sh experiments --stages main,posthoc --model Qwen/Qwen3-1.7B-Base --no-ruler
./reproduce.sh experiments --stages main --tokens 3e6 --lr 3e-5 --dry-run   # preview a cheaper recipe
./reproduce.sh experiments --stages f11 --train-args "--wd 0.1" --tag wd01
```

Variants have their own run names, so they never overwrite the paper's results, even in the default fresh mode. A non-default model, learning rate or `--tag` is added to every run name, e.g. `vq_r16_ds4_t3e+06_s0_qwen3-1p7b-base_lr3e-05`. Non-default RULER settings are added to the RULER file names (`_rl20`). Variants show up in the "All runs" table of `results/kvb/SUMMARY.md`. The paper tables and the F8, F9 and codebook analyses cover only the paper's configuration, and `analysis` skips itself under any other.

To submit one stage by hand, use `slurm/kvb_submit.sh <stage>`. The same parameters are environment variables there, e.g. `TOKENS=3e6 SEEDS="0 1" slurm/kvb_submit.sh main`. There, existing results are skipped unless you set `FORCE=1`. Run it with no arguments for help.

The codebook figures (and the optional F8 figures) need GPU dumps that live in `$KV_POOL` (`~/orcd/pool/tinyml`), not in git. Without them, `results` keeps the committed figures and says it skipped them.

---

## Tutorial: train and evaluate one bottleneck

This walks through one TPQ run at 16× on Engaging and puts it next to the paper's numbers. Each step is what `reproduce.sh experiments` does for every run.

**1. Environment (once).**

```bash
source slurm/env.sh        # caches on ~/orcd/scratch, checkpoints in ~/orcd/pool/tinyml ($KV_POOL)
sbatch slurm/sync.sbatch   # builds .venv on a compute node and runs the CPU smoke test
slurm/kvb_submit.sh prefetch   # downloads Qwen3-0.6B-Base, C4, WikiText and PG-19 (CPU job); RULER data is fetched by lm-eval on first use
```

Don't run `uv sync` or GPU work on the login node: uv's file locks on NFS make it crawl, and login nodes are shared.

**2. What a run does.** `scripts/kvb_train.py` does everything for one configuration (`kvcluster/kvb.py` implements it):

1. **Calibrate.** Collect 32K tokens of layer inputs from C4.
2. **Closed-form init.**
   - The encoder starts from PCA.
   - TPQ codebooks start from k-means.
   - The decoder starts from ridge regression onto the original `[k; v]`.
3. **Eval at init.**
4. **Train** on 15M C4 tokens, with the LM loss only.
5. **Final evals.** Held-out C4 bits per byte, WikiText and PG-19 perplexity.

The bit budget sets the shapes. At 16× there are 256 bytes per token per layer:
- FSQ: 512 numbers at 16 levels each.
- TPQ (`--ds 4`): 256 groups of 4 numbers, each group one of 256 codewords.

**3. Train.** Each run takes ~35 min on one GPU.

```bash
sbatch -J my-tpq --time=2:00:00 slurm/run.sbatch \
    python scripts/kvb_train.py --quant vq --ratio 16 --ds 4 --name my_tpq_r16
```

| Flag | Meaning |
|---|---|
| `--quant fsq\|vq\|pq` | FSQ, TPQ, or post-hoc PQ (no training) |
| `--ratio` | Compression vs the 16-bit K/V cache |
| `--ds` | TPQ group size |
| `--C` | Codewords per group |
| `--L` | FSQ levels |
| `--freeze-codebook` | Keep the k-means codebook fixed |
| `--tokens` | Training budget |
| `--seed` | Seed |

`python scripts/kvb_train.py -h` lists every flag. The run writes:
- `results/kvb/my_tpq_r16.json`: every argument, the evals at init and at the end, and the training log. Fields are explained in `results/kvb/README.md`.
- `$KV_POOL/kvb/my_tpq_r16/bottleneck.pt`: the checkpoint.

**4. Long-context eval.** RULER at 8K tokens: 13 tasks × 50 items, ~2 h.

```bash
sbatch -J my-ruler --time=6:00:00 slurm/run.sbatch \
    python scripts/kvb_ruler.py --ckpt $KV_POOL/kvb/my_tpq_r16/bottleneck.pt
```

This writes `results/kvb/ruler_my_tpq_r16.json`, with per-item scores so runs can be compared pairwise.

**5. Compare.** `./reproduce.sh results`, or just `.venv/bin/python scripts/kvb_report.py`. Your run appears in the "All runs" table of `results/kvb/SUMMARY.md`. Its C4 BPB should be close to the reported `vq_r16_ds4_t1.5e+07_s0` (0.955). The two seeds at 16× differ by about 0.0004. To give a new run its own paired comparison, add a row to `scripts/kvb_report.py`. To put it in the paper, add it to `RUNS` in `scripts/paper_tables.py`.

**Without a GPU:** `./reproduce.sh check` runs the same code path (calibrate, init, train, eval for FSQ, TPQ and post-hoc PQ) on a tiny random Qwen3 in seconds. It's a good way to step through `kvcluster/kvb.py`.

---

## Repository layout

| Path | What it is |
|---|---|
| `reproduce.sh` | The push-the-button entry point ([above](#push-the-button-reproduction)). |
| `kvcluster/` | The library. Current project:<ul><li>`kvb.py`: the trained K/V bottleneck (FSQ, TPQ, post-hoc PQ), its closed-form init, training and evals.</li><li>`tasq.py`: port of TaSQ, the training-free baseline.</li><li>`kmeans.py`: batched k-means.</li></ul>Earlier phases: `attention.py`, `compress.py`, `quantize.py`, `costs.py`, `eval.py`, `probe.py`, `runner.py`, `report.py`, `vtrain.py`. |
| `scripts/` | Current project:<ul><li>Runs (GPU): `kvb_train.py`, `kvb_ruler.py`, `tasq_bench.py`, `sink_fp16_eval.py` (F9), `kv_error_dump.py` (F8), `codebook_viz_dump.py`.</li><li>Speed (GPU, `speed` stage): `kvb_ttft_tpot.py`; kernels and tuning in `kvb_real_tune.py`, `kvb_fast_bench.py` and others described in `FAST_TPQ.md`.</li><li>Reports and figures (CPU, seconds): `kvb_report.py`, `paper_tables.py`, `paper_figures.py`, `speed_tables.py`, `codebook_figures.py`, `kv_error_figures.py`, `plot_train_curves.py`, `palette.py`.</li><li>Checks: `kvb_smoke.py`, `tasq_smoke.py`, `kvb_prefetch.py`.</li><li>Approximate-search profiling: `kvb_profile*.py`, `kvb_search_eval.py`. These are run by hand and not part of `reproduce.sh`; see each file's docstring.</li></ul>Earlier-phase scripts are in `archive/scripts/`. |
| `slurm/` | Engaging job scripts:<ul><li>`env.sh`: environment and cache paths.</li><li>`run.sbatch`: any command on one GPU.</li><li>`sync.sbatch`: build `.venv`.</li><li>`kvb_submit.sh`: one stage of the study.</li><li>`interactive.sh`, `jupyter.sbatch`.</li></ul> |
| `results/kvb/` | Current project results: one JSON per run, plus `SUMMARY.md` and `figures/`. File names and fields are explained in `results/kvb/README.md`. Checkpoints are in `$KV_POOL/kvb/`, not in git. |
| `results/` | Generated paper outputs: `TABLES.md`, `SPEED.md`, `tables/*.tex`, `figures/`. Raw results in `results/kvb/` (quality) and `results/kvb/speed/` (timing). |
| `FAST_TPQ.md` | How the code caches and kernels behind the speed results work, stage by stage. |
| `PLAN.md` | Research plan and log: the question, setup, pre-registered decision rules, and every follow-up (F1–F13) with its result. |
| `archive/` | Earlier phases, kept for the record (see `archive/README.md`): value clustering vs KIVI, per-sequence vs shared codebooks, trained discrete vs low-rank values. Colab notebooks and their saved outputs, configs, results and scripts. Not needed for the paper. |

## Engaging cluster reference

```bash
source slurm/env.sh                       # module + uv; caches on ~/orcd/scratch, checkpoints in ~/orcd/pool/tinyml
sbatch slurm/sync.sbatch                  # (re)build .venv after dependency changes
sbatch slurm/run.sbatch python ...        # any command on 1 GPU (mit_normal_gpu); pin a type with --gres=gpu:h200:1
slurm/interactive.sh [h200] [4:00:00]     # interactive GPU shell
sbatch slurm/jupyter.sbatch               # Jupyter on a GPU node; tunnel command in logs/jupyter-<id>.out
```

## Caveats

- **Not rerun: three items in the paper's Section 5.2.** Table opt (TPQ with all five optimizations off against all on, the 4.0–4.6× and 2.4–4.5× speedups), Fig. paths (optimizations added one at a time, each bar split into parts) and Fig. sweeps (that split against batch size and context length) came from timing runs whose script and results aren't in this repository. `reproduce.sh` reruns the rest of Section 5.2: the check that the optimizations change only rounding (loss by at most 0.005 nats per token, RULER@8k by 0.002; `results/SPEED.md`). `FAST_TPQ.md` describes each optimization and has earlier stage-by-stage timings (its section 13), which are not the paper's numbers.
- **Quality runs simulate quantization.** In training and the quality evals, codes are decoded back to floating point inside the forward pass. The speed results use real code caches instead (`FAST_TPQ.md`), and their loss matches the simulated path.
- **Scope.** One model and a short training budget. Two seeds at 16×, one elsewhere. The confidence intervals resample eval items, not training runs; the second seed (F3) is the check on run-to-run noise.
- **Group size.** `experiments` runs the main grid with TPQ groups of 4 (`--ds 4`), the outcome of our selection runs recorded in `results/kvb/select_decision.json`. The paper doesn't report the selection runs, so they aren't redone by default; add `--stages select` to redo them (a different outcome only prints a warning).
