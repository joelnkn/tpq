#!/bin/bash
# (Re)build .venv from uv.lock on a CPU node:  sbatch slurm/sync.sbatch
#
# Why a job: uv takes a file lock per cached wheel, and NFS (scratch/home) locking is slow
# enough that a sync from the login node crawled (~0.5 MB/s). Here the uv cache lives on the
# node's local /tmp (discarded afterwards) and files are copied into .venv.
# Re-run after any dependency change (uv add/lock). Also runs the CPU smoke test.
#SBATCH --job-name=uv-sync
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-$SLURM_JOB_ID"
export UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT

echo "sync on $(hostname) at $(date), cache in $UV_CACHE_DIR"
time uv sync --frozen
uv run --frozen python -c "import torch, transformers, lm_eval; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| lm_eval', lm_eval.__version__)"
uv run --frozen python scripts/kvb_smoke.py
