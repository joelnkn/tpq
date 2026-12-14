#!/bin/bash
# Generic batch job: runs any command inside the project env on one GPU.
#
#   sbatch slurm/run.sbatch python scripts/kvb_train.py --quant vq --ratio 16 --ds 4
#   sbatch --gres=gpu:h200:1 --time=4:00:00 slurm/run.sbatch python my_script.py
#   sbatch -J vtrain slurm/run.sbatch python -m some.module --flag
#
# Default GPU is whatever is free (l40s/h100/h200/b200); pin a type with --gres=gpu:<type>:1.
# Logs: logs/<jobname>-<jobid>.out
#SBATCH --job-name=kv
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
echo "git $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
echo "cmd: $*"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then  # GPU job: fail fast if torch can't use it (e.g. old driver)
    uv run --frozen python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda ok' if ok else 'CUDA UNAVAILABLE'); sys.exit(0 if ok else 3)"
fi
echo "----"

uv run --frozen "$@"
