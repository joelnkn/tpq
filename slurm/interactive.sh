#!/bin/bash
# Interactive shell on a GPU node, with the project env loaded.
#
#   slurm/interactive.sh               # 1 GPU (any type), 2h
#   slurm/interactive.sh h200 4:00:00  # pin GPU type and time
#
# Exit the shell to release the GPU.
TYPE="${1:-}"
TIME="${2:-2:00:00}"
GRES="gpu:1"; [ -n "$TYPE" ] && GRES="gpu:$TYPE:1"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

exec srun --partition=mit_normal_gpu --gres="$GRES" --cpus-per-task=8 --mem=64G \
    --time="$TIME" --pty bash -c "source '$REPO/slurm/env.sh'; nvidia-smi -L; exec bash -i"
