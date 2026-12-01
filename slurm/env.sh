# Source this (login node or inside a job) to get the project environment:
#   source slurm/env.sh
# Puts every cache on scratch (home is 200 GB and not meant for model weights).

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCR="$HOME/orcd/scratch"

# uv ships inside the miniforge module (no separate install needed).
if ! command -v uv >/dev/null 2>&1; then
    module load miniforge/26.7.2-0 >/dev/null 2>&1
fi

export UV_CACHE_DIR="$SCR/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$SCR/.cache/uv-python"
export UV_PROJECT_ENVIRONMENT="$REPO/.venv"
export HF_HOME="$SCR/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$SCR/.cache/torch"
export TRITON_CACHE_DIR="$SCR/.cache/triton"
export MPLCONFIGDIR="$SCR/.cache/matplotlib"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Persistent outputs (checkpoints, big result dumps) go to pool, not scratch.
export KV_POOL="$HOME/orcd/pool/tinyml"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$KV_POOL" "$REPO/logs"

cd "$REPO"
