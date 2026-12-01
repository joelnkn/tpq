#!/bin/bash
# Jupyter Lab on a GPU node, using the project .venv as the kernel.
#
#   sbatch slurm/jupyter.sbatch                      # then: cat logs/jupyter-<jobid>.out
#   sbatch --gres=gpu:h200:1 --time=6:00:00 slurm/jupyter.sbatch
#
# The log prints the ssh tunnel command and the URL with token.
# (Alternative: the ORCD OnDemand portal, https://orcd-ood.mit.edu.)
#SBATCH --job-name=jupyter
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

PORT=$(( 20000 + RANDOM % 20000 ))
NODE=$(hostname -s)
cat <<EOF
On your laptop:
  ssh -N -L ${PORT}:${NODE}:${PORT} ${USER}@orcd-login.mit.edu
then open the http://127.0.0.1:${PORT}/lab?token=... URL printed below.
Cancel with: scancel ${SLURM_JOB_ID}
----
EOF
nvidia-smi -L
uv run --frozen jupyter lab --no-browser --ip="$NODE" --port="$PORT"
