#!/bin/bash
# TPQ vs FSQ at 16x on another base model, same recipe and evals as the Qwen3-0.6B runs (kvb_submit.sh main).
# Results go to results/kvb_models/<tag>/ so results/kvb (and SUMMARY.md) stay Qwen3-0.6B only.
#
#   slurm/kvb_models_submit.sh <tag> <hf model id>
#   e.g. slurm/kvb_models_submit.sh q3-1.7b Qwen/Qwen3-1.7B-Base
#
# Chain: prefetch (CPU) -> smoke (tiny FSQ + TPQ run, RULER x2 items) -> fp16 eval, fp16 RULER,
#        FSQ train -> RULER, TPQ train -> RULER.   Dry run: DRY=1 ...
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
TAG=${1:?usage: kvb_models_submit.sh <tag> <hf model id>}; MODEL=${2:?model id}
POOL="$HOME/orcd/pool/tinyml/kvb"
D="results/kvb_models/$TAG"
BAD=${BAD:-node3101,node2433,node5802-c1}      # nodes where CUDA fails to initialise (2026-12-08)
TRAIN_GPU=${TRAIN_GPU:-l40s}; RULER_GPU=${RULER_GPU:-b200}

sub() {  # sub <jobname> <time> [extra sbatch args...] -- <command...>
    local name=$1 time=$2; shift 2
    local extra=(); while [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
    if [ -n "${DRY:-}" ]; then echo "sbatch -J $name --time=$time ${extra[*]} slurm/run.sbatch $*" >&2; echo "DRY"
    else sbatch --parsable -J "$name" --time="$time" --kill-on-invalid-dep=yes --exclude="$BAD" "${extra[@]}" slurm/run.sbatch "$@"; fi
}
dep() { if [ "$1" != DRY ]; then echo "--dependency=afterok:$1"; fi; }
M=(--model "$MODEL" --res-dir "$D")

pre=$(sub kvm-$TAG-prefetch 1:00:00 -p mit_normal --gres=none --cpus-per-task=4 --mem=16G -- python scripts/kvb_prefetch.py --model "$MODEL")
smoke=$(sub kvm-$TAG-smoke 1:30:00 --gres=gpu:$TRAIN_GPU:1 $(dep $pre) -- bash -c '
    set -e
    python scripts/kvb_train.py '"${M[*]}"' --quant fsq --ratio 16 --tokens 2e5 --n-c4 8 --n-wiki 4 --n-pg19 2 --name smoke_'"$TAG"'_fsq --force
    python scripts/kvb_train.py '"${M[*]}"' --quant vq --ratio 16 --ds 4 --tokens 2e5 --n-c4 8 --n-wiki 4 --n-pg19 2 --name smoke_'"$TAG"'_vq --force
    python scripts/kvb_ruler.py '"${M[*]}"' --ckpt '"$POOL"'/smoke_'"$TAG"'_vq/bottleneck.pt --limit 2 --name smoke_vq --force')
echo "$TAG: prefetch $pre, smoke $smoke"
ids="$pre $smoke"
id=$(sub kvm-$TAG-fp16 2:00:00 --gres=gpu:$TRAIN_GPU:1 $(dep $smoke) -- python scripts/kvb_train.py "${M[@]}" --fp16)
rid=$(sub kvm-$TAG-ruler-fp16 6:00:00 --gres=gpu:$RULER_GPU:1 $(dep $smoke) -- python scripts/kvb_ruler.py "${M[@]}" --fp16)
echo "$TAG fp16: eval $id, ruler $rid"; ids="$ids $id $rid"
for q in fsq vq; do
    if [ $q = vq ]; then name="${TAG}_vq_r16_ds4_t1.5e+07_s0"; args=(--quant vq --ratio 16 --ds 4)
    else name="${TAG}_fsq_r16_t1.5e+07_s0"; args=(--quant fsq --ratio 16); fi
    id=$(sub kvm-$TAG-$q 6:00:00 --gres=gpu:$TRAIN_GPU:1 $(dep $smoke) -- python scripts/kvb_train.py "${M[@]}" "${args[@]}" --name "$name")
    rid=$(sub kvm-$TAG-ruler-$q 6:00:00 --gres=gpu:$RULER_GPU:1 $(dep $id) -- python scripts/kvb_ruler.py "${M[@]}" --ckpt "$POOL/$name/bottleneck.pt")
    echo "$name: train $id, ruler $rid"; ids="$ids $id $rid"
done
[ -n "${DRY:-}" ] || echo "$TAG $ids" >> logs/models_chain.ids
