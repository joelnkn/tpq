#!/bin/bash
# Submit one stage of the KV-bottleneck experiment (PLAN.md). Every training job is idempotent:
# it skips if results/kvb/<name>.json already exists.
#
#   slurm/kvb_submit.sh prefetch          # CPU: model + data into $HF_HOME            (~5 min)
#   slurm/kvb_submit.sh smoke             # 1 GPU: tiny FSQ + VQ runs + RULER x2 items (~15 min)
#   slurm/kvb_submit.sh select            # 2 GPU jobs: VQ ds=2 vs ds=4 at 16x, 3M tokens
#   slurm/kvb_submit.sh main <ds>         # 6 training jobs + fp16 eval, then RULER for each (afterok)
#   slurm/kvb_submit.sh followup          # PLAN.md follow-ups: 6 training jobs, then RULER for each
#   slurm/kvb_submit.sh posthoc           # F5 baseline: k-means PQ on the unmodified model's [k;v], 3 ratios
#   slurm/kvb_submit.sh tasq              # F7: TaSQ (published training-free VQ), 4 configs, then RULER each
#   slurm/kvb_submit.sh f6                # F6: VQ 16x, ds=6, C=4096 (0.4% under budget), then RULER
#   slurm/kvb_submit.sh ruler <ckpt|fp16> # one RULER job
#
# Extra sbatch flags via SB, e.g.  SB="--gres=gpu:h200:1" slurm/kvb_submit.sh main 2
# Dry run (print commands only): DRY=1 slurm/kvb_submit.sh main 2
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
SB=${SB:-}
POOL="$HOME/orcd/pool/tinyml/kvb"

sub() {  # sub <jobname> <time> [extra sbatch args...] -- <command...>
    local name=$1 time=$2; shift 2
    local extra=(); while [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
    if [ -n "${DRY:-}" ]; then
        echo "sbatch -J $name --time=$time ${extra[*]} $SB slurm/run.sbatch $*" >&2; echo "DRY"
    else
        # --kill-on-invalid-dep: if the job this depends on fails, cancel instead of pending forever
        sbatch --parsable -J "$name" --time="$time" --kill-on-invalid-dep=yes "${extra[@]}" $SB slurm/run.sbatch "$@"
    fi
}

case "${1:-}" in
prefetch)
    if [ -n "${DRY:-}" ]; then echo "sbatch -p mit_normal --gres=none ... python scripts/kvb_prefetch.py"; exit; fi
    sbatch -J kvb-prefetch -p mit_normal --gres=none --cpus-per-task=4 --mem=16G --time=1:00:00 \
        slurm/run.sbatch python scripts/kvb_prefetch.py
    ;;
smoke)
    sub kvb-smoke 0:45:00 -- bash -c '
        set -e
        python scripts/kvb_smoke.py
        python scripts/kvb_train.py --quant fsq --ratio 16 --tokens 2e5 --n-c4 8 --n-wiki 4 --n-pg19 2 --name smoke_fsq --force
        python scripts/kvb_train.py --quant vq  --ratio 16 --ds 4 --tokens 2e5 --n-c4 8 --n-wiki 4 --n-pg19 2 --name smoke_vq --force
        python scripts/kvb_ruler.py --ckpt '"$POOL"'/smoke_vq/bottleneck.pt --limit 2 --name smoke_vq --force'
    ;;
select)
    for ds in 2 4; do
        sub kvb-sel-ds$ds 3:00:00 -- python scripts/kvb_train.py --quant vq --ratio 16 --ds $ds --tokens 3e6 --name sel_vq_r16_ds$ds
    done
    ;;
main)
    DS=${2:?"usage: main <ds>  (VQ chunk dim picked by the select stage)"}
    ids=()
    id=$(sub kvb-fp16 2:00:00 -- python scripts/kvb_train.py --fp16); ids+=("$id")
    rid=$(sub kvb-ruler-fp16 6:00:00 -- python scripts/kvb_ruler.py --fp16); echo "fp16: eval $id, ruler $rid"
    for r in 8 16 32; do
        for q in fsq vq; do
            args=(--quant $q --ratio $r)
            if [ $q = vq ]; then name="vq_r${r}_ds${DS}_t1.5e+07_s0"; args+=(--ds $DS)
            else name="fsq_r${r}_t1.5e+07_s0"; fi
            id=$(sub kvb-$q-r$r 5:00:00 -- python scripts/kvb_train.py "${args[@]}" --name "$name")
            dep=(); if [ "$id" != DRY ]; then dep=(--dependency=afterok:$id); fi
            rid=$(sub kvb-ruler-$q-r$r 6:00:00 "${dep[@]}" -- python scripts/kvb_ruler.py --ckpt "$POOL/$name/bottleneck.pt")
            echo "$name: train $id, ruler $rid"
        done
    done
    ;;
followup)  # PLAN.md "Follow-up runs": F1 width control, F2 VQ 8x ds=2, F3 second seed at 16x, F4 frozen codebook
    runs=(
        "fsq_r16_L4_t1.5e+07_s0|--quant fsq --ratio 16 --L 4"
        "fsq_r32_L4_t1.5e+07_s0|--quant fsq --ratio 32 --L 4"
        "vq_r8_ds2_t1.5e+07_s0|--quant vq --ratio 8 --ds 2"
        "fsq_r16_t1.5e+07_s1|--quant fsq --ratio 16 --seed 1"
        "vq_r16_ds4_t1.5e+07_s1|--quant vq --ratio 16 --ds 4 --seed 1"
        "vq_r16_ds4_frozen_t1.5e+07_s0|--quant vq --ratio 16 --ds 4 --freeze-codebook"
    )
    for r in "${runs[@]}"; do
        name=${r%%|*}; read -ra args <<< "${r#*|}"
        id=$(sub kvb-$name 5:00:00 -- python scripts/kvb_train.py "${args[@]}" --name "$name")
        dep=(); if [ "$id" != DRY ]; then dep=(--dependency=afterok:$id); fi
        rid=$(sub kvb-ruler-$name 6:00:00 "${dep[@]}" -- python scripts/kvb_ruler.py --ckpt "$POOL/$name/bottleneck.pt")
        echo "$name: train $id, ruler $rid"
    done
    ;;
posthoc)  # PLAN.md F5: unmodified model, k-means product VQ fit to its own [k; v], no training
    for r in 8 16 32; do
        name="pq_r${r}_s0"
        id=$(sub kvb-$name 2:00:00 -- python scripts/kvb_train.py --quant pq --ratio $r --name "$name")
        dep=(); if [ "$id" != DRY ]; then dep=(--dependency=afterok:$id); fi
        rid=$(sub kvb-ruler-$name 6:00:00 "${dep[@]}" -- python scripts/kvb_ruler.py --ckpt "$POOL/$name/bottleneck.pt")
        echo "$name: fit $id, ruler $rid"
    done
    ;;
tasq)  # PLAN.md F7: TaSQ calibrated on C4, no fp16 window; g8b8 ~16x, g8b10 = published (~12.7x), g4b8 ~8x, g16b8 ~32x
    for cfg in "8 8" "8 10" "4 8" "16 8"; do
        read -r g b <<< "$cfg"; name="tasq_g${g}b${b}_s0"
        id=$(sub kvb-$name 3:00:00 -- python scripts/tasq_bench.py --g $g --bits $b --name "$name")
        dep=(); if [ "$id" != DRY ]; then dep=(--dependency=afterok:$id); fi
        rid=$(sub kvb-ruler-$name 6:00:00 "${dep[@]}" -- python scripts/kvb_ruler.py --tasq "$POOL/$name/tasq.pt")
        echo "$name: calibrate+eval $id, ruler $rid"
    done
    ;;
f6)  # PLAN.md F6: bigger chunks at fixed width (~1024) and 2 bits/dim: ds=6, C=4096, m=170 (2040/2048 bits)
    name="vq_r16_ds6_C4096_t1.5e+07_s0"
    id=$(sub kvb-$name 5:00:00 -- python scripts/kvb_train.py --quant vq --ratio 16 --ds 6 --C 4096 --name "$name")
    dep=(); if [ "$id" != DRY ]; then dep=(--dependency=afterok:$id); fi
    rid=$(sub kvb-ruler-$name 6:00:00 "${dep[@]}" -- python scripts/kvb_ruler.py --ckpt "$POOL/$name/bottleneck.pt")
    echo "$name: train $id, ruler $rid"
    ;;
ruler)
    T=${2:?"usage: ruler <ckpt path | fp16>"}
    if [ "$T" = fp16 ]; then sub kvb-ruler-fp16 6:00:00 -- python scripts/kvb_ruler.py --fp16
    else sub kvb-ruler 6:00:00 -- python scripts/kvb_ruler.py --ckpt "$T"; fi
    ;;
*)
    sed -n 2,14p "$0"; exit 1 ;;
esac
