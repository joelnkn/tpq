#!/bin/bash
# Submit one stage of the KV-bottleneck experiment (PLAN.md). By default a run skips if
# results/kvb/<name>.json already exists; FORCE=1 reruns it; the old result is moved to results/kvb/previous/.
# ./reproduce.sh experiments chains all stages (with FORCE=1 unless --resume); see its --help.
#
#   slurm/kvb_submit.sh prefetch          # CPU: model + data into $HF_HOME            (~5 min)
#   slurm/kvb_submit.sh smoke             # 1 GPU: tiny FSQ + VQ runs + RULER x2 items (~15 min)
#   slurm/kvb_submit.sh select            # VQ ds=2 vs ds=4 at 16x (short runs), then a CPU job recording the pick
#   slurm/kvb_submit.sh main [ds]         # fp16 + {FSQ, VQ} x RATIOS x SEEDS, then RULER for each
#   slurm/kvb_submit.sh followup          # PLAN.md F1-F4: FSQ 4 levels at 16x, TPQ pairs at 8x, seed 1 at 16x, frozen codebook; + RULER
#   slurm/kvb_submit.sh posthoc           # F5 (Direct KV-PQ): k-means PQ on the unmodified model's [k;v], at RATIOS; + RULER
#   slurm/kvb_submit.sh tasq              # F7: TaSQ (published training-free VQ) at ~8/16/32x; + RULER
#   slurm/kvb_submit.sh f6                # F6: VQ 16x, ds=6, C=4096 (0.4% under budget); C4 only, no RULER (the paper cites BPB)
#   slurm/kvb_submit.sh speed             # paper Sec. 5.2-5.3: TTFT / TPOT / memory at 16x, and the decode-path
#                                         #   quality check (loss, RULER) on one L40S (4 jobs)
#   slurm/kvb_submit.sh extras            # not in the paper: FSQ 4 levels at 32x, TaSQ's published g8b10; + RULER
#   slurm/kvb_submit.sh f11               # F11: TPQ at FSQ's width (16x, ds=2, C=256), then RULER
#   slurm/kvb_submit.sh f12               # F12: group size at width 1024 (16x: ds=1 C=4, ds=2 C=16), then RULER
#   slurm/kvb_submit.sh kverr             # F8: K/V error dump over existing checkpoints (~1 h)
#   slurm/kvb_submit.sh sink              # F9: fp16 sink-token eval (~15 min)
#   slurm/kvb_submit.sh viz               # data for the codebook figures (a few min)
#   slurm/kvb_submit.sh ruler <ckpt|fp16> # one RULER job
#
# Parameters (environment variables; defaults = the paper's runs):
#   MODEL=Qwen/Qwen3-0.6B-Base  TOKENS=15e6  LR=1e-5  RATIOS="8 16 32"  SEEDS=0  DS=4  SELECT_TOKENS=3e6
#   RULER=1 (0 = no RULER jobs)  RULER_LIMIT=50 (items per task)  RULER_LEN=8192
#   EVAL_ARGS="..."   extra eval flags for kvb_train.py and tasq_bench.py, e.g. "--n-c4 32 --evals c4"
#   TRAIN_ARGS="..."  extra flags for kvb_train.py, e.g. "--micro-bs 2 --accum 8 --wd 0.1"
#   TAG=name          suffix for every run name; required with EVAL_ARGS / TRAIN_ARGS
#   GPU=h200          pin a GPU type      TRAIN_TIME=5:00:00  RULER_TIME=6:00:00   (Slurm limits)
# A non-default MODEL or LR is added to run names automatically (e.g. vq_r16_ds4_t1.5e+07_s0_lr3e-05),
# and a non-default RULER_LIMIT / RULER_LEN to RULER file names, so results never collide with the paper's.
# kverr / sink / viz are written for the paper's configuration and are skipped under any other.
#
# Other knobs: SB="<sbatch flags>"   DRY=1 (print, don't submit)   FORCE=1 (rerun and overwrite existing results)
#   DEP=afterok:<id>[:<id>...] adds a dependency to every job; JOBS_FILE=<path> logs "<jobname> <jobid>".
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
die() { echo "kvb_submit: $*" >&2; exit 2; }

DEFAULT_MODEL=Qwen/Qwen3-0.6B-Base
MODEL=${MODEL:-$DEFAULT_MODEL}
TOKENS=${TOKENS:-15e6}
LR=${LR:-1e-5}
RATIOS=${RATIOS:-8 16 32}; RATIOS=${RATIOS//,/ }
SEEDS=${SEEDS:-0}; SEEDS=${SEEDS//,/ }
DS=${DS:-4}
SELECT_TOKENS=${SELECT_TOKENS:-3e6}
RULER=${RULER:-1}
RULER_LIMIT=${RULER_LIMIT:-50}
RULER_LEN=${RULER_LEN:-8192}
EVAL_ARGS=${EVAL_ARGS:-}
TRAIN_ARGS=${TRAIN_ARGS:-}
TAG=${TAG:-}
TRAIN_TIME=${TRAIN_TIME:-5:00:00}
RULER_TIME=${RULER_TIME:-6:00:00}
SB=${SB:-}
if [ -n "${GPU:-}" ]; then SB="$SB --gres=gpu:$GPU:1"; fi
DEP=${DEP:-}
POOL="$HOME/orcd/pool/tinyml/kvb"
KV_POOL_DIR="$HOME/orcd/pool/tinyml"

# ---- run names: <base>_t<tokens>_s<seed><SFX>; same %g format as kvb_train.py's default names
T=$(printf '%g' "$TOKENS")
if [ -n "$EVAL_ARGS$TRAIN_ARGS" ] && [ -z "$TAG" ]; then
    die "EVAL_ARGS / TRAIN_ARGS change results: set TAG=<name> so they don't reuse the paper's runs"
fi
case "$TAG" in *[!A-Za-z0-9._+-]*) die "TAG may only contain letters, digits and . _ + -";; esac
MSFX=""                                                   # model + tag: fp16, post-hoc PQ, TaSQ
if [ "$MODEL" != "$DEFAULT_MODEL" ]; then MSFX="_$(basename "$MODEL" | tr 'A-Z.' 'a-zp')"; fi
if [ -n "$TAG" ]; then MSFX="${MSFX}_$TAG"; fi
SFX=$MSFX                                                 # + learning rate: trained runs
LRG=$(printf '%g' "$LR"); if [ "$LRG" != 1e-05 ]; then SFX="${SFX}_lr$LRG"; fi
RSFX=""                                                   # RULER settings: RULER file names only
if [ "$RULER_LIMIT" != 50 ]; then RSFX="${RSFX}_rl$RULER_LIMIT"; fi
if [ "$RULER_LEN" != 8192 ]; then RSFX="${RSFX}_len$RULER_LEN"; fi
PAPER_CONFIG=1; if [ -n "$SFX" ] || [ "$T" != 1.5e+07 ]; then PAPER_CONFIG=""; fi

TRAIN=(python scripts/kvb_train.py --model "$MODEL" --lr "$LR" $EVAL_ARGS $TRAIN_ARGS)
TASQ=(python scripts/tasq_bench.py --model "$MODEL" $EVAL_ARGS)
RUL=(python scripts/kvb_ruler.py --model "$MODEL" --limit "$RULER_LIMIT" --seq-len "$RULER_LEN")
if [ -n "${FORCE:-}" ]; then TRAIN+=(--force); TASQ+=(--force); RUL+=(--force); fi

record() { if [ -n "${JOBS_FILE:-}" ]; then echo "$1 $2" >> "$JOBS_FILE"; fi; }

sub() {  # sub <jobname> <time> [extra sbatch args...] -- <command...>
    local name=$1 time=$2; shift 2
    local extra=() hasdep=""; while [ "$1" != "--" ]; do
        local a=$1
        # merge the stage-wide $DEP into a job's own dependency (comma = both must hold)
        if [[ $a == --dependency=* ]]; then hasdep=1; [ -n "$DEP" ] && a="$a,$DEP"; fi
        extra+=("$a"); shift
    done; shift
    if [ -z "$hasdep" ] && [ -n "$DEP" ]; then extra+=("--dependency=$DEP"); fi
    local id
    if [ -n "${DRY:-}" ]; then
        echo "sbatch -J $name --time=$time ${extra[*]+"${extra[*]}"} $SB slurm/run.sbatch $*" >&2; id=DRY
    else
        # --kill-on-invalid-dep: if the job this depends on fails, cancel instead of pending forever
        id=$(sbatch --parsable -J "$name" --time="$time" --kill-on-invalid-dep=yes ${extra[@]+"${extra[@]}"} $SB slurm/run.sbatch "$@")
    fi
    record "$name" "$id"; echo "$id"
}
dep_on() { if [ "$1" != DRY ]; then echo "--dependency=afterok:$1"; fi; }  # usage: $(dep_on $id)

retire() {  # FORCE (not DRY): move existing results to results/kvb/previous/ before rerunning them, so a later
            # --resume can't mistake an old result for a new one, and nothing is lost if git isn't there
    if [ -z "${FORCE:-}" ] || [ -n "${DRY:-}" ]; then return 0; fi
    local f; for f in "$@"; do
        if [ -f "$f" ]; then mkdir -p results/kvb/previous; mv "$f" results/kvb/previous/; fi
    done
}

pair() {  # pair <run name> <time> <ruler target flags, "" = none> <command...>: the run, then RULER on it
    local name=$1 time=$2 target=$3; shift 3
    local id rid=-
    retire "results/kvb/$name.json"
    [ "$RULER" != 0 ] && [ -n "$target" ] && retire "results/kvb/ruler_$name$RSFX.json"
    id=$(sub "kvb-$name" "$time" -- "$@")
    if [ "$RULER" != 0 ] && [ -n "$target" ]; then
        rid=$(sub "kvb-ruler-$name" "$RULER_TIME" $(dep_on "$id") -- "${RUL[@]}" $target --name "$name$RSFX")
    fi
    echo "$name: run $id, ruler $rid"
}
ckpt() { echo "--ckpt $POOL/$1/bottleneck.pt"; }

case "${1:-}" in
prefetch)
    SB="" sub kvb-prefetch 1:00:00 -p mit_normal --gres=none --cpus-per-task=4 --mem=16G -- \
        python scripts/kvb_prefetch.py --model "$MODEL"
    ;;
smoke)
    sub kvb-smoke 0:45:00 -- bash -c '
        set -e
        python scripts/kvb_smoke.py
        python scripts/kvb_train.py --model '"$MODEL"' --quant fsq --ratio 16 --tokens 2e5 --n-c4 8 --n-wiki 4 --n-pg19 2 --name smoke_fsq --force
        python scripts/kvb_train.py --model '"$MODEL"' --quant vq  --ratio 16 --ds 4 --tokens 2e5 --n-c4 8 --n-wiki 4 --n-pg19 2 --name smoke_vq --force
        python scripts/kvb_ruler.py --model '"$MODEL"' --ckpt '"$POOL"'/smoke_vq/bottleneck.pt --limit 2 --name smoke_vq --force'
    ;;
select)
    SELSFX=$SFX; ST=$(printf '%g' "$SELECT_TOKENS"); if [ "$ST" != 3e+06 ]; then SELSFX="_t$ST$SFX"; fi
    ids=()
    for ds in 2 4; do
        name="sel_vq_r16_ds$ds$SELSFX"
        retire "results/kvb/$name.json"
        id=$(sub "kvb-$name" 3:00:00 -- "${TRAIN[@]}" --quant vq --ratio 16 --ds $ds --tokens "$SELECT_TOKENS" --name "$name")
        echo "$name: run $id"; [ "$id" != DRY ] && ids+=("$id")
    done
    # record the pick (lower C4 BPB) in results/kvb/select_decision.json once both runs have ended
    dep=(); if [ ${#ids[@]} -gt 0 ]; then dep=("--dependency=afterany:$(IFS=:; echo "${ids[*]}")"); fi
    id=$(SB="" sub "kvb-decide$SELSFX" 0:15:00 -p mit_normal --gres=none ${dep[@]+"${dep[@]}"} -- \
        env NO_SUBMIT=1 SEL_SFX="$SELSFX" bash slurm/kvb_after_select.sh)
    echo "decide: $id"
    ;;
main)
    DS=${2:-$DS}
    name="fp16$MSFX"
    pair "$name" 2:00:00 "" "${TRAIN[@]}" --fp16 --name "$name"
    if [ "$RULER" != 0 ]; then
        retire "results/kvb/ruler_$name$RSFX.json"
        echo "$name ruler: $(sub "kvb-ruler-$name" "$RULER_TIME" -- "${RUL[@]}" --fp16 --name "$name$RSFX")"
    fi
    for s in $SEEDS; do for r in $RATIOS; do for q in fsq vq; do
        args=(--quant $q --ratio $r --tokens "$TOKENS" --seed $s)
        if [ $q = vq ]; then name="vq_r${r}_ds${DS}_t${T}_s$s$SFX"; args+=(--ds $DS)
        else name="fsq_r${r}_t${T}_s$s$SFX"; fi
        pair "$name" "$TRAIN_TIME" "$(ckpt "$name")" "${TRAIN[@]}" "${args[@]}" --name "$name"
    done; done; done
    ;;
followup)  # PLAN.md "Follow-up runs": F1 width control, F2 VQ 8x ds=2, F3 second seed at 16x, F4 frozen codebook
    runs=(  # base | seed | flags
        "fsq_r16_L4|0|--quant fsq --ratio 16 --L 4"
        "vq_r8_ds2|0|--quant vq --ratio 8 --ds 2"
        "fsq_r16|1|--quant fsq --ratio 16"
        "vq_r16_ds4|1|--quant vq --ratio 16 --ds 4"
        "vq_r16_ds4_frozen|0|--quant vq --ratio 16 --ds 4 --freeze-codebook"
    )
    for r in "${runs[@]}"; do
        IFS='|' read -r base s flags <<< "$r"; read -ra args <<< "$flags"
        name="${base}_t${T}_s$s$SFX"
        pair "$name" "$TRAIN_TIME" "$(ckpt "$name")" "${TRAIN[@]}" "${args[@]}" --tokens "$TOKENS" --seed $s --name "$name"
    done
    ;;
posthoc)  # PLAN.md F5: unmodified model, k-means product VQ fit to its own [k; v], no training
    for r in $RATIOS; do
        name="pq_r${r}_s0$MSFX"
        pair "$name" 2:00:00 "$(ckpt "$name")" "${TRAIN[@]}" --quant pq --ratio $r --name "$name"
    done
    ;;
tasq)  # PLAN.md F7: TaSQ calibrated on C4, no fp16 window; g4b8 ~8x, g8b8 ~16x, g16b8 ~32x (g8b10: see extras)
    for cfg in "4 8" "8 8" "16 8"; do
        read -r g b <<< "$cfg"; name="tasq_g${g}b${b}_s0$MSFX"
        pair "$name" 3:00:00 "--tasq $POOL/$name/tasq.pt" "${TASQ[@]}" --g $g --bits $b --name "$name"
    done
    ;;
f6)  # PLAN.md F6: bigger chunks at fixed width (~1024) and 2 bits/dim: ds=6, C=4096, m=170 (2040/2048 bits)
    name="vq_r16_ds6_C4096_t${T}_s0$SFX"
    pair "$name" "$TRAIN_TIME" "" "${TRAIN[@]}" --quant vq --ratio 16 --ds 6 --C 4096 --tokens "$TOKENS" --name "$name"
    ;;
f11)  # PLAN.md F11: TPQ with FSQ's latent width, params and decode compute (16x). 32x is planned, not run.
    name="vq_r16_ds2_t${T}_s0$SFX"
    pair "$name" "$TRAIN_TIME" "$(ckpt "$name")" "${TRAIN[@]}" --quant vq --ratio 16 --ds 2 --tokens "$TOKENS" --name "$name"
    ;;
f12)  # PLAN.md F12: group size at fixed width 1024 and 2 bits per number (16x)
    for cfg in "1 4" "2 16"; do
        read -r ds C <<< "$cfg"; name="vq_r16_ds${ds}_C${C}_t${T}_s0$SFX"
        pair "$name" "$TRAIN_TIME" "$(ckpt "$name")" "${TRAIN[@]}" --quant vq --ratio 16 --ds $ds --C $C --tokens "$TOKENS" --name "$name"
    done
    ;;
extras)  # runs from PLAN.md that the paper doesn't use: F1 at 32x, TaSQ's published configuration (~12.7x)
    name="fsq_r32_L4_t${T}_s0$SFX"
    pair "$name" "$TRAIN_TIME" "$(ckpt "$name")" "${TRAIN[@]}" --quant fsq --ratio 32 --L 4 --tokens "$TOKENS" --name "$name"
    name="tasq_g8b10_s0$MSFX"
    pair "$name" 3:00:00 "--tasq $POOL/$name/tasq.pt" "${TASQ[@]}" --g 8 --bits 10 --name "$name"
    ;;
speed)  # paper Sec. 5.3 (Table "speed and memory", Fig. "time per output token") and the rounding check at the end
        # of Sec. 5.2: needs fsq_r16, fsq_r16_L4, vq_r16_ds4, tasq_g8b8. One L40S each, kernel launch settings
        # from the committed tune files.
    if [ -z "$PAPER_CONFIG" ]; then echo "speed: written for the paper's runs (default MODEL/TOKENS/LR, no TAG); skipping"; exit; fi
    TT=(python scripts/kvb_ttft_tpot.py --model "$MODEL" --contexts 2048,8192,32768 --batches 1,8,16,32 --caches prealloc
        --steps 32 --repeats 3 --ratio 16 --ds 4 --tasq-g 8 --tasq-bits 8 --require-trained --ckpt-dir "$POOL")
    out=results/kvb/speed/ttft_tpot_pool_l40s.json
    if [ -f "$out" ] && [ -z "${FORCE:-}" ]; then echo "speed: $out exists; skipping (FORCE=1 to redo)"
    else retire "$out"; echo "speed (uncompressed, TaSQ, FSQ 16, TPQ): $(SB="$SB --gres=gpu:l40s:1" sub kvb-speed 4:00:00 -- \
        "${TT[@]}" --methods fp16,tasq-pool,fsq-pool,tpq-pool --tune-file results/kvb/speed/real_tune_l40s.json --out "$out")"; fi
    out=results/kvb/speed/ttft_tpot_stage_fsq4_dot_tuned_l40s.json
    if [ -f "$out" ] && [ -z "${FORCE:-}" ]; then echo "speed: $out exists; skipping (FORCE=1 to redo)"
    else retire "$out"; echo "speed (FSQ 4 levels): $(SB="$SB --gres=gpu:l40s:1" sub kvb-speed-fsq4 2:00:00 -- \
        "${TT[@]}" --methods fsq-pool --fsq-tag _L4 --tune-file results/kvb/speed/real_tune_l40s_fsq4_dot.json --out "$out")"; fi
    # Sec. 5.2, last paragraph: the optimizations change only rounding. TPQ 16x through the reference path, the
    # kernel path and the streamed code cache: teacher-forced loss on C4 / WikiText-2 / PG-19, and RULER@8k.
    name="vq_r16_ds4_t${T}_s0"; F=(); [ -n "${FORCE:-}" ] && F=(--force)
    retire "results/kvb_struct/stream_quality_$name.json" results/kvb_struct/ruler_${name}_loop-{ref,fast,stream}.json
    echo "speed (loss, 3 decode paths): $(SB="$SB --gres=gpu:l40s:1" sub kvb-speed-loss 2:00:00 -- \
        python scripts/kvb_stream_quality.py --model "$MODEL" $(ckpt "$name") \
        --tune-file results/kvb/speed/real_tune_l40s.json --res-dir results/kvb_struct ${F[@]+"${F[@]}"})"
    echo "speed (RULER@8k, 3 decode paths): $(SB="$SB --gres=gpu:l40s:1" sub kvb-speed-ruler 4:00:00 -- \
        python scripts/kvb_ruler.py --model "$MODEL" $(ckpt "$name") --loop ref,fast,stream \
        --tune-file results/kvb/speed/real_tune_l40s.json --res-dir results/kvb_struct ${F[@]+"${F[@]}"})"
    ;;
kverr|sink|viz)
    if [ -z "$PAPER_CONFIG" ]; then echo "$1: written for the paper's runs (default MODEL/TOKENS/LR, no TAG); skipping"; exit; fi
    case $1 in
    kverr)  # PLAN.md F8: needs fsq_r16, vq_r16_ds4, vq_r16_ds4_frozen, pq_r16, tasq_g8b8
        out="$KV_POOL_DIR/kverr/kv_error.pt"; cmd=(scripts/kv_error_dump.py); time=1:30:00 ;;
    sink)   # PLAN.md F9: needs fsq_r{8,16,32}, vq_r16_ds4
        out=results/kvb/sink_fp16.json; cmd=(scripts/sink_fp16_eval.py); time=0:45:00 ;;
    viz)    # codebook figures: needs vq_r8_ds2, vq_r16_ds4, vq_r16_ds4_frozen, fsq_r8, pq_r8
        out="$KV_POOL_DIR/viz/codebook_viz.pt"; cmd=(scripts/codebook_viz_dump.py); time=0:45:00 ;;
    esac
    if [ -f "$out" ] && [ -z "${FORCE:-}" ]; then echo "$1: $out exists; skipping (FORCE=1 to redo)"; exit; fi
    case $out in results/*) retire "$out" ;; esac
    echo "$1: $(sub "kvb-$1" $time -- python "${cmd[@]}")"
    ;;
ruler)
    X=${2:?"usage: ruler <ckpt path | fp16>"}
    if [ "$X" = fp16 ]; then sub "kvb-ruler-fp16$MSFX" "$RULER_TIME" -- "${RUL[@]}" --fp16 --name "fp16$MSFX$RSFX"
    else n=$(basename "$(dirname "$X")"); sub "kvb-ruler-$n" "$RULER_TIME" -- "${RUL[@]}" --ckpt "$X" --name "$n$RSFX"; fi
    ;;
*)
    sed -n 2,36p "$0"; exit 1 ;;
esac
