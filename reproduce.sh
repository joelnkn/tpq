#!/bin/bash
# One-button reproduction of the TPQ vs FSQ KV-cache study (PLAN.md): every result the paper uses.
#
#   ./reproduce.sh [results]       # rebuild every summary, table and figure from results/kvb/*.json (CPU, ~1 min, any machine)
#   ./reproduce.sh check           # CPU smoke tests with tiny random models (~30 s)
#   ./reproduce.sh experiments [options]   # Engaging only: submit the study as one Slurm dependency graph,
#                                          # ending in a CPU job that runs `./reproduce.sh results`
#   ./reproduce.sh --help          # this text
#
# experiments options (defaults run exactly what the paper uses; ~55 GPU-hours from scratch):
#   --stages LIST        comma-separated stages. Default (the paper): smoke,main,followup,posthoc,tasq,f6,viz,speed
#                        Also available (not in the paper): select,f11,f12,kverr,sink,extras
#                        Prefetch and the final report always run.
#   --model NAME         HF model id                          (Qwen/Qwen3-0.6B-Base)
#   --tokens N           training tokens per run              (15e6)
#   --lr X               peak learning rate                   (1e-5)
#   --ratios LIST        compression ratios for main, posthoc (8,16,32)
#   --seeds LIST         seeds for the main grid              (0)
#   --ds N               TPQ group size in the main grid      (4)
#   --select-tokens N    tokens per group-size selection run  (3e6)
#   --no-ruler           skip every RULER job
#   --ruler-limit N      RULER items per task                 (50)
#   --ruler-len N        RULER context length                 (8192)
#   --eval-args "..."    extra eval flags, e.g. "--n-c4 32 --evals c4"         (needs --tag)
#   --train-args "..."   extra kvb_train.py flags, e.g. "--micro-bs 2 --accum 8" (needs --tag)
#   --tag NAME           suffix for every run name, to keep a variant's results apart
#   --gpu TYPE           pin a GPU type, e.g. h200            (any free GPU)
#   --train-time T / --ruler-time T   Slurm time limits per job (5:00:00 / 6:00:00)
#   --resume             skip runs whose results already exist (default: rerun everything)
#   --dry-run            print the sbatch commands, submit nothing
#
# By default every run is redone from scratch and overwrites the committed results/kvb/*.json, so
# `git diff results` compares the rerun with ours. --resume continues an interrupted rerun:
# runs whose results exist exit in seconds. A non-default model or learning
# rate (or a --tag) is added to the run names, so a variant never reuses or overwrites the paper's runs.
# Variants show up in results/kvb/SUMMARY.md ("All runs"); the paper tables, the speed runs and the
# viz / kverr / sink analyses cover the paper's configuration only. Each option is also an environment variable of
# slurm/kvb_submit.sh (e.g. TOKENS=3e6), for submitting one stage by hand.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-results}; [ $# -gt 0 ] && shift
POOL_DIR=${KV_POOL:-$HOME/orcd/pool/tinyml}

py() {
    if [ -x .venv/bin/python ]; then .venv/bin/python "$@"            # project venv (Engaging: sbatch slurm/sync.sbatch)
    elif [ "$(uname -s)" = Linux ]; then uv run --frozen python "$@"  # builds .venv from uv.lock
    else  # uv.lock pins CUDA torch (Linux only); elsewhere use a throwaway CPU env with what the CPU steps import
        uv run --no-project --no-config --python 3.11 --with torch --with transformers --with datasets --with accelerate \
            --with pandas --with matplotlib --with scipy --with tqdm python "$@"
    fi
}
step() { printf '\n== %s\n' "$*"; }

case "$MODE" in
results)
    step "Summary with paired CIs and each pre-registered rule -> results/kvb/SUMMARY.md"
    py scripts/kvb_report.py
    step "Quality tables -> results/TABLES.md, results/tables/*.tex"
    py scripts/paper_tables.py
    step "Figures (rate, method) -> results/figures/"
    py scripts/paper_figures.py
    step "Speed and memory table and figure, rounding check -> results/SPEED.md, results/tables/speed.tex, results/figures/speed.*"
    py scripts/speed_tables.py
    step "Training curves -> results/kvb/figures/train_*.png"
    py scripts/plot_train_curves.py
    # These two read GPU dumps that live in the pool, not in git (made by the experiments mode).
    if [ -f "$POOL_DIR/kverr/kv_error.pt" ]; then
        step "F8 K/V error figures -> results/kvb/figures/kverr_*.png, kv_error_summary.json"
        py scripts/kv_error_figures.py "$POOL_DIR/kverr/kv_error.pt"
    else
        step "SKIP F8 figures: $POOL_DIR/kverr/kv_error.pt not found (committed copies kept)"
    fi
    if [ -f "$POOL_DIR/viz/codebook_viz.pt" ]; then
        step "Codebook and motivation figures -> results/figures/codebooks_*, motivation*"
        KV_POOL="$POOL_DIR" py scripts/codebook_figures.py
    else
        step "SKIP codebook figures: $POOL_DIR/viz/codebook_viz.pt not found (committed copies kept)"
    fi
    step "Done. Paper tables: results/TABLES.md and results/SPEED.md; every comparison with CIs: results/kvb/SUMMARY.md."
    ;;

check)
    step "Bottleneck (FSQ / TPQ / post-hoc PQ) on a tiny random Qwen3"
    py scripts/kvb_smoke.py
    step "TaSQ port"
    py scripts/tasq_smoke.py
    ;;

experiments)
    STAGES=smoke,main,followup,posthoc,tasq,f6,viz,speed
    RESUME=""
    need() { [ $# -ge 2 ] || { echo "reproduce.sh: $1 needs a value" >&2; exit 2; }; }
    while [ $# -gt 0 ]; do
        case $1 in
        --stages)        need "$@"; STAGES=$2; shift ;;
        --model)         need "$@"; export MODEL=$2; shift ;;
        --tokens)        need "$@"; export TOKENS=$2; shift ;;
        --lr)            need "$@"; export LR=$2; shift ;;
        --ratios)        need "$@"; export RATIOS=$2; shift ;;
        --seeds)         need "$@"; export SEEDS=$2; shift ;;
        --ds)            need "$@"; export DS=$2; shift ;;
        --select-tokens) need "$@"; export SELECT_TOKENS=$2; shift ;;
        --no-ruler)      export RULER=0 ;;
        --ruler-limit)   need "$@"; export RULER_LIMIT=$2; shift ;;
        --ruler-len)     need "$@"; export RULER_LEN=$2; shift ;;
        --eval-args)     need "$@"; export EVAL_ARGS=$2; shift ;;
        --train-args)    need "$@"; export TRAIN_ARGS=$2; shift ;;
        --tag)           need "$@"; export TAG=$2; shift ;;
        --gpu)           need "$@"; export GPU=$2; shift ;;
        --train-time)    need "$@"; export TRAIN_TIME=$2; shift ;;
        --ruler-time)    need "$@"; export RULER_TIME=$2; shift ;;
        --resume)        RESUME=1 ;;
        --dry-run)       export DRY=1 ;;
        *) echo "reproduce.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
        esac
        shift
    done
    for st in ${STAGES//,/ }; do
        case ,smoke,main,followup,posthoc,tasq,f6,viz,speed,select,f11,f12,kverr,sink,extras, in *",$st,"*) ;;
        *) echo "reproduce.sh: unknown stage '$st' (see --help)" >&2; exit 2 ;; esac
    done
    if [ -n "${EVAL_ARGS:-}${TRAIN_ARGS:-}" ] && [ -z "${TAG:-}" ]; then
        echo "reproduce.sh: --eval-args / --train-args change results; add --tag NAME to keep them apart" >&2; exit 2
    fi
    if [ -z "$RESUME" ]; then export FORCE=1; else unset FORCE; fi
    want() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
    if ! command -v sbatch >/dev/null 2>&1 && [ -z "${DRY:-}" ]; then
        echo "sbatch not found: 'experiments' runs on the Engaging cluster (--dry-run to preview)." >&2; exit 1
    fi
    mkdir -p logs
    export JOBS_FILE="logs/reproduce-$(date +%Y%m%d-%H%M%S).jobs"; : > "$JOBS_FILE"
    S=slurm/kvb_submit.sh
    jid() { awk -v n="$1" '$1 == n {print $2}' "$JOBS_FILE" | tail -1; }
    deps() {  # deps <jobname>... -> "afterok:id:id" (empty if none were submitted, e.g. a dry run)
        local ids=() n i; for n in "$@"; do i=$(jid "$n"); [ -n "$i" ] && [ "$i" != DRY ] && ids+=("$i"); done
        [ ${#ids[@]} -gt 0 ] && (IFS=:; echo "afterok:${ids[*]}") || true
    }
    or_dep() { local d; d=$(deps "$@"); echo "${d:-$DEP}"; }  # the checkpoints' jobs, else the stage-wide gate
    echo "settings: model=${MODEL:-Qwen/Qwen3-0.6B-Base} tokens=${TOKENS:-15e6} lr=${LR:-1e-5} ratios=${RATIOS:-8,16,32}" \
         "seeds=${SEEDS:-0} ds=${DS:-4} ruler=${RULER:-1} tag=${TAG:-none} stages=$STAGES" \
         "mode=$([ -n "$RESUME" ] && echo 'resume (skip existing results)' || echo 'fresh (rerun and overwrite everything)')"

    step "Prefetch model and datasets (CPU)"
    $S prefetch
    export DEP; DEP=$(deps kvb-prefetch)
    if want smoke; then
        step "Smoke test (GPU); everything below waits for it and is cancelled if it fails"
        $S smoke
        DEP=$(deps kvb-smoke)
    fi
    if want select; then step "Group-size selection (ds=2 vs 4 at 16x) and its recorded decision"; $S select; fi
    if want main; then step "Main grid: fp16 + FSQ and TPQ x ratios x seeds, each followed by RULER"; $S main; fi
    for st in followup posthoc tasq f6 f11 f12 extras; do
        if want $st; then step "Stage $st"; $S $st; fi
    done
    # jobs that read finished checkpoints wait for the runs that make them
    T=t1.5e+07_s0
    if want viz; then step "Codebook / motivation figure data"
        DEP=$(or_dep kvb-vq_r8_ds2_$T kvb-vq_r16_ds4_$T kvb-vq_r16_ds4_frozen_$T kvb-fsq_r8_$T kvb-pq_r8_s0) $S viz; fi
    if want speed; then step "Speed and memory at 16x, and the decode-path quality check (one L40S per job)"
        DEP=$(or_dep kvb-fsq_r16_$T kvb-fsq_r16_L4_$T kvb-vq_r16_ds4_$T kvb-tasq_g8b8_s0) $S speed; fi
    if want kverr; then step "F8 K/V error dump"
        DEP=$(or_dep kvb-fsq_r16_$T kvb-vq_r16_ds4_$T kvb-vq_r16_ds4_frozen_$T kvb-pq_r16_s0 kvb-tasq_g8b8_s0) $S kverr; fi
    if want sink; then step "F9 fp16-sink eval"
        DEP=$(or_dep kvb-fsq_r8_$T kvb-fsq_r16_$T kvb-fsq_r32_$T kvb-vq_r16_ds4_$T) $S sink; fi

    step "Report: ./reproduce.sh results once every job above has ended (CPU)"
    all=$(awk '$2 != "DRY" {print $2}' "$JOBS_FILE" | paste -sd: -)
    if [ -n "$all" ] && [ -z "${DRY:-}" ]; then
        id=$(sbatch --parsable -J kvb-report -p mit_normal --gres=none --cpus-per-task=4 --mem=16G --time=0:30:00 \
            --dependency="afterany:$all" slurm/run.sbatch bash reproduce.sh results)
        echo "kvb-report $id" >> "$JOBS_FILE"
        n=$(wc -l < "$JOBS_FILE" | tr -d ' ')
        printf '\nSubmitted %s jobs (list: %s). Watch with: squeue --me\n' "$n" "$JOBS_FILE"
        echo "When kvb-report ($id) finishes, results/TABLES.md, results/SPEED.md and results/figures/ are current."
    else echo "sbatch -J kvb-report ... --dependency=afterany:<all> slurm/run.sbatch bash reproduce.sh results" >&2; fi
    ;;

-h|--help|help)
    sed -n 2,37p "$0" | sed 's/^# \{0,1\}//' ;;
*)
    sed -n 2,37p "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
