#!/bin/bash
# Overnight chain (2026-12-13): the parameter-matched FSQ (4 levels, 1,024 latents) and FSQ with the structured key
# decoder through every speed stage, quality through the code cache, and a 5x training budget for FSQ and TPQ.
#
#   slurm/kvb_overnight.sh          DRY=1 slurm/kvb_overnight.sh  (print only)
#   SMOKE=<job id> T_F4=<job id> SKIP_BUDGET=1 slurm/kvb_overnight.sh   resubmit the rest behind existing jobs
# The smoke gate was later extended (torch-ops reference runs, kvb_overnight_check.py); the job that passed it
# is kvb-on-smoke2 in logs/overnight.ids.
#
# Lower --nice runs first among my pending jobs. Everything that uses new kernel code waits for the smoke job.
# Job ids are appended to logs/overnight.ids.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/kvb_struct results/kvb_budget results/kvb_smoke
POOL="$HOME/orcd/pool/tinyml/kvb"
BAD=${BAD:-node3101,node2433,node5802-c1}
SP=results/kvb/speed
TUNE="$SP/real_tune_l40s.json"; DOT="$SP/real_tune_l40s_path_dot2.json"; BAND="$SP/real_tune_l40s_band2.json"
GRID="--batches 1,8,16,32 --caches prealloc --require-trained"

sub() {  # sub <jobname> <time> <nice> <dependency or -> -- <command...>
    local name=$1 time=$2 nice=$3 dep=$4; shift 5
    local extra=(); [ "$dep" != "-" ] && extra+=(--dependency="$dep")
    if [ -n "${DRY:-}" ]; then echo "sbatch -J $name --time=$time --nice=$nice ${extra[*]:-} :: $*" >&2; echo "DRY$RANDOM"
    else
        local id; id=$(sbatch --parsable -J "$name" --time="$time" --nice="$nice" --gres=gpu:l40s:1 --exclude="$BAD" "${extra[@]}" slurm/run.sbatch "$@")
        echo "$name $id" >> logs/overnight.ids; echo "$id"
    fi
}
ok() { local IFS=:; echo "afterok:$*"; }

# ---- smoke: every new code path on tiny runs (a few training steps; code test only, not results)
SM="--tokens 2e5 --no-eval-init --evals c4 --n-c4 4 --res-dir results/kvb_smoke --force"
if [ -n "${SMOKE:-}" ]; then smoke=$SMOKE; else
smoke=$(sub kvb-on-smoke 1:15:00 0 - -- bash -c "
    set -e
    python scripts/kvb_train.py --quant fsq --ratio 16 --L 4 $SM --name smoke_fsq_r16_L4_t1.5e+07_s0_repro
    python scripts/kvb_train.py --quant fsq --ratio 16 --L 4 --key-dec band $SM --name smoke_fsq_r16_L4_t1.5e+07_s0_kband
    python scripts/kvb_train.py --quant fsq --ratio 16 --key-dec commute $SM --name smoke_fsq_r16_t1.5e+07_s0_kcommute
    T='--contexts 2048 --batches 1,8 --caches prealloc --require-trained --run-prefix smoke_'
    python scripts/kvb_ttft_tpot.py \$T --fsq-tag _L4 --run-suffix _repro --tune-file $TUNE --methods fsq-real,fsq-pool --out results/kvb_smoke/ttft_fsq4_matmul.json
    python scripts/kvb_ttft_tpot.py \$T --fsq-tag _L4 --run-suffix _repro --tune-file $DOT --methods fsq-pool --out results/kvb_smoke/ttft_fsq4_dot.json
    python scripts/kvb_ttft_tpot.py \$T --fsq-tag _L4 --run-suffix _kband --tune-file $BAND --methods fsq-pool --out results/kvb_smoke/ttft_fsq4_kband.json
    python scripts/kvb_ttft_tpot.py \$T --run-suffix _kcommute --tune-file $BAND --methods fsq-pool --out results/kvb_smoke/ttft_fsq16_kcommute.json
    python scripts/kvb_ttft_tpot.py --contexts 2048 --batches 1,8 --caches prealloc --require-trained --run-suffix _repro --tune-file $TUNE --methods fsq-real,fsq-pool,tpq-pool --out results/kvb_smoke/ttft_old_paths.json
    python scripts/kvb_overnight_check.py smoke
    Q='--n-c4 8 --n-wiki 4 --n-pg19 2 --res-dir results/kvb_smoke --force'
    python scripts/kvb_stream_quality.py --ckpt $POOL/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt \$Q --tune-file $TUNE
    python scripts/kvb_stream_quality.py --ckpt $POOL/smoke_fsq_r16_L4_t1.5e+07_s0_kband/bottleneck.pt \$Q --tune-file $BAND
    python scripts/kvb_stream_quality.py --tasq $POOL/tasq_g8b8_s0_repro/tasq.pt \$Q --tune-file $TUNE
    python scripts/kvb_ruler.py --ckpt $POOL/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt --tasks niah_single_1,ruler_qa_squad --limit 2 --loop ref,fast,stream --tune-file $TUNE --res-dir results/kvb_smoke --name smoke_tpq --force
")
fi
echo "smoke $smoke"

# ---- training (15M tokens, same recipe). The free 4-level FSQ uses no new code, so it does not wait.
R="--res-dir results/kvb_struct"
t_f4=${T_F4:-}; [ -n "$t_f4" ] || t_f4=$(sub kvb-on-fsq4 1:15:00 0 - -- python scripts/kvb_train.py --quant fsq --ratio 16 --L 4 --name fsq_r16_L4_t1.5e+07_s0_repro $R)
t_f16b=$(sub kvb-on-fsq16-kband 1:15:00 10 "$(ok $smoke)" -- python scripts/kvb_train.py --quant fsq --ratio 16 --key-dec band --name fsq_r16_t1.5e+07_s0_kband $R)
t_f4b=$(sub kvb-on-fsq4-kband 1:15:00 10 "$(ok $smoke)" -- python scripts/kvb_train.py --quant fsq --ratio 16 --L 4 --key-dec band --name fsq_r16_L4_t1.5e+07_s0_kband $R)
t_f16c=$(sub kvb-on-fsq16-kcommute 1:15:00 15 "$(ok $smoke)" -- python scripts/kvb_train.py --quant fsq --ratio 16 --key-dec commute --name fsq_r16_t1.5e+07_s0_kcommute $R)
t_f4c=$(sub kvb-on-fsq4-kcommute 1:15:00 15 "$(ok $smoke)" -- python scripts/kvb_train.py --quant fsq --ratio 16 --L 4 --key-dec commute --name fsq_r16_L4_t1.5e+07_s0_kcommute $R)
echo "train: fsq4 $t_f4, fsq16-kband $t_f16b, fsq4-kband $t_f4b, fsq16-kcommute $t_f16c, fsq4-kcommute $t_f4c"

# ---- speed: the stage grid (time to first token, time per output token, peak memory)
s_f4=$(sub kvb-on-speed-fsq4 1:00:00 20 "$(ok $smoke $t_f4)" -- bash -c "
    set -e
    python scripts/kvb_ttft_tpot.py $GRID --fsq-tag _L4 --run-suffix _repro --tune-file $TUNE --methods fsq-real,fsq-pool --out $SP/ttft_tpot_stage_fsq4_matmul_l40s.json
    python scripts/kvb_ttft_tpot.py $GRID --fsq-tag _L4 --run-suffix _repro --tune-file $DOT --methods fsq-pool --out $SP/ttft_tpot_stage_fsq4_dot_l40s.json")
s_f16=$(sub kvb-on-speed-fsq16 0:30:00 20 "$(ok $smoke)" -- python scripts/kvb_ttft_tpot.py $GRID --run-suffix _repro --tune-file $TUNE --methods fsq-pool --out $SP/ttft_tpot_stage_matmul2_l40s.json)
s_ids="$s_f4 $s_f16"
for spec in "16::kband:$t_f16b" "4:_L4:kband:$t_f4b" "16::kcommute:$t_f16c" "4:_L4:kcommute:$t_f4c"; do
    IFS=: read -r lv tag kd dep <<< "$spec"
    id=$(sub kvb-on-speed-fsq$lv-$kd 0:30:00 20 "$(ok $smoke $dep)" -- python scripts/kvb_ttft_tpot.py $GRID ${tag:+--fsq-tag $tag} --run-suffix _$kd --tune-file $BAND --methods fsq-pool --out $SP/ttft_tpot_stage_fsq${lv}_${kd}_l40s.json)
    s_ids="$s_ids $id"
done
echo "speed: $s_ids"

# ---- quality through the code cache: C4, WikiText-2, PG-19 tails (reference / kernels / streamed)
q_old=$(sub kvb-on-streamq-old 2:00:00 20 "$(ok $smoke)" -- bash -c "
    set -e
    python scripts/kvb_stream_quality.py --ckpt $POOL/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt --tune-file $TUNE
    python scripts/kvb_stream_quality.py --ckpt $POOL/fsq_r16_t1.5e+07_s0_repro/bottleneck.pt --tune-file $TUNE
    python scripts/kvb_stream_quality.py --tasq $POOL/tasq_g8b8_s0_repro/tasq.pt --tune-file $TUNE
    python scripts/kvb_stream_quality.py --ckpt $POOL/vq_r16_ds4_t1.5e+07_s0_kband/bottleneck.pt --tune-file $BAND
    python scripts/kvb_stream_quality.py --ckpt $POOL/vq_r16_ds4_t1.5e+07_s0_kcommute/bottleneck.pt --tune-file $BAND")
q_f4=$(sub kvb-on-streamq-fsq4 0:45:00 25 "$(ok $smoke $t_f4)" -- python scripts/kvb_stream_quality.py --ckpt $POOL/fsq_r16_L4_t1.5e+07_s0_repro/bottleneck.pt --tune-file $TUNE)
q_f16b=$(sub kvb-on-streamq-fsq16-kband 0:45:00 25 "$(ok $smoke $t_f16b)" -- python scripts/kvb_stream_quality.py --ckpt $POOL/fsq_r16_t1.5e+07_s0_kband/bottleneck.pt --tune-file $BAND)
q_f4b=$(sub kvb-on-streamq-fsq4-kband 0:45:00 25 "$(ok $smoke $t_f4b)" -- python scripts/kvb_stream_quality.py --ckpt $POOL/fsq_r16_L4_t1.5e+07_s0_kband/bottleneck.pt --tune-file $BAND)
echo "stream quality: $q_old $q_f4 $q_f16b $q_f4b"

# ---- RULER through the code cache (own loop, one sequence at a time): reference / kernels / streamed
l_tpq=$(sub kvb-on-rulerloop-tpq 4:30:00 30 "$(ok $smoke)" -- python scripts/kvb_ruler.py --ckpt $POOL/vq_r16_ds4_t1.5e+07_s0_repro/bottleneck.pt --loop ref,fast,stream --tune-file $TUNE $R)
l_fsq=$(sub kvb-on-rulerloop-fsq16 4:30:00 30 "$(ok $smoke)" -- python scripts/kvb_ruler.py --ckpt $POOL/fsq_r16_t1.5e+07_s0_repro/bottleneck.pt --loop ref,fast,stream --tune-file $TUNE $R)
echo "ruler loop: tpq $l_tpq, fsq16 $l_fsq"

# ---- RULER, the poster's protocol, for the structured FSQ decoders (band; commute gets C4 / WikiText / PG-19 only)
r_f16b=$(sub kvb-on-ruler-fsq16-kband 2:45:00 40 "$(ok $t_f16b)" -- python scripts/kvb_ruler.py --ckpt $POOL/fsq_r16_t1.5e+07_s0_kband/bottleneck.pt $R)
r_f4b=$(sub kvb-on-ruler-fsq4-kband 2:45:00 40 "$(ok $t_f4b)" -- python scripts/kvb_ruler.py --ckpt $POOL/fsq_r16_L4_t1.5e+07_s0_kband/bottleneck.pt $R)
echo "ruler: fsq16-kband $r_f16b, fsq4-kband $r_f4b"

# ---- training budget: FSQ (16 levels) and TPQ with 5x the tokens (75M), same recipe, then RULER
B="--res-dir results/kvb_budget"
if [ -z "${SKIP_BUDGET:-}" ]; then
b_fsq=$(sub kvb-on-fsq-75m 4:45:00 50 - -- python scripts/kvb_train.py --quant fsq --ratio 16 --tokens 75e6 $B)
b_tpq=$(sub kvb-on-tpq-75m 4:45:00 50 - -- python scripts/kvb_train.py --quant vq --ratio 16 --ds 4 --tokens 75e6 $B)
rb_fsq=$(sub kvb-on-ruler-fsq-75m 2:45:00 60 "$(ok $b_fsq)" -- python scripts/kvb_ruler.py --ckpt $POOL/fsq_r16_t7.5e+07_s0/bottleneck.pt $B)
rb_tpq=$(sub kvb-on-ruler-tpq-75m 2:45:00 60 "$(ok $b_tpq)" -- python scripts/kvb_ruler.py --ckpt $POOL/vq_r16_ds4_t7.5e+07_s0/bottleneck.pt $B)
echo "budget: fsq $b_fsq -> ruler $rb_fsq, tpq $b_tpq -> ruler $rb_tpq"
fi

# ---- Transformer-FSQ's decode-throughput protocol for FSQ with the structured key decoder
p_f16b=$(sub kvb-on-proto-fsq16-kband 1:30:00 60 "$(ok $smoke $t_f16b)" -- python scripts/kvb_paper_protocol.py --mode decode --methods fsq-pool:run_suffix=_kband --tune-file $BAND --out $SP/protocol_fsq16_kband_l40s.json)
echo "protocol: $p_f16b"
