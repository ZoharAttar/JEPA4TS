#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# Standalone (zero-shot) TimesFM 3.0 on the TEST set, one job per
# (dataset, horizon, mode), spread over GPUS. Look-back and horizons come from
# get_ds (96; ILI 36 with H 24..60) unless SEQ is set (e.g. SEQ=512).
# Uses the teacher cache when it exists (look-back 96), else runs live.
# Results -> result_timesfm_baseline.txt, tag TimesFM3_baseline_{ds}_{mode}_{seq}_{pred}
#
# Usage (tfm env):
#   GPUS="0 1 2 3" DATASETS="ETTh1 ETTh2 exchange_rate" MODES="ci mv" \
#     bash scripts/long_term_forecast/timesfm_baseline_eval.sh
# ═══════════════════════════════════════════════════════════════════════════

cd "$(dirname "$0")/../.."
_EV_GPUS="${GPUS:-${GPU:-0}}"
_EV_DATASETS="${DATASETS:-ETTh1 ETTh2 exchange_rate}"
source scripts/long_term_forecast/vts_pred_reg_multi.sh   # get_ds (no jobs launched)
GPUS="$_EV_GPUS"; DATASETS="$_EV_DATASETS"
MODES="${MODES:-ci mv}"
EV_LOG_DIR="${EV_LOG_DIR:-logs/timesfm_baseline_eval}"
RESULTS="${RESULTS:-result_timesfm_baseline.txt}"
mkdir -p "$EV_LOG_DIR"

jobs=()
for ds in $DATASETS; do
  IFS='|' read -r data root_path data_path enc_in seq hz P <<< "$(get_ds "$ds")" || exit 1
  T="${SEQ:-$seq}"
  for m in $MODES; do
    for pl in ${HORIZONS:-$hz}; do jobs+=("${ds}:${pl}:${T}:${m}"); done
  done
done

ev_one() {  # ds pl T mode gpu
  local ds=$1 pl=$2 T=$3 m=$4 gpu=$5
  local logf="$EV_LOG_DIR/${ds}_${m}_${T}_${pl}.log"
  echo "[gpu $gpu] START $ds $m pl$pl (look-back $T)"
  CUDA_VISIBLE_DEVICES=$gpu python -u utils/eval_timesfm_baseline.py \
    --dataset "$ds" --mode "$m" --seq_len "$T" --pred_len "$pl" \
    --results_file "$RESULTS" > "$logf" 2>&1 \
    && echo "[gpu $gpu] DONE  $ds $m pl$pl  ($(grep -m1 '^mse:' "$logf"))" \
    || echo "[gpu $gpu] FAIL  $ds $m pl$pl -> $logf"
}

gpu_arr=($GPUS); ngpu=${#gpu_arr[@]}
echo "TimesFM baseline jobs: ${#jobs[@]} across GPUs: $GPUS ; results -> $RESULTS"
for idx in "${!gpu_arr[@]}"; do
  gpu="${gpu_arr[$idx]}"
  ( j=$idx
    while [ $j -lt ${#jobs[@]} ]; do
      IFS=':' read -r ds pl T m <<< "${jobs[$j]}"; ev_one "$ds" "$pl" "$T" "$m" "$gpu"; j=$((j + ngpu))
    done ) &
done
wait
echo "All TimesFM baseline jobs finished. Results: $RESULTS"
