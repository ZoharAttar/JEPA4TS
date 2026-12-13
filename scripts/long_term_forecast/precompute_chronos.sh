#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# Precompute Chronos teacher caches (train split) for SOURCE=chronos / chronos_mv.
# One job per (dataset, horizon, mode), spread over GPUS. Horizons from get_ds.
#
# Usage (env with chronos-forecasting):
#   GPUS="0 1 2 3" DATASETS="ETTh1 ETTh2 exchange_rate" MODES="ci mv" \
#     bash scripts/long_term_forecast/precompute_chronos.sh
#   CHRONOS_MODEL=chronos-3-base ...      # default chronos-2
# ═══════════════════════════════════════════════════════════════════════════

cd "$(dirname "$0")/../.."
_PC_GPUS="${GPUS:-${GPU:-0}}"
_PC_DATASETS="${DATASETS:-ETTh1 ETTh2 exchange_rate}"
_PC_MODEL="${CHRONOS_MODEL:-chronos-2}"
source scripts/long_term_forecast/vts_pred_reg_multi.sh   # get_ds (no jobs launched)
GPUS="$_PC_GPUS"; DATASETS="$_PC_DATASETS"; CHRONOS_MODEL="$_PC_MODEL"
MODES="${MODES:-ci mv}"
PC_LOG_DIR="${PC_LOG_DIR:-logs/precompute_chronos}"
mkdir -p "$PC_LOG_DIR"

jobs=()
for ds in $DATASETS; do
  IFS='|' read -r data root_path data_path enc_in seq hz P <<< "$(get_ds "$ds")" || exit 1
  for m in $MODES; do
    for pl in ${HORIZONS:-$hz}; do jobs+=("${ds}:${pl}:${seq}:${m}:${enc_in}"); done
  done
done

pc_one() {  # ds pl seq mode enc_in gpu
  local ds=$1 pl=$2 seq=$3 m=$4 enc=$5 gpu=$6 fp16=""
  [ "$enc" -gt 100 ] && fp16="--save_fp16"
  local logf="$PC_LOG_DIR/${CHRONOS_MODEL}_${ds}_${m}_${pl}.log"
  echo "[gpu $gpu] START $ds $m pl$pl"
  CUDA_VISIBLE_DEVICES=$gpu python -u utils/precompute_chronos_forecast.py \
    --dataset "$ds" --mode "$m" --seq_len "$seq" --pred_len "$pl" \
    --model "amazon/$CHRONOS_MODEL" $fp16 > "$logf" 2>&1 \
    && echo "[gpu $gpu] DONE  $ds $m pl$pl" || echo "[gpu $gpu] FAIL  $ds $m pl$pl -> $logf"
}

gpu_arr=($GPUS); ngpu=${#gpu_arr[@]}
echo "Chronos precompute jobs: ${#jobs[@]} across GPUs: $GPUS (model $CHRONOS_MODEL)"
for idx in "${!gpu_arr[@]}"; do
  gpu="${gpu_arr[$idx]}"
  ( j=$idx
    while [ $j -lt ${#jobs[@]} ]; do
      IFS=':' read -r ds pl seq m enc <<< "${jobs[$j]}"; pc_one "$ds" "$pl" "$seq" "$m" "$enc" "$gpu"; j=$((j + ngpu))
    done ) &
done
wait
echo "All Chronos precompute jobs finished."
