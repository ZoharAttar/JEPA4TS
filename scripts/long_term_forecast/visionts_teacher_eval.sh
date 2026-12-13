#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# Standalone (zero-shot) VisionTS++ MV on the TEST set, with exactly the teacher
# settings used by the regularizer:
#   lb96 : student look-back (96, ILI 36) and P from get_ds   (SOURCE=visionts teacher)
#   long : teacher look-back and P from get_long              (SOURCE=visionts_long teacher)
# One job per (dataset, horizon, setting), spread over GPUS. Results are appended to
# result_vts_teacher.txt, tagged VisionTSpp_baseline_{ds}_mv_{seq}_{pred}.
#
# Usage (zohar_env):
#   GPUS="0 1 2 3" DATASETS="electricity traffic national_illness" \
#     bash scripts/long_term_forecast/visionts_teacher_eval.sh
#   SETTINGS="lb96" ...   # only the look-back-96 teacher
# ═══════════════════════════════════════════════════════════════════════════

cd "$(dirname "$0")/../.."
_EV_GPUS="${GPUS:-${GPU:-0}}"
_EV_DATASETS="${DATASETS:-electricity traffic national_illness}"
source scripts/long_term_forecast/vts_pred_reg_multi.sh   # get_ds / get_long (no jobs launched)
GPUS="$_EV_GPUS"; DATASETS="$_EV_DATASETS"
SETTINGS="${SETTINGS:-lb96 long}"
EV_LOG_DIR="${EV_LOG_DIR:-logs/visionts_teacher_eval}"
RESULTS="${RESULTS:-result_vts_teacher.txt}"
mkdir -p "$EV_LOG_DIR"

jobs=()
for ds in $DATASETS; do
  IFS='|' read -r data root_path data_path enc_in seq hz P <<< "$(get_ds "$ds")" || exit 1
  for st in $SETTINGS; do
    if [ "$st" = "long" ]; then
      get_long "$ds" >/dev/null 2>&1 || { echo "skip long for $ds (no teacher setting)"; continue; }
      IFS='|' read -r T TP <<< "$(get_long "$ds")"
    else
      T=$seq; TP=$P
    fi
    for pl in ${HORIZONS:-$hz}; do jobs+=("${ds}:${pl}:${T}:${TP}"); done
  done
done

ev_one() {  # ds pl T P gpu
  local ds=$1 pl=$2 T=$3 P=$4 gpu=$5
  local logf="$EV_LOG_DIR/${ds}_mv_${T}_P${P}_${pl}.log"
  echo "[gpu $gpu] START $ds pl$pl (look-back $T, P=$P)"
  CUDA_VISIBLE_DEVICES=$gpu python -u utils/eval_visionts_baseline.py \
    --dataset "$ds" --mode mv --seq_len "$T" --pred_len "$pl" --periodicity "$P" \
    --ckpt_dir "$CKPT_DIR" --results_file "$RESULTS" > "$logf" 2>&1 \
    && echo "[gpu $gpu] DONE  $ds pl$pl T$T  ($(grep -m1 '^mse:' "$logf"))" \
    || echo "[gpu $gpu] FAIL  $ds pl$pl T$T -> $logf"
}

gpu_arr=($GPUS); ngpu=${#gpu_arr[@]}
echo "Teacher eval jobs: ${#jobs[@]} across GPUs: $GPUS ; results -> $RESULTS"
for idx in "${!gpu_arr[@]}"; do
  gpu="${gpu_arr[$idx]}"
  ( j=$idx
    while [ $j -lt ${#jobs[@]} ]; do
      IFS=':' read -r ds pl T P <<< "${jobs[$j]}"; ev_one "$ds" "$pl" "$T" "$P" "$gpu"; j=$((j + ngpu))
    done ) &
done
wait
echo "All teacher eval jobs finished. Results: $RESULTS"
