#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# Precompute the input-only MSTL forecast teacher (SOURCE=mstl_fc), CPU only.
# One cache per dataset serves every horizon. Context / stride / periods come from
# the same settings the training runner uses (MSTL_CONTEXT, MSTL_STRIDE, get_mstl).
#
# Usage (zohar_env):
#   DATASETS="ETTh1 ETTh2 exchange_rate" bash scripts/long_term_forecast/precompute_mstl_fc.sh
#   MSTL_STRIDE=8 DATASETS="electricity" bash scripts/long_term_forecast/precompute_mstl_fc.sh
#   MSTL_CONTEXT=student ...    # MSTL sees only the student's 96 steps
# ═══════════════════════════════════════════════════════════════════════════

cd "$(dirname "$0")/../.."
_PM_DATASETS="${DATASETS:-ETTh1 ETTh2 exchange_rate}"
source scripts/long_term_forecast/vts_pred_reg_multi.sh   # get_ds / get_mstl / mstl_fc_context
DATASETS="$_PM_DATASETS"
WORKERS="${WORKERS:-$(nproc)}"
PM_LOG_DIR="${PM_LOG_DIR:-logs/precompute_mstl_fc}"
mkdir -p "$PM_LOG_DIR"

for ds in $DATASETS; do
  IFS='|' read -r data root_path data_path enc_in seq hz P <<< "$(get_ds "$ds")" || exit 1
  mp="$(get_mstl "$ds")" || continue
  T="$(mstl_fc_context "$ds" "$seq")"
  fp16=""; [ "$enc_in" -gt 100 ] && fp16="--save_fp16"
  logf="$PM_LOG_DIR/${ds}_T${T}_s${MSTL_STRIDE}.log"
  echo "START $ds  (seq $seq, context $T, periods $mp, stride $MSTL_STRIDE, workers $WORKERS)"
  python -u utils/precompute_mstl_forecast.py --dataset "$ds" --periods "$mp" --seq_len "$seq" \
    --context "$T" --stride "$MSTL_STRIDE" --workers "$WORKERS" $fp16 > "$logf" 2>&1 \
    && echo "DONE  $ds  ($(grep -m1 '^Saved' "$logf"))" || echo "FAIL  $ds -> $logf"
done
