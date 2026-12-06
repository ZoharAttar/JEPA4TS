#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# Precompute the MSTL (trend + seasonal) regularizer target, one job per dataset,
# CPU only (no GPU). Run in zohar_env BEFORE training with SOURCE=mstl.
# Periods come from get_mstl() in vts_pred_reg_multi.sh; one decomposition per
# dataset serves all horizons.
#
# Usage:
#   DATASETS="ETTh1 ETTh2 exchange_rate" bash scripts/long_term_forecast/precompute_mstl.sh
#   WORKERS=32 DATASETS="electricity" bash ...   # processes per dataset (default: all cores)
# ═══════════════════════════════════════════════════════════════════════════

cd "$(dirname "$0")/../.."
_M_DATASETS="${DATASETS:-ETTh1 ETTh2 exchange_rate}"
source scripts/long_term_forecast/vts_pred_reg_multi.sh   # get_ds / get_mstl (no jobs launched)
DATASETS="$_M_DATASETS"
WORKERS="${WORKERS:-$(nproc 2>/dev/null || echo 8)}"
M_LOG_DIR="${M_LOG_DIR:-logs/precompute_mstl}"
mkdir -p "$M_LOG_DIR"

for ds in $DATASETS; do
  IFS='|' read -r data root_path data_path enc_in seq hz P <<< "$(get_ds "$ds")" || exit 1
  periods="$(get_mstl "$ds")" || exit 1
  logf="$M_LOG_DIR/${ds}_P${periods//,/-}.log"
  echo "START $ds (periods $periods, seq_len $seq)"
  python -u utils/precompute_mstl_target.py --dataset "$ds" --periods "$periods" \
    --seq_len "$seq" --workers "$WORKERS" > "$logf" 2>&1 \
    && echo "DONE  $ds  ($(grep -m1 'Variance share' "$logf"))" \
    || echo "FAIL  $ds -> $logf"
done
