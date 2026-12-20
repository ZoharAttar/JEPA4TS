#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# Prediction regularizer across multiple students and datasets.
#   L = MSE(student, y_true) + LAMBDA * MSE(student, teacher forecast)
# Teacher (SOURCE): VisionTS++ (frozen, on-the-fly; MV by default) or TimesFM
# (precomputed). The regularizer lives in Exp_Long_Term_Forecast, so it works for
# ANY student. LAMBDA=0 is the plain baseline for that student (no teacher).
#
# Students : PatchTST | DLinear | TimeMixer   (official per-dataset hyperparameters)
# Datasets : ETTh1 ETTh2 ETTm1 ETTm2 weather electricity traffic exchange_rate national_illness
#            national_illness uses seq_len 36 and horizons 24/36/48/60; all others 96 / 96-720.
#
# Setup (once): pip install git+https://github.com/Keytoyze/VisionTS.git
#
# Usage:
#   bash scripts/long_term_forecast/vts_pred_reg_multi.sh
#   STUDENTS="PatchTST DLinear TimeMixer" DATASETS="ETTm1 ETTm2 weather national_illness" \
#     LAMBDAS="0 1.0" GPUS="0 1 2 3" bash scripts/long_term_forecast/vts_pred_reg_multi.sh
# ═══════════════════════════════════════════════════════════════════════════

GPUS="${GPUS:-0 1 2 3}"
STUDENTS="${STUDENTS:-PatchTST DLinear TimeMixer}"
DATASETS="${DATASETS:-ETTh1 ETTh2 exchange_rate}"
HORIZONS="${HORIZONS:-}"             # empty = each dataset's standard horizons
LAMBDAS="${LAMBDAS:-0 1.0}"          # 0 = baseline; 1.0 = reg (best from the sweep)
VTS_RENDER="${VTS_RENDER:-mv}"       # mv | ci
SOURCE="${SOURCE:-visionts}"         # reg teacher: visionts | timesfm (CI) | timesfm_mv (joint multivariate) | chronos (CI) | chronos_mv | visionts_long | wavelet | mstl | mstl_fc (input-only MSTL forecast)
MSTL_CONTEXT="${MSTL_CONTEXT:-long}"  # SOURCE=mstl_fc: long (get_long look-back; student seq_len if none) | student
MSTL_STRIDE="${MSTL_STRIDE:-1}"       # SOURCE=mstl_fc: stride of the precomputed windows (must match the precompute)
MSTL_TREND="${MSTL_TREND:-flat}"      # SOURCE=mstl_fc: flat | linear
CHRONOS_MODEL="${CHRONOS_MODEL:-chronos-2}"  # SOURCE=chronos*: short HF name of the cached teacher (chronos-2 | chronos-3-base ...)
LONG_MODE="${LONG_MODE:-cache}"      # SOURCE=visionts_long: cache (precomputed) | live (on-the-fly, no disk)
WAVELET="${WAVELET:-sym5}"           # SOURCE=wavelet: PyWavelets wavelet name
WAVELET_LEVEL="${WAVELET_LEVEL:-2}"  # SOURCE=wavelet: finest detail levels zeroed (1 mild ... 4 heavy)
# Adaptive reg weight (any SOURCE): lambda_eff = LAMBDA * w per window, w in [0, 1].
ADAPTIVE="${ADAPTIVE:-none}"         # none | snr (low SNR -> more reg) | gate (teacher worse than naive -> 0) | snr_gate
AL_GRAN="${AL_GRAN:-channel}"        # channel (window x channel) | window (pooled over channels)
AL_ARGS="${AL_ARGS:-}"               # extra thresholds, e.g. "--al_snr_lo -3 --al_snr_hi 1" (then set AL_TAG too)
AL_TAG="${AL_TAG:-}"                 # suffix for non-default thresholds, so runs do not collide
# Student channel-handling variants:
TIMEMIXER_CI="${TIMEMIXER_CI:-1}"        # TimeMixer: 1 = channel-independent (default), 0 = channel-mixing
DLINEAR_INDIVIDUAL="${DLINEAR_INDIVIDUAL:-0}"  # DLinear: 0 = shared weights (default), 1 = per-channel weights
CKPT_DIR="${CKPT_DIR:-./hf_models/VisionTSpp}"
LOG_DIR="${LOG_DIR:-logs/vts_pred_reg_multi}"
mkdir -p "$LOG_DIR"

# Per-dataset config:  data|root_path|data_path|enc_in|seq_len|horizons|P
# P = VisionTS++ rendering periodicity. It must fit inside the look-back to give a
# usable image (columns = seq_len / P). So the sub-daily datasets use P=24 instead of
# their true daily period (ETTm 96, weather 144), which would leave <=1 column at 96.
get_ds() { case "$1" in
  ETTh1)            echo "ETTh1|./dataset/ETT-small/|ETTh1.csv|7|96|96 192 336 720|24" ;;
  ETTh2)            echo "ETTh2|./dataset/ETT-small/|ETTh2.csv|7|96|96 192 336 720|24" ;;
  ETTm1)            echo "ETTm1|./dataset/ETT-small/|ETTm1.csv|7|96|96 192 336 720|24" ;;
  ETTm2)            echo "ETTm2|./dataset/ETT-small/|ETTm2.csv|7|96|96 192 336 720|24" ;;
  weather)          echo "custom|./dataset/weather/|weather.csv|21|96|96 192 336 720|24" ;;
  electricity)      echo "custom|./dataset/electricity/|electricity.csv|321|96|96 192 336 720|24" ;;
  traffic)          echo "custom|./dataset/traffic/|traffic.csv|862|96|96 192 336 720|24" ;;
  exchange_rate)    echo "custom|./dataset/exchange_rate/|exchange_rate.csv|8|96|96 192 336 720|1" ;;
  national_illness) echo "custom|./dataset/illness/|national_illness.csv|7|36|24 36 48 60|4" ;;
  *) echo "UNKNOWN dataset: $1" >&2; return 1 ;; esac; }

# Seasonal-naive period for the adaptive weight's SNR (the TRUE daily period in steps;
# not the VisionTS++ P). 0 / longer than the look-back -> last-value persistence.
al_period() { case "$1" in
  ETTh1|ETTh2|electricity|traffic) echo 24 ;;
  ETTm1|ETTm2) echo 96 ;;
  *) echo 0 ;; esac; }   # weather (144 > 96), exchange_rate (no period), national_illness (52 > 36)

# SOURCE=visionts_long: teacher look-back | periodicity per dataset, fixed in advance from
# the VisionTS++ repo's zero-shot LTSF scripts (not tuned on test). The student keeps 96.
# traffic / national_illness are NOT in their scripts: our own choice (traffic = same as
# electricity, hourly; ILI = 2 years of weekly data with the yearly period 52).
get_long() { case "$1" in
  ETTh1)       echo "2880|24" ;;
  ETTh2)       echo "1728|24" ;;
  ETTm1)       echo "2304|96" ;;
  ETTm2)       echo "4032|96" ;;
  weather)     echo "4032|144" ;;
  electricity) echo "2880|24" ;;
  traffic)          echo "2880|24" ;;
  national_illness) echo "104|52" ;;
  *) echo "NO long-context teacher setting for: $1" >&2; return 1 ;; esac; }

# SOURCE=mstl: MSTL seasonal periods per dataset (daily, weekly in time steps); the
# target (trend + seasonal) is precomputed by scripts/long_term_forecast/precompute_mstl.sh.
get_mstl() { case "$1" in
  ETTh1|ETTh2|electricity|traffic) echo "24,168" ;;
  ETTm1|ETTm2)      echo "96,672" ;;
  weather)          echo "144,1008" ;;
  exchange_rate)    echo "7,30" ;;
  national_illness) echo "52" ;;
  *) echo "NO MSTL periods for: $1" >&2; return 1 ;; esac; }

# SOURCE=mstl_fc: history the input-only MSTL forecaster sees (ds, student seq_len).
mstl_fc_context() {
  if [ "$MSTL_CONTEXT" = "long" ] && get_long "$1" >/dev/null 2>&1; then
    local t; IFS='|' read -r t _ <<< "$(get_long "$1")"; echo "$t"
  else echo "$2"; fi; }

# Student-specific run.py flags (everything except data/seq/pred/reg args).
# Hyperparameters follow the official scripts in scripts/long_term_forecast/*_script.
model_args() {
  local student=$1 ds=$2 pred=$3
  case "$student" in
    PatchTST)
      local el nh bt ep=10 dm=512 dff=2048
      case "${ds}_${pred}" in
        ETTh1_96)  el=1; nh=2;  bt=32 ;;   ETTh1_192) el=1; nh=8;  bt=32 ;;
        ETTh1_336) el=1; nh=8;  bt=32 ;;   ETTh1_720) el=1; nh=16; bt=32 ;;
        ETTh2_*)   el=3; nh=4;  bt=32 ;;
        ETTm1_96)  el=1; nh=2;  bt=32  ;;  ETTm1_192) el=3; nh=2;  bt=128 ;;
        ETTm1_336) el=1; nh=4;  bt=128 ;;  ETTm1_720) el=3; nh=4;  bt=128 ;;
        ETTm2_96)  el=3; nh=16; bt=32  ;;  ETTm2_192) el=3; nh=2;  bt=128 ;;
        ETTm2_336) el=1; nh=4;  bt=32  ;;  ETTm2_720) el=3; nh=4;  bt=128 ;;
        weather_96)  el=2; nh=4;  bt=32;  ep=3 ;;
        weather_192) el=2; nh=16; bt=32;  ep=3 ;;
        weather_336) el=2; nh=4;  bt=128; ep=3 ;;
        weather_720) el=2; nh=4;  bt=128; ep=3 ;;
        electricity_*) el=2; nh=8; bt=16 ;;
        traffic_*)     el=2; nh=8; bt=4; dff=512 ;;
        exchange_rate_*) el=2; nh=8; bt=32 ;;
        national_illness_24) el=4; nh=4;  bt=32; dm=1024 ;;
        national_illness_36) el=4; nh=4;  bt=32; dm=2048 ;;
        national_illness_48) el=4; nh=4;  bt=32; dm=2048 ;;
        national_illness_60) el=4; nh=16; bt=32; dm=2048 ;;
        *) echo "UNKNOWN PatchTST ${ds}_${pred}" >&2; return 1 ;;
      esac
      echo "--model PatchTST --e_layers $el --n_heads $nh --d_model $dm --d_ff $dff --factor 3 --batch_size $bt --learning_rate 0.0001 --train_epochs $ep --patience 3 --dropout 0.1" ;;
    DLinear)
      local ind=""; [ "$DLINEAR_INDIVIDUAL" = "1" ] && ind="--individual"
      echo "--model DLinear --e_layers 2 --d_model 512 --batch_size 32 --learning_rate 0.005 --train_epochs 10 --patience 3 --dropout 0.1 $ind" ;;
    TimeMixer)
      local el dm dff bt ds_l lr ep pat drop
      case "$ds" in
        ETTh1|ETTh2)      el=2; dm=16; dff=32; bt=128; ds_l=3; lr=0.01; ep=10; pat=3;  drop=0.6 ;;
        ETTm1)            el=2; dm=16; dff=32; bt=128; ds_l=3; lr=0.01; ep=10; pat=3;  drop=0.1 ;;
        ETTm2)            el=2; dm=32; dff=64; bt=128; ds_l=3; lr=0.01; ep=10; pat=3;  drop=0.1 ;;
        weather)          el=3; dm=16; dff=32; bt=128; ds_l=3; lr=0.01; ep=20; pat=10; drop=0.1 ;;
        electricity)      el=3; dm=16; dff=32; bt=32;  ds_l=3; lr=0.01; ep=20; pat=10; drop=0.1 ;;
        traffic)          el=3; dm=32; dff=64; bt=8;   ds_l=3; lr=0.01; ep=10; pat=3;  drop=0.1 ;;
        exchange_rate)    el=2; dm=16; dff=32; bt=32;  ds_l=3; lr=0.01; ep=10; pat=3;  drop=0.1 ;;
        # No official TimeMixer ILI config; ds_l=2 keeps 36 -> 18 -> 9 integral.
        national_illness) el=2; dm=16; dff=32; bt=32;  ds_l=2; lr=0.01; ep=10; pat=3;  drop=0.1 ;;
        *) echo "UNKNOWN TimeMixer $ds" >&2; return 1 ;;
      esac
      echo "--model TimeMixer --e_layers $el --d_model $dm --d_ff $dff --batch_size $bt --down_sampling_layers $ds_l --down_sampling_method avg --down_sampling_window 2 --channel_independence $TIMEMIXER_CI --learning_rate $lr --train_epochs $ep --patience $pat --dropout $drop" ;;
    *) echo "UNKNOWN student $student" >&2; return 1 ;;
  esac
}

run_one() {
  local student=$1 ds=$2 pred=$3 lam=$4 gpu=$5
  IFS='|' read -r data root_path data_path enc_in seq horizons P <<< "$(get_ds "$ds")" || return 1
  local margs; margs="$(model_args "$student" "$ds" "$pred")" || return 1

  local reg_args="" tag="base"
  if [ "$lam" != "0" ]; then
    if [ "$SOURCE" = "visionts_long" ]; then
      local tT tP; IFS='|' read -r tT tP <<< "$(get_long "$ds")" || return 1
      P="$tP"
      if [ "$LONG_MODE" = "live" ]; then
        reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source visionts_long_live --vts_teacher_seq_len $tT --vts_pred_periodicity $P --vts_pred_ckpt_dir $CKPT_DIR"
      else
        reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source visionts_long --vts_teacher_seq_len $tT --vts_pred_periodicity $P"
      fi
    elif [ "$SOURCE" = "mstl" ]; then
      local mp; mp="$(get_mstl "$ds")" || return 1
      reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source mstl --mstl_periods $mp"
    elif [ "$SOURCE" = "mstl_fc" ]; then
      local mp; mp="$(get_mstl "$ds")" || return 1
      local fcT; fcT="$(mstl_fc_context "$ds" "$seq")"
      reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source mstl_fc --mstl_periods $mp --mstl_fc_context $fcT --mstl_fc_stride $MSTL_STRIDE --mstl_fc_trend $MSTL_TREND"
    elif [ "$SOURCE" = "chronos" ] || [ "$SOURCE" = "chronos_mv" ]; then
      reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source $SOURCE --chronos_model $CHRONOS_MODEL"
    elif [ "$SOURCE" = "wavelet" ]; then
      reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source wavelet --wavelet $WAVELET --wavelet_level $WAVELET_LEVEL"
    else
      reg_args="--vts_pred_reg --vts_pred_reg_weight $lam --vts_pred_source $SOURCE --vts_pred_periodicity $P --vts_pred_render $VTS_RENDER --vts_pred_ckpt_dir $CKPT_DIR"
    fi
    if [ "$SOURCE" = "wavelet" ]; then
      tag="wav${WAVELET_LEVEL}reg${lam}"; [ "$WAVELET" != "sym5" ] && tag="wav${WAVELET}${WAVELET_LEVEL}reg${lam}"
    elif [ "$SOURCE" = "visionts_long" ]; then tag="vtsreglong${lam}"
    elif [ "$SOURCE" = "mstl" ]; then tag="mstlreg${lam}"
    elif [ "$SOURCE" = "mstl_fc" ]; then
      tag="mstlfc$(mstl_fc_context "$ds" "$seq")"; [ "$MSTL_TREND" = "linear" ] && tag="${tag}lin"
      [ "$MSTL_STRIDE" != "1" ] && tag="${tag}s${MSTL_STRIDE}"; tag="${tag}reg${lam}"
    elif [ "$SOURCE" = "timesfm_mv" ]; then tag="tfmmvreg${lam}"
    elif [ "$SOURCE" = "timesfm" ]; then tag="tfmreg${lam}"
    elif [ "$SOURCE" = "chronos" ] || [ "$SOURCE" = "chronos_mv" ]; then
      local ct="chr${CHRONOS_MODEL#chronos-}"; ct="${ct//-/}"          # chronos-2 -> chr2, chronos-3-base -> chr3base
      [ "$SOURCE" = "chronos_mv" ] && ct="${ct}mv"
      tag="${ct}reg${lam}"
    elif [ "$VTS_RENDER" = "ci" ]; then tag="vtsregci${lam}"
    else tag="vtsreg${lam}"; fi
    if [ "$ADAPTIVE" != "none" ]; then
      reg_args="$reg_args --adaptive_lambda $ADAPTIVE --al_granularity $AL_GRAN --al_period $(al_period "$ds") $AL_ARGS"
      tag="${tag}al${ADAPTIVE//_/}"; [ "$AL_GRAN" = "window" ] && tag="${tag}w"; tag="${tag}${AL_TAG}"
    fi
  fi

  # Variant suffix so channel-mixing / per-channel runs get distinct model_ids.
  local sfx=""
  [ "$student" = "TimeMixer" ] && [ "$TIMEMIXER_CI" = "0" ] && sfx="cm"
  [ "$student" = "DLinear" ] && [ "$DLINEAR_INDIVIDUAL" = "1" ] && sfx="ind"
  local sname="$student"; [ -n "$sfx" ] && sname="${student}${sfx}"
  local model_id="${ds}_${sname}_${tag}_${seq}_${pred}"
  local logf="$LOG_DIR/${model_id}.log"
  local donef="$LOG_DIR/${model_id}.done"
  if [ -f "$donef" ]; then echo "[gpu $gpu] SKIP: $model_id"; return 0; fi

  echo "[gpu $gpu] START: $model_id  (P$P lam=$lam)"
  CUDA_VISIBLE_DEVICES=$gpu python -u run.py \
    --task_name long_term_forecast --is_training 1 \
    --root_path "$root_path" --data_path "$data_path" --data "$data" \
    --model_id "$model_id" --features M \
    --seq_len "$seq" --label_len 0 --pred_len "$pred" \
    --enc_in "$enc_in" --dec_in "$enc_in" --c_out "$enc_in" \
    --des Exp --itr 1 \
    $margs $reg_args \
    > "$logf" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch "$donef"; echo "[gpu $gpu] DONE:  $model_id"
  else echo "[gpu $gpu] FAIL (rc=$rc): $model_id -> $logf"; fi
  return $rc
}

worker() {
  local gpu=$1; shift
  for job in "$@"; do
    IFS=':' read -r student ds pred lam <<< "$job"
    run_one "$student" "$ds" "$pred" "$lam" "$gpu"
  done
}

# Everything below only runs when the script is executed. When it is SOURCED (e.g. by
# scripts/robustness/vts_reg_noise.sh) only the config functions above are loaded.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then

job_list=""
for student in $STUDENTS; do
  for ds in $DATASETS; do
    cfg="$(get_ds "$ds")" || exit 1
    ds_horizons="$(printf '%s' "$cfg" | cut -d'|' -f6)"
    for pred in ${HORIZONS:-$ds_horizons}; do
      for lam in $LAMBDAS; do
        job_list="$job_list ${student}:${ds}:${pred}:${lam}"
      done
    done
  done
done

gpu_arr=($GPUS); job_arr=($job_list); ngpu=${#gpu_arr[@]}
echo "Students: $STUDENTS | Datasets: $DATASETS | LAMBDAS: $LAMBDAS | source: $SOURCE | render: $VTS_RENDER"
echo "Dispatching ${#job_arr[@]} jobs across $ngpu gpu(s): $GPUS ; logs -> $LOG_DIR/"

for idx in "${!gpu_arr[@]}"; do
  gpu="${gpu_arr[$idx]}"; sel=""; j=$idx
  while [ $j -lt ${#job_arr[@]} ]; do sel="$sel ${job_arr[$j]}"; j=$((j + ngpu)); done
  worker "$gpu" $sel &
done

wait
echo "All gpus finished. Collect with: python utils/collect_results.py"

fi
