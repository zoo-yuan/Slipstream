#!/bin/bash
# val14 serial eval (repo-persistent, reboot-safe). Usage: val14_serial.sh <E3|16x> <city> [gpu]
set -u
PD=/home/zoo/rino_we/808-Scale-AD/Slipstream
MODEL=${1:?E3|16x}; SHORT=${2:?city}; GPU=${3:-0}
case $MODEL in
  E3)  CKPT=$PD/artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1/models/model_puffer_drive_001855.pt ;;
  16x) CKPT=$PD/artifacts/t3-f16-16x/ckpt/R_ent5_off23/models/model_puffer_drive_006702.pt ;;
  *) exit 2 ;;
esac
OUT=$PD/artifacts/val14/full543-$MODEL
mkdir -p "$OUT"
TOKS=$(cat "$OUT/tokens_$SHORT.txt")
echo "[$MODEL $SHORT serial] tokens=$(echo "$TOKS" | tr "," "\n" | wc -l) $(date +%H:%M) gpu=$GPU"
CUDA_VISIBLE_DEVICES=$GPU CKPT="$CKPT" SCENARIO_TOKENS="$TOKS" GROUP=$OUT/$SHORT \
  NUPLAN_VAL_DB_DIR=/home/zoo/rino_we/nuplan/val_good bash $PD/scripts/val14_run.sh \
  > $OUT/run_${SHORT}_serial3.log 2>&1
echo "[$MODEL $SHORT serial] rc=$? $(date +%H:%M)"
