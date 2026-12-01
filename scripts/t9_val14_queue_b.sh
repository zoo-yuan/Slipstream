#!/bin/bash
# t9_val14_queue_b.sh -- 队列 B（C1 训练完成后）：主读数 C1@DA > E3@DA > C1@旧（归因）。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }
BINS_OLD=$R/artifacts/val14/bins
BINS_DA=$R/artifacts/val14/bins_da
E3_CKPT=/media/pc/data2/rino_we/808-Scale-AD/Slipstream/artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1/models/model_puffer_drive_001855.pt
C1_CKPT=$LANE/artifacts/l4mix/RM_mix_ft_n8_da/ckpt/RM_mix_ft_n8_da/models/model_puffer_drive_001098.pt

run(){ # label ckpt bindir
  log "val14 $1 bin=$3"
  CITY_BIN_DIR="$3" bash "$LANE/scripts/t9_val14_run_da.sh" "$2" "$1" 10
  log "val14 $1 done"
}
run "C1_da_180M" "$C1_CKPT" "$BINS_DA"
run "E3_da_bin"  "$E3_CKPT"  "$BINS_DA"
run "C1_old_bin" "$C1_CKPT" "$BINS_OLD"
log "QUEUE_B_DONE"
