#!/bin/bash
# t9_val14_queue_a.sh -- 队列 A（不等 C1 训练，提案 §5 glm#5 错峰）：
#   #1 E3@旧bin@255（同环境锚）→ #4 L4@旧bin@255（making 门分母 + L4 全量）
#   → #5g L4@新bin@255（不重训最小方案存在性检验，glm#4）
# 与队列 B（t9_c1_chain.sh 尾部）并行；RAM 闸 45G 各自独立（l3s 双队列先例）。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }
BINS_OLD=$R/artifacts/val14/bins
BINS_DA=$R/artifacts/val14/bins_da
E3_CKPT=/media/pc/data2/rino_we/808-Scale-AD/Slipstream/artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1/models/model_puffer_drive_001855.pt
L4_CKPT=$LANE/artifacts/l4mix/RM_mix_ft_n8/ckpt/RM_mix_ft_n8/models/model_puffer_drive_001098.pt

run(){ # label ckpt bindir
  log "val14 $1 bin=$3"
  CITY_BIN_DIR="$3" bash "$LANE/scripts/t9_val14_run_da.sh" "$2" "$1" 10
  log "val14 $1 done"
}
run "E3_oldbin_255" "$E3_CKPT" "$BINS_OLD"
run "L4_oldbin_255" "$L4_CKPT" "$BINS_OLD"
run "L4_dabin_255"  "$L4_CKPT" "$BINS_DA"
log "QUEUE_A_DONE"
