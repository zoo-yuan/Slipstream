#!/bin/bash
# t9_c3b_train_chain.sh -- C3b 训练接续（等 C3a val14 完成标记后自动接 GPU1）：
#   训练 RM_mix_ft_n8_da_c4（C1 配方，map_dir=bins_mix16c4 簇池，唯一变量）→ 官方 255。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }
MARKER=$R/artifacts/t7-realmaps/val14/C3a_da_ig0_255/table.txt
while true; do
  grep -q T9_VAL14_DONE "$MARKER" 2>/dev/null && break
  sleep 120
done
log "C3a val14 done — C3b train start"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $R/.venv/bin/python scripts/t3_sweep.py --seed 42 --only-arm RM_mix_ft_n8_da_c4 --face 16x80 \
  --arm-steps 180000000 --arm-budget-s 5400 --total-budget-s 5400 \
  --art-dir "$LANE/artifacts/l4mix/RM_mix_ft_n8_da_c4" --allow-kernel-drift > "logs/train_c3b.log" 2>&1
log "train rc=$?"
CK="$LANE/artifacts/l4mix/RM_mix_ft_n8_da_c4/ckpt/RM_mix_ft_n8_da_c4/models/$(ls "$LANE/artifacts/l4mix/RM_mix_ft_n8_da_c4/ckpt/RM_mix_ft_n8_da_c4/models/" | sort | tail -1)"
[ -f "$CK" ] || { log "no ckpt"; log "C3B_TRAIN_CHAIN_ABORT"; exit 3; }
log "val14 C3b_da_255"
CITY_BIN_DIR="$R/artifacts/val14/bins_da" bash "$LANE/scripts/t9_val14_run_da.sh" "$CK" "C3b_da_255" 10
log "C3B_TRAIN_CHAIN_DONE"
