#!/bin/bash
# t7_l4mix_chain.sh -- lab42 GPU1：L4 排练配比臂（2026-11-30 夜）。
# RM_mix_ft_n8（mix16n8 池 8 CARLA + 8 nuPlan 曝光、face 16x80、lr 2.5e-4、180M）
# → 训完即起 val14 官方口径（CPU 10 分片，独立脚本带 log_names 过滤与 env 修复）。
# 产物：$LANE/artifacts/l4mix/RM_mix_ft_n8/ + $R/.../val14/L4_RM_mix_ft_n8_180M/
# 启停：scripts/pidfile.sh start l4mix（lane/.pids/）；日志 logs/train.log / chain.log。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }
STEPS=180000000
BUDGET=5400

log "L4_CHAIN_START arm=RM_mix_ft_n8 face=16x80 gpu1 steps=$STEPS"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $R/.venv/bin/python scripts/t3_sweep.py --seed 42 --only-arm RM_mix_ft_n8 --face 16x80 \
  --arm-steps $STEPS --arm-budget-s $BUDGET --total-budget-s $BUDGET \
  --art-dir "$LANE/artifacts/l4mix/RM_mix_ft_n8" --allow-kernel-drift > "logs/train.log" 2>&1
log "train rc=$?"
C="$LANE/artifacts/l4mix/RM_mix_ft_n8/ckpt/RM_mix_ft_n8"
CK=$(ls "$C/models/"model_puffer_drive_*.pt 2>/dev/null | sort | tail -1)
if [ -n "$CK" ] && [ -f "$C/config.yaml" ]; then
  log "val14 launch: L4_RM_mix_ft_n8_180M ckpt=$CK"
  bash "$LANE/scripts/l3s_val14_run.sh" "$CK" "L4_RM_mix_ft_n8_180M" 10
  log "val14 done (table.txt 末行 T7_VAL14_DONE 为准)"
else
  log "no final ckpt/config under $C; abort val14"
fi
log "L4_CHAIN_DONE"
