#!/bin/bash
# t7_l3sweep_chain.sh -- lab42 GPU0：L3 排练微调「进度回调小扫」链（2026-11-27 午后）。
# 4 臂 × 180M 步 @12x80 顺序训练（GPU0，4090）；每臂训练完立即起 val14 官方口径
# （纯 CPU 10 分片 = t7_val14_run.sh 内块逐字复刻）——val14 与下一臂训练流水线并行。
# 臂定义见 scripts/t3_sweep.py「Wave L3S」：RM_mix_ft(基线@180M) / _lr5 / _prog2 / _lr5prog2。
# 产物：$LANE/artifacts/l3sweep/<arm>/（训练，含 ckpt/config/metrics）+
#        $R/artifacts/t7-realmaps/val14/L3S_<arm>_180M/（table.json / per_scenario.csv）。
# 启停：经 scripts/pidfile.sh start l3sweep（PID 文件在 lane/.pids/）；日志 logs/train_<arm>.log。
# 幂等性：val14 OUT 存在即跳过（同 t7_val14_run.sh 规矩）；训练侧 pufferl 自动续训本臂 trainer_state。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l3sweep
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
PY=$R/.venv/bin/python
V=$R/artifacts/t7-realmaps/lanes/v14
BASE=$R/artifacts/t7-realmaps/val14
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }
STEPS=180000000
BUDGET=5400   # 单臂墙钟上限 90 分钟（4090@12x80 预计 ~15-25 分钟，仅为保险）

launch_val14(){ # $1 = ckpt 绝对路径 $2 = label
  local CKPT=$1 LABEL=$2
  if [ -e "$BASE/$LABEL" ]; then log "val14 OUT exists: $LABEL, skip"; return 0; fi
  mkdir -p "$BASE/$LABEL"
  export BASE LABEL CKPT R V PY N=10 TOKENS=tokens_vegas.txt
  CUDA_VISIBLE_DEVICES= NUPLAN_VAL_DB_DIR=/home/zoo/rino_we/nuplan/val_good CITY_BIN_DIR=$R/artifacts/val14/bins \
  setsid nohup bash -c '
    # 内存闸：avail<45G（约 = 已有 ≥2 个 10 分片 val14 在跑）就等，不阻塞训练链；
    # 昨夜 lab42 有他人 109GB 进程 OOM 前科，闸门保守。
    while [ "$(free -g | awk 'NR==2{print \$7}')" -lt 45 ]; do echo "[$(date +%T)] RAM gate: avail<45G, wait"; sleep 60; done
    cd "$V"
    bash scripts/val14_shard.sh "$CKPT" "$R/artifacts/val14/full543-16x/$TOKENS" vegas "$N" "$BASE/$LABEL"
    PDM_ARGS=$(for i in $(seq 0 $(($N - 1))); do printf "%s/shard_%d " "$BASE/$LABEL" "$i"; done)
    CUDA_VISIBLE_DEVICES= $PY scripts/val14_pdm.py $PDM_ARGS --expect-tokens "$BASE/$LABEL/tokens.txt" --label "$LABEL" \
      --json "$BASE/$LABEL/table.json" --per-scenario "$BASE/$LABEL/per_scenario.csv" > "$BASE/$LABEL/table.txt" 2>&1
    echo "PDM_RC=$?" >> "$BASE/$LABEL/table.txt"
    echo T7_VAL14_DONE >> "$BASE/$LABEL/table.txt"
  ' > "$BASE/$LABEL.launch.log" 2>&1 < /dev/null &
  log "val14 launched: $LABEL ckpt=$CKPT"
}

log "L3SWEEP_CHAIN_START steps=$STEPS face=12x80 pid=$$"
for arm in RM_mix_ft RM_mix_ft_lr5 RM_mix_ft_prog2 RM_mix_ft_lr5prog2; do
  log "=== train $arm (gpu0) ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY scripts/t3_sweep.py --seed 42 --only-arm "$arm" --face 12x80 \
    --arm-steps $STEPS --arm-budget-s $BUDGET --total-budget-s $BUDGET \
    --art-dir "$LANE/artifacts/l3sweep/$arm" --allow-kernel-drift > "logs/train_$arm.log" 2>&1
  log "train $arm rc=$?"
  C="$LANE/artifacts/l3sweep/$arm/ckpt/$arm"
  CK=$(ls "$C/models/"model_puffer_drive_*.pt 2>/dev/null | sort | tail -1)
  if [ -n "$CK" ] && [ -f "$C/config.yaml" ]; then
    launch_val14 "$CK" "L3S_${arm}_180M"
  else
    log "no final ckpt/config under $C; skip val14 for $arm"
  fi
done
log "ALL_ARMS_TRAINED; val14 尾巴为独立 setsid 会话自行收尾（table.txt 末行 T7_VAL14_DONE 为准）；chain 退出"
