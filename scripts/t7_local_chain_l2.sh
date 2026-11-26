#!/bin/bash
# t7_local_chain_l2.sh -- 本机链：L1(RM_n3l1_ft) 收官 → in-sim 评测 → 按预登记规则选 L2 → 点火 L2。
# 规则（2026-11-26 00:00 预登记，见 .scratch/night-2026-11-26-board.md §1.6）：
#   L1 终态 in-sim clean n200 return > 1.98（= A1@70% 的读数）→ L2 = RM_full_ft（E3 初始化）；否则 RM_full（从头）。
# L2 预算：到 05:15 为止再留 25 分钟余量（给收官评测）；orchestrator 按 探针 SPS × 预算 定步数。
set -u
cd "$(dirname "$0")/.."
L=artifacts/t7-realmaps-local/logs
log(){ echo "[$(date +%T)] $*"; }
PID=$(pgrep -f "[t]3_sweep.py --only-arm RM_n3l1_ft" | head -1)
log "waiting for L1 orchestrator pid=${PID:-none}"
[ -n "$PID" ] && while kill -0 "$PID" 2>/dev/null; do sleep 20; done
log "L1 orchestrator exited; tail:"; tail -3 artifacts/t7-local/RM_n3l1_ft/orchestrator.log | cut -c1-200
C1=artifacts/t7-local/RM_n3l1_ft/ckpt/RM_n3l1_ft
CK=$(ls $C1/models/model_puffer_drive_*.pt 2>/dev/null | sort | tail -1)
[ -n "$CK" ] || { log "no L1 ckpt; abort"; exit 2; }
mkdir -p artifacts/t7-realmaps-local/RM_n3l1_ft-final/models && cp "$CK" $C1/config.yaml artifacts/t7-realmaps-local/RM_n3l1_ft-final/ 2>/dev/null; mv artifacts/t7-realmaps-local/RM_n3l1_ft-final/$(basename $CK) artifacts/t7-realmaps-local/RM_n3l1_ft-final/models/
scripts/t7_insim_eval.sh artifacts/t7-realmaps-local/RM_n3l1_ft-final/models/$(basename $CK) RM_n3l1_ft 200 > $L/insim-RM_n3l1_ft-final.log 2>&1; log "in-sim rc=$?"
RET=$(.venv/bin/python -c "import json;print(json.load(open('artifacts/t7-realmaps-local/insim-RM_n3l1_ft-clean/RM_n3l1_ft/carla_fast/clean_n200/evaluation_summary.json'))['metrics_mean']['episode_return'])")
log "L1 final in-sim clean return=$RET (rule threshold 1.98)"
ARM=RM_full; AWK=$(python3 -c "print(1 if float('$RET')>1.98 else 0)"); [ "$AWK" = "1" ] && ARM=RM_full_ft
LEFT=$(( $(date -d "tomorrow 05:15" +%s) - $(date +%s) - 1500 )); [ "$LEFT" -lt 1800 ] && LEFT=1800
log "L2 arm=$ARM budget_s=$LEFT face=12x80"
mkdir -p artifacts/t7-local/$ARM
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup .venv/bin/python scripts/t3_sweep.py --only-arm $ARM --face 12x80 --arm-budget-s $LEFT --total-budget-s $LEFT --art-dir artifacts/t7-local/$ARM --allow-kernel-drift > artifacts/t7-local/gpu0-$ARM.log 2>&1 < /dev/null &
sleep 120; log "L2 verification:"; grep -a "probe\|sizing\|arm $ARM start" artifacts/t7-local/$ARM/orchestrator.log | cut -c1-220 | tail -4; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
log "CHAIN_DONE"
