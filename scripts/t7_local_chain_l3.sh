#!/bin/bash
# t7_local_chain_l3.sh -- 本机链：L2(RM_full) 收官 → 备份/in-sim 评测 → ckpt 推 lab42 起 val14(10 分片) + G1 v9 → 点火 L3(RM_full_ft, E3 初始化, 全池)。
# 截止时刻用绝对日期（2026-11-27 06:20；教训：'05:15'/'tomorrow' 跨午夜都会算错），再留 25 分钟给收官评测。
set -u
cd "$(dirname "$0")/.."
L=artifacts/t7-realmaps-local/logs; H=zoo@192.168.202.42; R=/home/zoo/rino_we/808-Scale-AD/Slipstream
DEADLINE=$(date -d "2026-11-27 06:20" +%s)
log(){ echo "[$(date +%T)] $*"; }
PID=$(pgrep -f "[t]3_sweep.py --only-arm RM_full " | head -1)
log "waiting for L2 orchestrator pid=${PID:-none}"
[ -n "$PID" ] && while kill -0 "$PID" 2>/dev/null; do sleep 30; done
log "L2 orchestrator exited; tail:"; tail -3 artifacts/t7-local/RM_full-v2/orchestrator.log | cut -c1-200
C2=artifacts/t7-local/RM_full-v2/ckpt/RM_full
CK=$(ls $C2/models/model_puffer_drive_*.pt 2>/dev/null | sort | tail -1)
[ -n "$CK" ] || { log "no L2 ckpt; abort"; exit 2; }
D=artifacts/t7-realmaps-local/RM_full-final; mkdir -p $D/models; cp "$CK" $D/models/; cp $C2/config.yaml $D/
log "L2 final ckpt: $(basename $CK)"
scripts/t7_insim_eval.sh $D/models/$(basename $CK) RM_full 200 > $L/insim-RM_full-final.log 2>&1; log "in-sim L2 rc=$?"
ssh -o BatchMode=yes $H "mkdir -p $R/artifacts/t7-realmaps/RM_full-final/models" && scp -q "$CK" $H:$R/artifacts/t7-realmaps/RM_full-final/models/ && scp -q $C2/config.yaml $H:$R/artifacts/t7-realmaps/RM_full-final/ && log "pushed L2 ckpt to lab42"
scripts/t7_val14_run.sh artifacts/t7-realmaps/RM_full-final/models/$(basename $CK) L2_vegas 10 2>&1 | tail -1 | cut -c1-200
scripts/t7_deploy.sh --sh g1fix "mkdir -p artifacts/g1/v9; setsid nohup env G1_CPU=1 OMP_NUM_THREADS=8 \$PY scripts/g1_eval.py --run-evals --scenarios \$PWD/artifacts/g1/scenarios_v9 --models L2=$R/artifacts/t7-realmaps/RM_full-final/models/$(basename $CK) --out \$PWD/artifacts/g1/v9/g1_results_v9_L2.json > logs/g1_v9_L2.log 2>&1 < /dev/null & sleep 3; echo G1_L2_launched=\$(pgrep -fc 'g1_eval.py --run-evals.*g1_results_v9_L2')" 2>&1 | tail -1
LEFT=$(( DEADLINE - $(date +%s) - 1500 )); [ "$LEFT" -lt 1800 ] && LEFT=1800
log "L3 arm=RM_full_ft budget_s=$LEFT face=12x80"
mkdir -p artifacts/t7-local/RM_full_ft
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup .venv/bin/python scripts/t3_sweep.py --only-arm RM_full_ft --face 12x80 --arm-budget-s $LEFT --total-budget-s $LEFT --art-dir artifacts/t7-local/RM_full_ft --allow-kernel-drift > artifacts/t7-local/gpu0-RM_full_ft.log 2>&1 < /dev/null &
sleep 120; log "L3 verification:"; grep -a "probe\|sizing\|arm RM_full_ft start" artifacts/t7-local/RM_full_ft/orchestrator.log | cut -c1-220 | tail -3; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
log "CHAIN_DONE"
