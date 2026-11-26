#!/bin/bash
# t7_local_chain_l3eval.sh -- 等 L3(RM_mix_ft) 收官 → 备份 / in-sim 评测 → ckpt 推 lab42 → val14(10 分片) + G1 v9。
# 守卫：04:30 前 L3 还没出现就退出（说明收官链没点火）；绝对日期。
set -u
cd "$(dirname "$0")/.."
L=artifacts/t7-realmaps-local/logs; H=zoo@192.168.202.42; R=/home/zoo/rino_we/808-Scale-AD/Slipstream
log(){ echo "[$(date +%T)] $*"; }
while [ $(date +%s) -lt $(date -d "2026-11-27 04:30" +%s) ]; do
  PID=$(pgrep -f "[t]3_sweep.py --only-arm RM_mix_ft " | head -1); [ -n "$PID" ] && break; sleep 60
done
[ -n "${PID:-}" ] || { log "L3 orchestrator never appeared before 04:30; exit"; exit 2; }
log "waiting for L3 orchestrator pid=$PID"; while kill -0 "$PID" 2>/dev/null; do sleep 30; done
log "L3 orchestrator exited; tail:"; tail -3 artifacts/t7-local/RM_mix_ft/orchestrator.log | cut -c1-200
C3=artifacts/t7-local/RM_mix_ft/ckpt/RM_mix_ft
CK=$(ls $C3/models/model_puffer_drive_*.pt 2>/dev/null | sort | tail -1)
[ -n "$CK" ] || { log "no L3 ckpt; abort"; exit 2; }
D=artifacts/t7-realmaps-local/RM_mix_ft-final; mkdir -p $D/models; cp "$CK" $D/models/; cp $C3/config.yaml $D/
log "L3 final ckpt: $(basename $CK)"
scripts/t7_insim_eval.sh $D/models/$(basename $CK) RM_mix_ft 200 > $L/insim-RM_mix_ft-final.log 2>&1; log "in-sim L3 rc=$?"
ssh -o BatchMode=yes $H "mkdir -p $R/artifacts/t7-realmaps/RM_mix_ft-final/models" && scp -q "$CK" $H:$R/artifacts/t7-realmaps/RM_mix_ft-final/models/ && scp -q $C3/config.yaml $H:$R/artifacts/t7-realmaps/RM_mix_ft-final/ && log "pushed L3 ckpt"
scripts/t7_val14_run.sh artifacts/t7-realmaps/RM_mix_ft-final/models/$(basename $CK) L3_vegas 10 2>&1 | tail -1 | cut -c1-200
scripts/t7_deploy.sh --sh g1fix "setsid nohup env G1_CPU=1 OMP_NUM_THREADS=8 \$PY scripts/g1_eval.py --run-evals --scenarios \$PWD/artifacts/g1/scenarios_v9 --models L3=$R/artifacts/t7-realmaps/RM_mix_ft-final/models/$(basename $CK) --out \$PWD/artifacts/g1/v9/g1_results_v9_L3.json > logs/g1_v9_L3.log 2>&1 < /dev/null & sleep 3; echo G1_L3_launched=\$(pgrep -fc 'g1_eval.py --run-evals.*g1_results_v9_L3')" 2>&1 | tail -1
log "CHAIN_DONE"
