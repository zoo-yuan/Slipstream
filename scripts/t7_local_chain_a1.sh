#!/bin/bash
# t7_local_chain_a1.sh -- 本机侧自动链：等 lab42 上 A1(RM_n3l1) 终态备份出现 → 拉 ckpt → 本机 in-sim 评测
# （scripts/t7_insim_eval.sh：E3 门禁同式 carla_fast clean+mix n200，只换 map_dir）→ 在 lab42 起 val14 分片评测。
# 用法：setsid nohup scripts/t7_local_chain_a1.sh <label> <remote ckpt rel path> > log 2>&1 &
set -u
LABEL=${1:?label}; RCKPT=${2:?remote ckpt path relative to lab42 repo root}
H=zoo@192.168.202.42; R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$(dirname "$0")/.."
L=artifacts/t7-realmaps-local/$LABEL; mkdir -p $L/models artifacts/t7-realmaps-local/logs
log(){ echo "[$(date +%T)] $*"; }
log "waiting for lab42 final ckpt: $R/$RCKPT"
until ssh -o BatchMode=yes $H "test -f $R/$RCKPT" 2>/dev/null; do sleep 30; done
sleep 5
scp -q $H:$R/$RCKPT $L/models/ && scp -q $H:$R/$(dirname $(dirname $RCKPT))/config.yaml $L/ || { log "scp failed"; exit 2; }
log "pulled $(ls -la $L/models | tail -1)"
scripts/t7_insim_eval.sh $L/models/$(basename $RCKPT) $LABEL 200 > artifacts/t7-realmaps-local/logs/insim-$LABEL.log 2>&1; log "in-sim eval rc=$?"
scripts/t7_val14_run.sh $RCKPT ${LABEL}_vegas 8 2>&1 | tail -3; log "val14 launched"
log "CHAIN_DONE"
