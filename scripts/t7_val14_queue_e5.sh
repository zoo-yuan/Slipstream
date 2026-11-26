#!/bin/bash
# 等 L1_vegas 的官方表出来后，给 E5（owner 的效率轴剂量臂，E3+progress 抬档）打 val14（10 分片，CPU）。仓库内日志。
set -u
cd "$(dirname "$0")/.."
H=zoo@192.168.202.42; R=/home/zoo/rino_we/808-Scale-AD/Slipstream
log(){ echo "[$(date +%T)] $*"; }
until ssh -o BatchMode=yes $H "grep -q T7_VAL14_DONE $R/artifacts/t7-realmaps/val14/L1_vegas/table.txt 2>/dev/null" 2>/dev/null; do sleep 60; done
log "L1_vegas table present"
CK=$(ssh -o BatchMode=yes $H "ls $R/artifacts/t5-E5_lane_prog35-4x/ckpt/E5_lane_prog35/models/model_puffer_drive_*.pt | sort | tail -1")
log "E5 ckpt: $CK"
[ -n "$CK" ] || exit 2
scripts/t7_val14_run.sh "${CK#$R/}" E5_vegas 10 2>&1 | tail -1 | cut -c1-200
log "QUEUE_DONE"
