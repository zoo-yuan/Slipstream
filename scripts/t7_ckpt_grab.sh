#!/bin/bash
# t7_ckpt_grab.sh -- 轮询 lab42 上某个 sweep 臂的 models/ 目录，把出现过的每个 ckpt 拉回本地
# （sweep 只保留最新 ckpt：每 185 epoch 覆盖一次，不抓就没了）。只读远端、不删远端。
# 用法：setsid nohup scripts/t7_ckpt_grab.sh <ARM> <remote art-dir ckpt dir rel R> > log 2>&1 &
set -u
ARM=${1:?arm}; DIR=${2:?remote ckpt dir rel to repo root}
H=zoo@192.168.202.42; R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$(dirname "$0")/.."; L=artifacts/t7-realmaps-local/$ARM-ckpts; mkdir -p $L
log(){ echo "[$(date +%T)] $*"; }
log "grab start $ARM ($DIR)"
for i in $(seq 1 400); do
  LIST=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $H "ls $R/$DIR/models/ 2>/dev/null" 2>/dev/null) || { sleep 60; continue; }
  for f in $LIST; do
    [ -f "$L/$f" ] || { scp -q $H:$R/$DIR/models/$f $L/ && [ -s "$L/$f" ] && log "pulled $f $(stat -c %s $L/$f)"; }
  done
  ssh -o BatchMode=yes -o ConnectTimeout=10 $H "test -f $R/$DIR/config.yaml" 2>/dev/null && { [ -f $L/config.yaml ] || scp -q $H:$R/$DIR/config.yaml $L/; }
  [ -f "$L/final_model.pt" ] && [ -f "$L/model_puffer_drive_001855.pt" ] && { log "final present; stop"; break; }
  sleep 60
done
log "grab end"
