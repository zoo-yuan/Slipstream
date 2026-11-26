#!/bin/bash
# 补跑被砍掉的分片并合并出完整表（仓库内持久）。用法：t7_val14_finish.sh <LABEL_A> <LABEL_B> <CKPT> [N_B=3]
set -u
BASE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/val14
V=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/v14
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
A=${1:?}; BL=${2:?}; CKPT=${3:?}; NB=${4:-3}
cd $V
log(){ echo "[$(date +%T)] $*"; }
log "wait for first-launch shards 0-2 to finish"
until [ -f $BASE/$A/shard_0.rc.txt ] && [ -f $BASE/$A/shard_1.rc.txt ] && [ -f $BASE/$A/shard_2.rc.txt ]; do sleep 30; done
log "first launch rc: $(cat $BASE/$A/shard_0.rc.txt $BASE/$A/shard_1.rc.txt $BASE/$A/shard_2.rc.txt | tr '\n' ' ') ; free_g=$(free -g | awk 'NR==2{print $7}')"
awk -F'\t' '$1>=3 {print $2}' $BASE/$A/plan.tsv > $BASE/$BL.tokens.txt
log "remaining tokens: $(wc -l < $BASE/$BL.tokens.txt)"
CUDA_VISIBLE_DEVICES= NUPLAN_VAL_DB_DIR=/home/zoo/rino_we/nuplan/val_good CITY_BIN_DIR=$R/artifacts/val14/bins \
  bash scripts/val14_shard.sh "$CKPT" "$BASE/$BL.tokens.txt" vegas "$NB" "$BASE/$BL" > $BASE/$BL.launch.log 2>&1
log "second launch rc=$?; see $BASE/$BL.launch.log"
ARGS=""; for i in 0 1 2; do ARGS="$ARGS $BASE/$A/shard_$i"; done
for i in $(seq 0 $((NB-1))); do ARGS="$ARGS $BASE/$BL/shard_$i"; done
CUDA_VISIBLE_DEVICES= $PY scripts/val14_pdm.py $ARGS --expect-tokens $BASE/$A/tokens.txt --label "$A" \
   --json $BASE/$A/table.json --per-scenario $BASE/$A/per_scenario.csv > $BASE/$A/table.txt 2>&1
log "pdm rc=$? -> $BASE/$A/table.txt"; echo T7_VAL14_FINISH_DONE
