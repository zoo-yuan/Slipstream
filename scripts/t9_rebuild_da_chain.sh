#!/bin/bash
# t9_rebuild_da_chain.sh -- DA bin 训练侧重建链（提案 v2.1 §2.3）：
# ① t7_rebuild_bins（zone 补丁 + 内核真值 cell cap 门 + preload 门）4 城 DA bin
#    -> $R/artifacts/realmaps/bins_z_da；
# ② 组装 bins_mix16n8_da 池（lane 内）：8 CARLA + 4 DA-bin + 4 dup（与 bins_mix16n8 同构）。
# 前置：artifacts/val14/bins_da/ 下 4 城 DA bin（t9_build_da_bins.sh 产物）。
set -u
LANE=$(cd "$(dirname "$0")/.." && pwd)
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
PY=$R/.venv/bin/python
BINS_DA=$R/artifacts/val14/bins_da
OUT_Z=$R/artifacts/realmaps/bins_z_da
POOL=$LANE/artifacts/realmaps/bins_mix16n8_da
log(){ echo "[$(date +%T)] $*"; }
mkdir -p "$OUT_Z" "$POOL"

cd "$LANE"
log "① t7_rebuild_bins (gates a+b) on 4 DA bins"
for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  log "   rebuild $M"
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$LANE $PY $R/scripts/t7_rebuild_bins.py \
    "$BINS_DA/nuplan__${M}.bin" --out-dir "$OUT_Z" \
    --manifest "$OUT_Z/manifest.json" --preload-gate >> "$LANE/logs/rebuild_da.log" 2>&1
  rc=$?
  log "   $M rc=$rc"
  if [ $rc -ne 0 ]; then log "REBUILD FAILED $M"; exit 3; fi
done
log "rebuild gates: $(grep -c '"passed": true' $LANE/logs/rebuild_da.log)/8"

log "② assemble pool $POOL"
rm -f "$POOL"/*.bin
for T in Town01 Town02 Town03 Town04 Town05 Town06 Town07 Town10HD; do
  ln -sf $R/pufferlib/resources/drive/binaries/carla/opendrive__${T}.bin "$POOL/carla__opendrive__${T}.bin"
done
for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  ln -sf $OUT_Z/nuplan__${M}.bin "$POOL/nuplan__${M}.bin"
  ln -sf $OUT_Z/nuplan__${M}.bin "$POOL/nuplan__${M}__dup.bin"
done
log "pool assembled: $(ls $POOL | wc -l) entries"
log "REBUILD_DA_CHAIN_DONE"
