#!/bin/bash
# t9_c3b_build_chain.sh -- C3b 构建链（提案 c3-aoi-cluster v2.1 §2.3）：
#   ① 4 城 --aoi（选址 JSON 的 bbox）+ --da-clip full -> $R/artifacts/val14/bins_aoi/
#   ② t7_rebuild_bins（zone + 内核 gates）-> $R/artifacts/realmaps/bins_z_aoi/
#   ③ 池 bins_mix16c4（8 CARLA + 4 簇 + 4 簇 dup）
# 用法：lane 内 nohup bash scripts/t9_c3b_build_chain.sh
set -u
LANE=$(cd "$(dirname "$0")/.." && pwd)
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
PY=$R/.venv/bin/python
MAPS_ROOT=/home/zoo/rino_we/nuplan/maps_root
OUT=$R/artifacts/val14/bins_aoi
OUT_Z=$R/artifacts/realmaps/bins_z_aoi
POOL=$LANE/artifacts/realmaps/bins_mix16c4
SEL=$LANE/artifacts/l4mix
log(){ echo "[$(date +%T)] $*"; }
mkdir -p "$OUT" "$OUT_Z" "$POOL" "$LANE/logs"

cd "$LANE"
declare -A AOI
AOI[us-nv-las-vegas-strip]="664048.6370318935,3994851.6381763495,666048.6370318935,3996851.6381763495"
AOI[us-pa-pittsburgh-hazelwood]="587261.0197969247,4473849.320388346,589261.0197969247,4475849.320388346"
AOI[us-ma-boston]="330653.689337332,4689300.714794989,332653.689337332,4691240.69607025"
AOI[sg-one-north]="363328.0207134782,142791.86725495997,365328.0207134782,144731.5314115055"

for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  log "① build --aoi --da-clip full: $M"
  CUDA_VISIBLE_DEVICES= $PY scripts/val14_build_city_bins.py --map $M \
    --maps-root $MAPS_ROOT --output-dir $OUT --da-clip full \
    --aoi "${AOI[$M]}" > $OUT/build_aoi_${M}.log 2>&1
  rc=$?
  log "   $M rc=$rc"
  [ $rc -ne 0 ] && { log "BUILD FAILED $M"; exit 3; }
done

log "② t7_rebuild (gates) -> bins_z_aoi"
for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$LANE $PY $R/scripts/t7_rebuild_bins.py \
    "$OUT/nuplan__${M}.bin" --out-dir "$OUT_Z" \
    --manifest "$OUT_Z/manifest.json" --preload-gate >> "$LANE/logs/rebuild_aoi.log" 2>&1
  log "   $M rc=$?"
  [ $? -ne 0 ] && { log "REBUILD FAILED $M"; exit 4; }
done

log "③ pool bins_mix16c4"
for T in Town01 Town02 Town03 Town04 Town05 Town06 Town07 Town10HD; do
  ln -sf $R/pufferlib/resources/drive/binaries/carla/opendrive__${T}.bin "$POOL/carla__opendrive__${T}.bin"
done
for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  ln -sf $OUT_Z/nuplan__${M}.bin "$POOL/nuplan__${M}.bin"
  ln -sf $OUT_Z/nuplan__${M}.bin "$POOL/nuplan__${M}__dup.bin"
done
log "pool entries: $(ls $POOL | wc -l)"
log "C3B_BUILD_DONE"
