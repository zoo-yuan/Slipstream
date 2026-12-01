#!/bin/bash
# t9_build_da_bins.sh -- DA 裁剪 bin 构建链（2026-12-01 门2，提案 v2.1 §2.3）。
# ①字节回归：--da-clip off 重建 vegas，md5 对比现存官方 bin（必须一致，否则补丁动了旧路径）；
# ②4 城 --da-clip full -> $R/artifacts/val14/bins_da/（val 用 vegas；训练基底同目录）；
# ③逐城打印 da_clip stats（gap/实体数/margin）入日志（分母纪律）。
# 用法（lab42，lane 内）：bash scripts/t9_build_da_bins.sh   [在 l4mix lane cwd 下]
set -u
LANE=$(cd "$(dirname "$0")/.." && pwd)
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
PY=$R/.venv/bin/python
MAPS_ROOT=/home/zoo/rino_we/nuplan/maps_root
OUT=$R/artifacts/val14/bins_da
OLD=$R/artifacts/val14/bins
REG=/tmp/daclip_regression
mkdir -p "$OUT" "$REG"
log(){ echo "[$(date +%T)] $*"; }

log "① byte regression: vegas --da-clip off -> $REG"
cd "$LANE"
CUDA_VISIBLE_DEVICES= $PY scripts/val14_build_city_bins.py --map us-nv-las-vegas-strip \
  --maps-root $MAPS_ROOT --output-dir $REG > $REG/build_vegas_off.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then log "REGRESSION BUILD FAILED rc=$rc"; exit 1; fi
md5_new=$(md5sum $REG/nuplan__us-nv-las-vegas-strip.bin | awk '{print $1}')
md5_old=$(md5sum $OLD/nuplan__us-nv-las-vegas-strip.bin | awk '{print $1}')
log "md5 off-build=$md5_new official=$md5_old"
if [ "$md5_new" != "$md5_old" ]; then
  log "BYTE REGRESSION: --da-clip off 产物与官方 bin 不一致——补丁污染了旧路径，中止"
  exit 2
fi
log "byte regression OK"

for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  log "② da-clip full: $M"
  CUDA_VISIBLE_DEVICES= $PY scripts/val14_build_city_bins.py --map $M \
    --maps-root $MAPS_ROOT --output-dir $OUT --da-clip full > $OUT/build_${M}.log 2>&1
  rc=$?
  log "   $M rc=$rc $(grep -o 'n_entities[^,}]*' $OUT/nuplan__${M}.fingerprint.json 2>/dev/null | head -1)"
  if [ $rc -ne 0 ]; then log "BUILD FAILED $M"; exit 3; fi
done
log "ALL DA BINS DONE -> $OUT"
