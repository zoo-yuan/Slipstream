#!/bin/bash
# t9_fence_all.sh -- 门①栅栏连续性四城批跑（lane 内执行）。
set -u
LANE=$(cd "$(dirname "$0")/.." && pwd)
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
PY=$R/.venv/bin/python
cd "$LANE"
mkdir -p artifacts/l4mix
for M in us-nv-las-vegas-strip us-pa-pittsburgh-hazelwood us-ma-boston sg-one-north; do
  echo "=== $M"
  CUDA_VISIBLE_DEVICES= $PY scripts/t9_fence_continuity.py \
    --map $M \
    --bin $R/artifacts/val14/bins_da/nuplan__${M}.bin \
    --fingerprint $R/artifacts/val14/bins_da/nuplan__${M}.fingerprint.json \
    --maps-root /home/zoo/rino_we/nuplan/maps_root \
    --out artifacts/l4mix/fence_cont_${M}.json > /tmp/fc_${M}.log 2>&1
  RC=$?
  FRAC=$(grep -o 'uncovered_fraction[^,}]*' /tmp/fc_${M}.log | head -1)
  VERDICT=$(grep -o 'verdict[^,}]*' /tmp/fc_${M}.log | head -1)
  echo "rc=$RC $FRAC $VERDICT"
done
echo FENCE_ALL_DONE
