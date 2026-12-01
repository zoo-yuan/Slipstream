#!/bin/bash
# t9_val14_run_da.sh -- 官方 255 口径单跑（DA 裁剪战役版，2026-12-01）。
# 与 l3s_val14_run.sh 的差异（全部显式参数化，无暗源）：
#   ① NUPLAN_VAL_DB_DIR 钉 retry-3（108/108 所需库全在，255/255 可解析——
#      t9_val255_coverage + val14_pick_tokens 双重实测）；
#   ② CITY_BIN_DIR 可传（旧 bins 或 bins_da——2×2 矩阵的轴）；
#   ③ tokens 255 官方全量（--expect-tokens 校验）；log_names 过滤沿用 108 好库名单。
# 用法：CITY_BIN_DIR=... bash scripts/t9_val14_run_da.sh <ckpt 绝对路径> <label> [N=10]
# 产物：$BASE/<label>/{table.json, per_scenario.csv, tokens.txt, table.txt}
set -u
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
V=$R/artifacts/t7-realmaps/lanes/v14
PY=$R/.venv/bin/python
BASE=$R/artifacts/t7-realmaps/val14
CKPT=${1:?ckpt absolute path}
LABEL=${2:?label}
N=${3:-10}
CITY_BIN_DIR=${CITY_BIN_DIR:?export CITY_BIN_DIR (old bins or bins_da)}
TOKENS=$R/artifacts/val14/full543-16x/tokens_vegas.txt
[ -f "$CKPT" ] || { echo "no ckpt: $CKPT" >&2; exit 2; }
[ -e "$BASE/$LABEL/table.json" ] && { echo "table.json exists: $LABEL, skip"; exit 0; }
LN_FILE=$V/val14_vegas255_log_names.txt
if [ -s "$LN_FILE" ]; then
  LN_JSON=$(awk 'BEGIN{ORS="";print "["} NR>1{print ","} {printf "\"%s\"", $0} END{print "]"}' "$LN_FILE")
  export EXTRA_HYDRA="scenario_filter.log_names=$LN_JSON"
  echo "[$(date +%T)] log_names filter: $(wc -l < $LN_FILE) logs"
fi
while [ "$(free -g | awk 'NR==2{print $7}')" -lt 45 ]; do
  echo "[$(date +%T)] RAM gate: avail<45G, wait"; sleep 60
done
cd "$V"
# 硬钉（023386f / 2026-11-30 教训：队列级 env 暗源压默认值——不用条件默认）
export NUPLAN_VAL_DB_DIR=/media/pc/data2/rino_we/nuplan/nuplan-v1.1-val-extracted-retry-3/nuplan-v1.1_val/data/cache/val
export CITY_BIN_DIR="$CITY_BIN_DIR"
echo "[$(date +%T)] run $LABEL bin_dir=$CITY_BIN_DIR db=retry-3"
bash scripts/val14_shard.sh "$CKPT" "$TOKENS" vegas "$N" "$BASE/$LABEL"
PDM_ARGS=$(for i in $(seq 0 $((N - 1))); do printf "%s/shard_%d " "$BASE/$LABEL" "$i"; done)
CUDA_VISIBLE_DEVICES= $PY scripts/val14_pdm.py $PDM_ARGS --expect-tokens "$TOKENS" --label "$LABEL" \
  --json "$BASE/$LABEL/table.json" --per-scenario "$BASE/$LABEL/per_scenario.csv" > "$BASE/$LABEL/table.txt" 2>&1
echo "PDM_RC=$?" >> "$BASE/$LABEL/table.txt"
echo T9_VAL14_DONE >> "$BASE/$LABEL/table.txt"
