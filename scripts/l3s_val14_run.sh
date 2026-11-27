#!/bin/bash
# l3s_val14_run.sh -- L3S 小扫的 val14 官方口径单跑（t7_val14_run.sh 内块的独立脚本版）。
# 为什么要独立（2026-11-27 21:30 事故）：RAM 闸与 val14 内块此前嵌在 chain 脚本的单引号
# bash -c '...' 里，awk 的单引号把外层字符串截断 → 四个 val14 秒挂、零分片目录、白等 6 小时。
# 规矩：嵌套命令一律拆独立脚本传参，不再往单引号块里塞带单引号的代码。
# 用法：bash scripts/l3s_val14_run.sh <ckpt 绝对路径> <label> [N=10]
# 产物/口径/幂等同 t7_val14_run.sh（OUT=table.json 存在即跳过）；RAM 闸：avail<45G 等待。
set -u
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
V=$R/artifacts/t7-realmaps/lanes/v14
PY=$R/.venv/bin/python
BASE=$R/artifacts/t7-realmaps/val14
CKPT=${1:?ckpt absolute path}
LABEL=${2:?label}
N=${3:-10}
TOKENS=tokens_vegas.txt
[ -f "$CKPT" ] || { echo "no ckpt: $CKPT" >&2; exit 2; }
[ -e "$BASE/$LABEL/table.json" ] && { echo "table.json exists: $LABEL, skip"; exit 0; }
while [ "$(free -g | awk 'NR==2{print $7}')" -lt 45 ]; do
  echo "[$(date +%T)] RAM gate: avail<45G, wait"; sleep 60
done
cd "$V"
bash scripts/val14_shard.sh "$CKPT" "$R/artifacts/val14/full543-16x/$TOKENS" vegas "$N" "$BASE/$LABEL"
PDM_ARGS=$(for i in $(seq 0 $((N - 1))); do printf "%s/shard_%d " "$BASE/$LABEL" "$i"; done)
CUDA_VISIBLE_DEVICES= $PY scripts/val14_pdm.py $PDM_ARGS --expect-tokens "$BASE/$LABEL/tokens.txt" --label "$LABEL" \
  --json "$BASE/$LABEL/table.json" --per-scenario "$BASE/$LABEL/per_scenario.csv" > "$BASE/$LABEL/table.txt" 2>&1
echo "PDM_RC=$?" >> "$BASE/$LABEL/table.txt"
echo T7_VAL14_DONE >> "$BASE/$LABEL/table.txt"
