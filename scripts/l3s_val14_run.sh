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
# 2026-11-30：val 库 1286 个 log db 里 13 个 malformed（非本仓资产，共享盘）；nuPlan builder
# 全根扫描即撞死（11-27 21:32 四个 L3S val14 全部 PDM_RC=3）。255 token 实测一个都不落在
# 坏库（交集 0）→ 传 scenario_filter.log_names 只开 108 个好库（名单源自 E3 表的 log_name 集）。
LN_FILE=$V/val14_vegas255_log_names.txt
if [ -s "$LN_FILE" ]; then
  LN_JSON=$(awk 'BEGIN{ORS="";print "["} NR>1{print ","} {printf "\"%s\"", $0} END{print "]"}' "$LN_FILE")
  export EXTRA_HYDRA="scenario_filter.log_names=$LN_JSON"
  echo "[$(date +%T)] log_names filter: $(wc -l < $LN_FILE) logs (bypassing 13 malformed dbs)"
fi
while [ "$(free -g | awk 'NR==2{print $7}')" -lt 45 ]; do
  echo "[$(date +%T)] RAM gate: avail<45G, wait"; sleep 60
done
cd "$V"
# 口径对齐 t7_val14_run.sh：这两个 env 在拆独立脚本时曾丢失（2026-11-30 10:12 L3S 重跑 26 个
# 仿真 FileNotFoundError 于 CITY_BIN_DIR 的 lane 相对回退路径）；必须 export 给 shard→run→planner。
export NUPLAN_VAL_DB_DIR=${NUPLAN_VAL_DB_DIR:-/media/pc/data2/rino_we/nuplan/nuplan-v1.1-val-extracted/nuplan-v1.1_val/data/cache/val}
# 2026-11-30 00:35 L4 修复：旧默认 val_good 不含 "nuplan-v1.1" 版本子串，devkit
# ValueError（L4_RM_mix_ft_n8_180M PDM_RC=3）；L3S 成功轮实证的 extracted 路径钉为默认。
export CITY_BIN_DIR=${CITY_BIN_DIR:-$R/artifacts/val14/bins}
bash scripts/val14_shard.sh "$CKPT" "$R/artifacts/val14/full543-16x/$TOKENS" vegas "$N" "$BASE/$LABEL"
PDM_ARGS=$(for i in $(seq 0 $((N - 1))); do printf "%s/shard_%d " "$BASE/$LABEL" "$i"; done)
CUDA_VISIBLE_DEVICES= $PY scripts/val14_pdm.py $PDM_ARGS --expect-tokens "$BASE/$LABEL/tokens.txt" --label "$LABEL" \
  --json "$BASE/$LABEL/table.json" --per-scenario "$BASE/$LABEL/per_scenario.csv" > "$BASE/$LABEL/table.txt" 2>&1
echo "PDM_RC=$?" >> "$BASE/$LABEL/table.txt"
echo T7_VAL14_DONE >> "$BASE/$LABEL/table.txt"
