#!/bin/bash
# t7_insim_eval.sh -- 真实地图 in-sim 评测（gigaflow：bin 只贡献地图，agents 程序化重生成）。
# 口径与 E3 的 CARLA clean/mix 门禁**完全同式**（scripts/t3_eval_ckpt.py：carla_fast 面、
# 逐指标均值、n200），只换 map_dir——用于回答「训练地图池换成真实地图后，策略在真实地图上的
# in-sim 表现变了吗」。在本机（3060）或 lab42 纯 GPU 空闲时跑；lab42 上别与主训练抢卡。
#
# 用法：scripts/t7_insim_eval.sh <model.pt> <label> [n=200] [map_dir=artifacts/realmaps/bins_n3l1]
#   <model.pt> 所在目录的上两级需有 config.yaml（pufferl eval 靠它恢复架构：resolve_run_dir）。
# 产物：artifacts/t7-realmaps-local/insim-<label>-{clean,mix}/<label>/carla_fast/<face>_n<N>/
#       evaluation_summary.json（键：episode_return/score/collision_rate/offroad_rate/dnf_rate/
#       num_goals_reached/avg_speed_per_agent/...）
# 已知口径注意：
#   - 真实地图 bin 无 speed-zone section：评测面顶层 env.speed_limit_random_prob=0（benchmark.yaml），
#     与 RM 臂训练配置一致；对 E3（训练时 random_prob=1.0）是跨配置评测，读数需带此注脚。
#   - sg-one-north 全部车道、boston 绝大多数车道无限速：lane_limit 任务走内核回退限速。
#   - num_maps 必须等于 map_dir 里的 .bin 数（eval 按 (counter+i) % num_maps 取图，越界即错）。
set -euo pipefail
MODEL=$(readlink -f "${1:?model.pt}")
LABEL=${2:?label}
N=${3:-200}
MAPS=${4:-artifacts/realmaps/bins_n3l1}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
NM=$(ls "$MAPS"/*.bin | wc -l)
[ "$NM" -ge 1 ] || { echo "no .bin under $MAPS" >&2; exit 2; }
mkdir -p artifacts/t7-realmaps-local/logs
for FACE in clean mix; do
  EXTRA=()
  [ "$FACE" = mix ] && EXTRA=(--mix-face)
  OUT=artifacts/t7-realmaps-local/insim-$LABEL-$FACE
  rm -rf "$OUT"
  echo "[t7] $LABEL $FACE n=$N maps=$MAPS($NM) -> $OUT"
  PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    .venv/bin/python scripts/t3_eval_ckpt.py \
    --models "$MODEL" --label "$LABEL" --benchmark carla_fast --num-scenarios "$N" \
    --out "$OUT" "${EXTRA[@]}" \
    --extra-override "eval.map_dir=$MAPS" --extra-override "env.num_maps=$NM"
done
echo "[t7] done: $LABEL"
