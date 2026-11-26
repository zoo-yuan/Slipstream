#!/bin/bash
# t7_deploy.sh -- 夜战车道部署助手（2026-11-26）。把本地脚本安全放进 lab42 的车道 overlay 执行。
# 背景：overlay 的 scripts/ 里每个文件都是指向主检出的**符号链接**；直接 scp 会穿过链接
#       覆盖主检出的文件（三副本事故的温床）。本脚本先 unlink 再拷，只碰 overlay。
# 用法：
#   scripts/t7_deploy.sh <lane> <file...>            部署文件（相对路径保持，落 overlay 根下）
#   scripts/t7_deploy.sh --sh <lane> '<cmd string>'  在 overlay 根目录用远端 bash 执行 cmd
#       远端环境：cwd=overlay 根；PY=主检出 venv python；PYTHONPATH=overlay；CUDA_VISIBLE_DEVICES=（纯 CPU）
#       例：scripts/t7_deploy.sh --sh g1fix '$PY -c "import os; print(os.getcwd())"'
#       长任务一律在 cmd 里 setsid nohup ... > logs/x.log 2>&1 & 脱离会话，并回读日志确认产物侧效应。
set -euo pipefail
H=zoo@192.168.202.42
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
if [ "${1:-}" = "--sh" ]; then
  lane=${2:?lane}; cmd=${3:?cmd}
  printf '%s\n' "$cmd" | ssh -o BatchMode=yes "$H" "cd $R/artifacts/t7-realmaps/lanes/$lane && mkdir -p artifacts logs && CUDA_VISIBLE_DEVICES= PYTHONPATH=$R/artifacts/t7-realmaps/lanes/$lane PY=$R/.venv/bin/python bash -s"
  exit $?
fi
lane=${1:?lane}; shift
base=$R/artifacts/t7-realmaps/lanes/$lane
for f in "$@"; do
  [ -f "$f" ] || { echo "no such file: $f" >&2; exit 2; }
  b=$(basename "$f"); d=$(dirname "$f")
  ssh -o BatchMode=yes "$H" "mkdir -p $base/$d; test -L $base/$f && rm -f $base/$f || true"
  scp -q "$f" "$H:$base/$f"
  echo "[deploy] $lane <- $f"
done
