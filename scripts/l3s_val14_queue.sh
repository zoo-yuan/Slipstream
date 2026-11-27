#!/bin/bash
# l3s_val14_queue.sh -- 顺序跑若干 L3S val14（每参一个 l3s_val14_run.sh；RAM 闸在 run 内）。
# 用法：bash scripts/l3s_val14_queue.sh <ckpt> <label> [<ckpt> <label> ...]
# 启停：scripts/pidfile.sh start l3sval14a / l3sval14b（两条队列并行，每条内部顺序）。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l3sweep
while [ $# -ge 2 ]; do
  CKPT=$1; LABEL=$2; shift 2
  echo "[$(date +%T)] queue: val14 $LABEL ckpt=$CKPT"
  bash "$LANE/scripts/l3s_val14_run.sh" "$CKPT" "$LABEL" 10
  echo "[$(date +%T)] queue: $LABEL done"
done
echo "[$(date +%T)] QUEUE_EMPTY"
