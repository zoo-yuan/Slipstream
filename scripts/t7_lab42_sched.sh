#!/bin/bash
# 夜战 lab42 CPU 排队（2026-11-27 01:08）：G1 v9 三个评测在 CPU 模式各吃 ~40 核，加上 TT rollout 共 6 个，
# 负载冲到 268/192 核。做法：先暂停 A1/L1 的评测（连当前子进程），E3 跑完一个放一个；最后恢复 TT run_2..5。
set -u
G=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/g1fix
P=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/tt/rollouts_a1/pids.txt
log(){ echo "[$(date +%T)] $*"; }
pause(){ # $1 = label pattern of the g1_eval parent
  for pp in $(pgrep -f "g1_eval.py --run-evals.*g1_results_v9_$1\.json"); do
    for c in $(pgrep -P $pp); do kill -STOP $c 2>/dev/null; done
    kill -STOP $pp 2>/dev/null && log "paused $1 parent $pp children: $(pgrep -P $pp | tr '\n' ' ')"
  done; }
resume(){ for pp in $(pgrep -f "g1_eval.py --run-evals.*g1_results_v9_$1\.json"); do
    for c in $(pgrep -P $pp); do kill -CONT $c 2>/dev/null; done
    kill -CONT $pp 2>/dev/null && log "resumed $1 parent $pp"; done; }
pause A1; pause L1
until [ -f $G/artifacts/g1/v9/g1_results_v9_E3.json ]; do sleep 15; done; log "E3 v9 done"
resume A1; until [ -f $G/artifacts/g1/v9/g1_results_v9_A1.json ]; do sleep 15; done; log "A1 v9 done"
resume L1; until [ -f $G/artifacts/g1/v9/g1_results_v9_L1.json ]; do sleep 15; done; log "L1 v9 done"
for i in 2 3 4 5; do pid=$(awk -F'\t' -v i=$i '$2==i {print $3}' $P); [ -n "$pid" ] && kill -CONT $pid 2>/dev/null && log "resumed TT run_$i ($pid)"; done
log "SCHED_DONE"
