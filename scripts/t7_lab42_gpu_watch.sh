#!/bin/bash
# 每 5 分钟测一次 lab42 新进程能否建 CUDA 上下文（2026-11-26 23:30 起两张卡都失败；已有上下文不受影响）。
# 恢复时写 RECOVERED 行并退出——供主会话决定是否把训练搬回 lab42。
H=zoo@192.168.202.42; R=/home/zoo/rino_we/808-Scale-AD/Slipstream
while true; do
  OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=15 $H "cd $R && CUDA_VISIBLE_DEVICES=0 timeout 40 .venv/bin/python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null" 2>/dev/null | tail -1)
  echo "[$(date +%T)] lab42 cuda_available(GPU0 new ctx)=${OUT:-ssh-fail}"
  [ "$OUT" = "True" ] && { echo "[$(date +%T)] RECOVERED"; exit 0; }
  sleep 300
done
