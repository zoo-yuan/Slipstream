#!/bin/bash
# t7_val14_run.sh -- 在 lab42 上（纯 CPU）给一个 ckpt 打 val14 官方口径 PDM 表（分片并行）。
# 2026-11-26 夜战入口：封装 scripts/val14_shard.sh + scripts/val14_pdm.py（已独立对拍：重建表 ==
# devkit final_score 行；分片与串行逐场景一致）。远端日志/产物一律放仓库内（/tmp 易失）。
#
# 用法：scripts/t7_val14_run.sh <ckpt 路径(必须在 lab42 上存在)> <label> [N=8] [token 文件=tokens_vegas.txt]
#   例：scripts/t7_val14_run.sh artifacts/t7-realmaps/RM_n3l1-final-backup/models/model_puffer_drive_001855.pt RM_n3l1_vegas 8
#   ckpt 相对路径以远端仓根 R 为基准；其上两级需有 config.yaml（pufferl eval 恢复架构用）。
# 产物：R/artifacts/t7-realmaps/val14/<label>/{shard_0..N-1, logs/, table.txt, table.json, per_scenario.csv}
#       + R/artifacts/t7-realmaps/val14/<label>.launch.log（启动日志）
# 幂等性：OUT 已存在即拒绝（换 label），避免把不同模型的行混进一张表（val14_pdm 默认拒绝重复 token）。
# 分母口径：token 文件里的全部 token；val14_pdm --expect-tokens 做覆盖校验（缺/多都会以 rc=4 报出）。
# 显存/内存：纯 CPU；每分片一个 nuPlan 进程（约 3-4GB 常驻）——N=8 ≈ 32GB，先看 free -g。
set -euo pipefail
CKPT=${1:?ckpt path on lab42}
LABEL=${2:?label}
N=${3:-8}
TOKENS=${4:-tokens_vegas.txt}
H=zoo@192.168.202.42
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
V=$R/artifacts/t7-realmaps/lanes/v14          # v14 车道 overlay（scripts/val14_shard.sh 已部署）
BASE=$R/artifacts/t7-realmaps/val14
[ "$N" -ge 1 ] || { echo "N must be >= 1" >&2; exit 2; }
case "$CKPT" in /*) ;; *) CKPT=$R/$CKPT ;; esac
printf '%s\n' "
set -u
R=$R; V=$V; BASE=$BASE; CKPT=$CKPT; LABEL=$LABEL; N=$N; TOKENS=$TOKENS
export BASE LABEL CKPT N TOKENS R   # 内层 bash -c 需要（2026-11-26 23:45 首发失败：未 export → 路径展开成 /table.txt）
PY=$R/.venv/bin/python; export PY   # 这条 ssh 路径不经过 t7_deploy --sh，PY 从未定义 → 聚合步 'scripts/val14_pdm.py: 权限不够'（A1/L1 两次，2026-11-27 01:40 修）
[ -f \"\$CKPT\" ] || { echo \"no ckpt on lab42: \$CKPT\" >&2; exit 2; }
[ -e \"\$BASE/\$LABEL\" ] && { echo \"OUT exists: \$BASE/\$LABEL (use a new label)\" >&2; exit 3; }
mkdir -p \"\$BASE\"
cd \"\$V\"
echo \"[\$(date +%T)] launch \$LABEL ckpt=\$CKPT N=\$N tokens=\$TOKENS free_g=\$(free -g | awk 'NR==2{print \$7}')\"
CUDA_VISIBLE_DEVICES= NUPLAN_VAL_DB_DIR=/home/zoo/rino_we/nuplan/val_good CITY_BIN_DIR=\$R/artifacts/val14/bins \
  setsid nohup bash -c '
    bash scripts/val14_shard.sh \"\$CKPT\" \"\$R/artifacts/val14/full543-16x/\$TOKENS\" vegas \"\$N\" \"\$BASE/\$LABEL\"
    PDM_ARGS=\$(for i in \$(seq 0 \$((\$N - 1))); do printf \"%s/shard_%d \" \"\$BASE/\$LABEL\" \"\$i\"; done)
    CUDA_VISIBLE_DEVICES= \$PY scripts/val14_pdm.py \$PDM_ARGS --expect-tokens \"\$BASE/\$LABEL/tokens.txt\" --label \"\$LABEL\" \
        --json \"\$BASE/\$LABEL/table.json\" --per-scenario \"\$BASE/\$LABEL/per_scenario.csv\" > \"\$BASE/\$LABEL/table.txt\" 2>&1
    echo \"PDM_RC=\$?\" >> \"\$BASE/\$LABEL/table.txt\"
    echo T7_VAL14_DONE >> \"\$BASE/\$LABEL/table.txt\"
  ' > \"\$BASE/\$LABEL.launch.log\" 2>&1 < /dev/null &
sleep 8
echo \"[\$(date +%T)] launched; procs=\$(pgrep -fc val14_shard.sh) ; log=\$BASE/\$LABEL.launch.log\"
" | ssh -o BatchMode=yes "$H" 'bash -s'
