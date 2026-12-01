#!/bin/bash
# t9_c1_chain.sh -- 组合臂 C1 主链（提案 v2.1 §5/§8；GPU1）：
#   P7 飞行检查（L4 ckpt 在 DA 池 in-sim，门：offroad_rate ≤2× 旧池、return 劣化 ≤10%）
#   → C1 训练（RM_mix_ft_n8_da，16x80，lr 2.5e-4，180M，E3 初始化）
#   → 臂毕自动 eval（clean + mix）
#   → 入队 6 跑 val14 官方 255（2×2+2 矩阵，按提案 §5 优先级）
# 注意：#1/#2/#4/#5g 不等训练（t9_val14_queue_da.sh 可先起——本链自己起，训练完入队 #3/#5m）。
# 启停：scripts/pidfile.sh start c1（lane/.pids/）；日志 logs/c1_chain.log。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }

STEPS=180000000
BUDGET=5400
OLD_POOL=$LANE/artifacts/realmaps/bins_mix16n8
DA_POOL=$LANE/artifacts/realmaps/bins_mix16n8_da
L4_CKPT=$LANE/artifacts/l4mix/RM_mix_ft_n8/ckpt/RM_mix_ft_n8/models/model_puffer_drive_001098.pt

# ---------- P7 飞行检查（minimax#1：offroad episode-killer 前置） ----------
# 基线口径教训（2026-12-01 实测）：L4 臂毕 eval-mix 只跑了 CARLA 面（benchmark env
# 默认 map_dir），从未上过 nuPlan 图——旧基线必须用同 override 跑旧池（p7-L4-oldpool）。
log "P7 preflight: L4 ckpt on DA pool (in-sim mix face n200)"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $R/.venv/bin/python scripts/t3_eval_ckpt.py --models "$L4_CKPT" --label L4_da \
  --benchmark carla_fast --num-scenarios 200 --mix-face \
  --extra-override env.map_dir="$DA_POOL" --extra-override env.num_maps=16 \
  --out "$LANE/artifacts/l4mix/p7-L4-da" > logs/p7_da.log 2>&1
P7RC=$?
log "P7(DA) rc=$P7RC"
if [ $P7RC -ne 0 ]; then
  log "P7 FAILED —— 不开训（提案 §4：违例则查 margin/offroad_behavior 后重测）"
  log "C1_CHAIN_ABORT_P7"
  exit 1
fi
if [ ! -f "$LANE/artifacts/l4mix/p7-L4-oldpool/L4_old/carla_fast/mix_n200/episode_metrics.csv" ]; then
  log "P7 baseline: L4 ckpt on OLD pool (same override)"
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $R/.venv/bin/python scripts/t3_eval_ckpt.py --models "$L4_CKPT" --label L4_old \
    --benchmark carla_fast --num-scenarios 200 --mix-face \
    --extra-override env.map_dir="$OLD_POOL" --extra-override env.num_maps=16 \
    --out "$LANE/artifacts/l4mix/p7-L4-oldpool" > logs/p7_oldpool.log 2>&1 || log "P7 baseline FAILED (用 DA 面绝对值判)"
fi
$R/.venv/bin/python - <<'PYEOF' > logs/p7_verdict.txt 2>&1
import csv, json
from collections import defaultdict
from pathlib import Path
lane = Path("/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix")

def nuplan_stats(path):
    rows = list(csv.DictReader(open(path)))
    per = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in rows:
        if not r["map_name"].startswith("nuplan"):
            continue
        m = r["map_name"].replace("__dup", "")
        per[m][0] += float(r["dnf_rate"])
        per[m][1] += float(r["offroad_rate"])
        per[m][2] += float(r["num_goals_reached"])
        per[m][3] += 1
    n = sum(v[3] for v in per.values())
    return {"dnf": sum(v[0] for v in per.values()) / n,
            "offroad": sum(v[1] for v in per.values()) / n,
            "goals": sum(v[2] for v in per.values()) / n, "n": n}

da = nuplan_stats(lane / "artifacts/l4mix/p7-L4-da/L4_da/carla_fast/mix_n200/episode_metrics.csv")
base_p = lane / "artifacts/l4mix/p7-L4-oldpool/L4_old/carla_fast/mix_n200/episode_metrics.csv"
base = nuplan_stats(base_p) if base_p.exists() else None
verdict = {"da_pool_nuplan": da, "old_pool_nuplan": base}
if base:
    offr_ok = da["offroad"] <= 2.0 * base["offroad"] if base["offroad"] > 0 else da["offroad"] <= 0.10
    dnf_ok = da["dnf"] <= 1.10 * base["dnf"] if base["dnf"] > 0 else da["dnf"] <= 0.20
    verdict["gates"] = {"offroad_le_2x": offr_ok, "dnf_le_1.10x": dnf_ok}
    ok = offr_ok and dnf_ok
else:
    ok = da["dnf"] <= 0.90
print(json.dumps(verdict, indent=1))
print("P7_VERDICT", "PASS" if ok else "FAIL")
PYEOF
cat logs/p7_verdict.txt
if grep -q "P7_VERDICT FAIL" logs/p7_verdict.txt; then
  log "P7 VERDICT FAIL —— 不开训，回路线门（margin/offroad_behavior 复议）"
  log "C1_CHAIN_ABORT_P7_VERDICT"
  exit 2
fi
log "P7 PASSED"

# ---------- C1 训练 ----------
log "C1 train start: RM_mix_ft_n8_da face=16x80 gpu1 steps=$STEPS"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $R/.venv/bin/python scripts/t3_sweep.py --seed 42 --only-arm RM_mix_ft_n8_da --face 16x80 \
  --arm-steps $STEPS --arm-budget-s $BUDGET --total-budget-s $BUDGET \
  --art-dir "$LANE/artifacts/l4mix/RM_mix_ft_n8_da" --allow-kernel-drift > "logs/train_c1.log" 2>&1
log "train rc=$?"
C="$LANE/artifacts/l4mix/RM_mix_ft_n8_da/ckpt/RM_mix_ft_n8_da"
CK=$(ls "$C/models/"model_puffer_drive_*.pt 2>/dev/null | sort | tail -1)
if [ -z "$CK" ] || [ ! -f "$C/config.yaml" ]; then
  log "no final ckpt/config under $C; abort val14"
  log "C1_CHAIN_DONE_TRAIN_ONLY"
  exit 3
fi
log "C1 ckpt=$CK"

# ---------- 2×2+2 val14 矩阵（双队列：本链 = 队列 B；队列 A = t9_val14_queue_a.sh
# 已先行启动 E3@old 锚 / L4@old / L4@new——它们不等训练，提案 §5 glm#5 错峰） ----------
BINS_OLD=$R/artifacts/val14/bins
BINS_DA=$R/artifacts/val14/bins_da
E3_CKPT=/media/pc/data2/rino_we/808-Scale-AD/Slipstream/artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1/models/model_puffer_drive_001855.pt

run(){ # label ckpt bindir
  log "val14 $1 bin=$3"
  CITY_BIN_DIR="$3" bash "$LANE/scripts/t9_val14_run_da.sh" "$2" "$1" 10
  log "val14 $1 done (table.txt 末行 T9_VAL14_DONE 为准)"
}
# 队列 B（训练后）：#3 主读数 C1@新bin > #2 E3@新bin > #5m C1@旧bin（归因细胞）
run "C1_da_180M"      "$CK"       "$BINS_DA"
run "E3_da_bin"       "$E3_CKPT"  "$BINS_DA"
run "C1_old_bin"      "$CK"       "$BINS_OLD"
log "C1_CHAIN_DONE"
