#!/bin/bash
# t9_c2_chain.sh -- C2 主链（offroad_behavior 解耦，提案 c2-offroad-decouple-proposal v2，glm approve）：
#   训练 RM_mix_ft_n8_da_ig（C1 配方 + env.offroad_behavior=ignore，唯一变量，GPU1，180M）
#   → 臂毕自动 eval（stop 语义，次级参考）
#   → 手动双面 eval（CLI env.offroad_behavior=ignore，与训练语义匹配 = 主无害读数，minimax#8）
#   → 官方 255 单跑（CITY_BIN_DIR=bins_da）
#   → 训练曲线机理对比（C1 vs C2：offroad_rate/dnf/ret，非门）
# 启停：scripts/pidfile.sh start c2（lane/.pids/）；日志 logs/c2_chain.log。
set -u
LANE=/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix
R=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd "$LANE"
log(){ echo "[$(date +%T)] $*"; }

STEPS=180000000
BUDGET=5400
ARM=RM_mix_ft_n8_da_ig
DA_POOL=$LANE/artifacts/realmaps/bins_mix16n8_da
BINS_DA=$R/artifacts/val14/bins_da

log "C2 train start: $ARM face=16x80 gpu1 steps=$STEPS"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $R/.venv/bin/python scripts/t3_sweep.py --seed 42 --only-arm $ARM --face 16x80 \
  --arm-steps $STEPS --arm-budget-s $BUDGET --total-budget-s $BUDGET \
  --art-dir "$LANE/artifacts/l4mix/$ARM" --allow-kernel-drift > "logs/train_c2.log" 2>&1
log "train rc=$?"

# 枚举落盘核实（glm 改判证据：grep 不到 ignore 即中止）
CFG=$(ls "$LANE/artifacts/l4mix/$ARM/ckpt/$ARM/config.yaml" 2>/dev/null)
if [ -z "$CFG" ]; then log "no config.yaml — 臂未产出，中止"; log "C2_CHAIN_ABORT_CFG"; exit 1; fi
if ! grep -q "offroad_behavior.*ignore\|offroad_behavior: ignore" "$CFG"; then
  log "config.yaml 无 ignore —— 枚举/字符串错位（提案 §4.2），中止"; log "C2_CHAIN_ABORT_ENUM"; exit 2
fi
log "config offroad_behavior=ignore verified"

CK="$LANE/artifacts/l4mix/$ARM/ckpt/$ARM/models/$(ls "$LANE/artifacts/l4mix/$ARM/ckpt/$ARM/models/" | sort | tail -1)"
log "C2 ckpt=$CK"

# 手动双面 eval（ignore 语义，与训练匹配；minimax#8 对称化）
for FACE in clean mix; do
  EXTRA=""
  [ "$FACE" = "mix" ] && EXTRA="--mix-face"
  log "manual eval [$FACE] ignore-semantics"
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$LANE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $R/.venv/bin/python scripts/t3_eval_ckpt.py --models "$CK" --label C2_ig \
    --benchmark carla_fast --num-scenarios 200 $EXTRA \
    --extra-override env.offroad_behavior=ignore \
    --out "$LANE/artifacts/l4mix/eval-ig-$FACE-$ARM" > "logs/eval_ig_${FACE}.log" 2>&1
  log "manual eval [$FACE] rc=$?"
done

# 官方 255 主读数
log "val14 C2_da_ig_255 bin=$BINS_DA"
CITY_BIN_DIR="$BINS_DA" bash "$LANE/scripts/t9_val14_run_da.sh" "$CK" "C2_da_ig_255" 10
log "val14 C2_da_ig_255 done (table.txt 末行 T9_VAL14_DONE 为准)"

# 训练曲线机理对比（C1 vs C2，非门）
$R/.venv/bin/python - > logs/c2_train_curve.txt 2>&1 <<'PYEOF'
import csv
def seg(path, label):
    rows = list(csv.DictReader(open(path)))
    n = len(rows)
    def f(r, k):
        try: return float(r[k])
        except Exception: return None
    def m(a, b, k):
        v = [f(r, k) for r in rows[a:b]]
        v = [x for x in v if x is not None]
        return round(sum(v)/len(v), 4) if v else None
    print(label, "n=", n)
    for name, a, b in (("头1/3", 0, n//3), ("尾1/3", 2*n//3, n)):
        print(" ", name, {k: m(a, b, k) for k in ("episode_return", "offroad_rate", "dnf_rate", "collision_rate", "num_goals_reached")})
base = "/home/zoo/rino_we/808-Scale-AD/Slipstream/artifacts/t7-realmaps/lanes/l4mix/artifacts/l4mix"
seg(f"{base}/RM_mix_ft_n8_da/ckpt/RM_mix_ft_n8_da/metrics.csv", "C1(stop)")
seg(f"{base}/RM_mix_ft_n8_da_ig/ckpt/RM_mix_ft_n8_da_ig/metrics.csv", "C2(ignore)")
PYEOF
cat logs/c2_train_curve.txt
log "C2_CHAIN_DONE"
