#!/bin/bash
# tt2b_chain.sh -- TT-2b chain on lab42 (CPU; cwd = lane overlay root, $PY = venv python):
#   build one dataset per TT-2a run (tt_rollout_export.py build --speed-guard report --guard-fail skip；
#   2026-12-02 owner 批准 skip——v2 的 abort 守卫把 4/6 run 打挂、链自中止) -> train the two
#   arms in parallel -> export -> open-loop evaluation (tt_eval.py). Logs and outputs stay under
#   OUT_ROOT; every command runs with OMP/MKL_NUM_THREADS = TT_THREADS (default 8).
#
# usage: scripts/tt2b_chain.sh ROLLOUT_ROOT CKPT OUT_ROOT [TRAIN_RUNS="0 1 2 3 4"] [VAL_RUN=5]
#   env: TT_THREADS=8 TT_STEPS=8000 TT_EVAL_EVERY=500 TT_TIME_BUDGET=480 (seconds per arm)
#   build reads the replays present at launch (the denominators land in each ds_a1/run_i/meta.json).
#   training data = ds_a1/run_<i> for i in TRAIN_RUNS whose build wrote a meta.json; the validation
#   run must have one, else the chain stops (the split run_0..4 / run_5 is not substituted).
#   progress: OUT_ROOT/chain_status.txt (epoch, clock, step, rc); refuses a second launch (exit 3).
set -uo pipefail

[ $# -ge 3 ] && [ $# -le 5 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
ROLL=${1%/}; CKPT=$2; OUT_ROOT=${3%/}
TRAIN_RUNS=${4:-"0 1 2 3 4"}; VAL_RUN=${5:-5}
THREADS=${TT_THREADS:-8}; STEPS=${TT_STEPS:-8000}; EVAL_EVERY=${TT_EVAL_EVERY:-500}
TIME_BUDGET=${TT_TIME_BUDGET:-480}; ALL_RUNS=" $TRAIN_RUNS $VAL_RUN "
STATUS=$OUT_ROOT/chain_status.txt
[ -e "$STATUS" ] && { echo "refusing: $STATUS exists (already launched into $OUT_ROOT)" >&2; exit 3; }
[ -f "$CKPT" ] || { echo "no such checkpoint: $CKPT" >&2; exit 2; }
[ -x "$PY" ] || { echo "no python at $PY" >&2; exit 2; }
LOGS=$OUT_ROOT/logs; DS=$OUT_ROOT/ds_a1
mkdir -p "$LOGS" "$DS"
note() { printf '%s\t%s\t%s\n' "$(date +%s)" "$(date +%T)" "$*" | tee -a "$STATUS"; }
limited() { OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS "$@"; }

# 1) build, one process per run, in parallel
pids=()
for i in $ALL_RUNS; do
  [ "$i" = " " ] && continue
  if [ -f "$DS/run_$i/meta.json" ]; then note "build run_$i: dataset already present"; continue; fi
  rmdir "$DS/run_$i" 2>/dev/null   # only an EMPTY dir left by an aborted build; build refuses the rest
  ( limited "$PY" scripts/tt_rollout_export.py build --run-dir "$ROLL/run_$i" --ckpt "$CKPT" \
      --out "$DS/run_$i" --device cpu --speed-guard report --guard-fail skip; echo $? > "$DS/run_$i.rc" ) \
      > "$LOGS/build_run_$i.log" 2>&1 < /dev/null &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
for i in $ALL_RUNS; do
  [ "$i" = " " ] && continue
  note "build run_$i rc=$(cat "$DS/run_$i.rc" 2>/dev/null || echo '?') meta=$([ -f "$DS/run_$i/meta.json" ] && echo Y || echo N)"
done

# 2) + 3) + 4) train both arms in parallel, then export + evaluate each
train_dirs=()
for i in $TRAIN_RUNS; do
  if [ -f "$DS/run_$i/meta.json" ]; then train_dirs+=("$DS/run_$i"); else note "train: run_$i has no dataset, left out"; fi
done
[ -f "$DS/run_$VAL_RUN/meta.json" ] || { note "abort: validation run_$VAL_RUN has no dataset"; exit 3; }
[ ${#train_dirs[@]} -gt 0 ] || { note "abort: no training dataset"; exit 3; }
note "train data: ${#train_dirs[@]} runs (${train_dirs[*]}); val: $DS/run_$VAL_RUN"

arm() {  # name, extra tt_traj_teacher.py train args
  local name=$1; shift
  local out=$OUT_ROOT/models/$name
  limited "$PY" scripts/tt_traj_teacher.py train --data "${train_dirs[@]}" --val-data "$DS/run_$VAL_RUN" \
      --steps "$STEPS" --batch 256 --lr 3e-4 --weight-decay 1e-2 --eval-every "$EVAL_EVERY" --device cpu \
      --time-budget-seconds "$TIME_BUDGET" --out "$out" "$@"
  note "train $name rc=$?"
  [ -f "$out/best.pt" ] || { note "export/eval $name skipped: no best.pt"; return 0; }
  "$PY" scripts/tt_traj_teacher.py export --run-dir "$out" > "$LOGS/export_$name.log" 2>&1
  note "export $name rc=$?"
  limited "$PY" scripts/tt_eval.py --teacher "$out/traj_teacher.pt" --device cpu > "$LOGS/eval_$name.log" 2>&1
  note "eval $name rc=$?"
}
arm teacher_v2_a1 > "$LOGS/train_teacher_v2_a1.log" 2>&1 < /dev/null &
arm teacher_v2_small --encoder-hidden 256 --cond-dim 128 --vel-hidden 256 \
    > "$LOGS/train_teacher_v2_small.log" 2>&1 < /dev/null &
wait
note "chain done"
