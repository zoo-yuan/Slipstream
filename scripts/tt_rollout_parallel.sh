#!/bin/bash
# tt_rollout_parallel.sh -- TT-2a: N background `tt_rollout_export.py run` processes over disjoint
# scenario windows of ONE checkpoint + map dir (CPU; written for lab42 through scripts/t7_deploy.sh).
#
# usage: scripts/tt_rollout_parallel.sh CKPT MAP_DIR M N OUT_ROOT [SEED=0] [SCENARIO_LENGTH=300] [--dry-run]
#   process i (i = 0..N-1): tt_rollout_export.py run --num-scenarios M --seed SEED --scenario-offset i*M
#                           --out OUT_ROOT/run_i --device cpu   (log: OUT_ROOT/logs/run_i.log)
#   window of process i = global scenarios [i*M, (i+1)*M): the N windows are disjoint and cover
#   [0, N*M) once. env.dt is read from the checkpoint config by tt_rollout_export.py.
#   pufferl swaps the seed of every shard with K != 0: effective seed = (SEED + i*M) mod 2**31, so
#   the processes share the CLI seed but not their scenario draws.
#   --dry-run prints the plan (`plan<TAB>i<TAB>argv...`) and starts nothing.
#
# confirm it is really running (a run is up iff its replay count GROWS between two reads):
#   for d in OUT_ROOT/run_*/carla/carla/replays_zlib; do echo "$(ls "$d" 2>/dev/null | grep -c 'replay.zlib$') $d"; done
#   pgrep -af 'tt_rollout_export.py run' | grep -c -- " --out $PWD/OUT_ROOT/run_"   # = N
#   tail -n 3 OUT_ROOT/logs/run_*.log
#
# guards (checked by --dry-run as well): refuses an OUT_ROOT that already holds pids.txt (exit 3);
#   refuses when MemAvailable < TT_MIN_FREE_GB (default 12 GB, 0 disables; exit 4) -- every eval keeps up to
#   vec.num_envs = 8 map-loaded C envs alive. TT_THREADS (default 16) caps the torch intra-op
#   threads of each process (OMP/MKL_NUM_THREADS) so N processes do not oversubscribe the box.
set -euo pipefail

DRY=0
args=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '/^# tt_rollout_parallel.sh/,/^set -euo/p' "$0" | sed '$d;s/^# \{0,1\}//' ; exit 0 ;;
    *) args+=("$arg") ;;
  esac
done
usage="usage: tt_rollout_parallel.sh CKPT MAP_DIR M N OUT_ROOT [SEED=0] [SCENARIO_LENGTH=300] [--dry-run]"
[ "${#args[@]}" -ge 5 ] && [ "${#args[@]}" -le 7 ] || { echo "$usage" >&2; exit 2; }
CKPT=${args[0]}; MAP_DIR=${args[1]}; M=${args[2]}; N=${args[3]}; OUT_ROOT=${args[4]}
SEED=${args[5]:-0}; SCENARIO_LENGTH=${args[6]:-300}
positive='^[1-9][0-9]*$'
[[ "$M" =~ $positive && "$N" =~ $positive && "$SCENARIO_LENGTH" =~ $positive && "$SEED" =~ ^[0-9]+$ ]] \
  || { echo "$usage"$'\n'"M, N, SCENARIO_LENGTH must be integers >= 1 and SEED an integer >= 0" >&2; exit 2; }

ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)   # repo / overlay root: PYTHONPATH and cwd of the runs
PY=${PY:-$ROOT/.venv/bin/python}
# Launch guards, evaluated by --dry-run too (a dry-run says exactly what a launch would do).
[ -e "$OUT_ROOT/pids.txt" ] && { echo "refusing: $OUT_ROOT/pids.txt exists (already launched into $OUT_ROOT)" >&2; exit 3; }
MIN_FREE_GB=${TT_MIN_FREE_GB:-12}
available_gb=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1024 / 1024}' /proc/meminfo)  # = free -g "available"
if [ "$MIN_FREE_GB" -gt 0 ]; then
  [ "$available_gb" -ge "$MIN_FREE_GB" ] || { echo "refusing: MemAvailable ${available_gb}GB < TT_MIN_FREE_GB=${MIN_FREE_GB}GB" >&2; exit 4; }
fi
echo "free -g: MemAvailable=${available_gb}GB (floor TT_MIN_FREE_GB=${MIN_FREE_GB}GB)"
if [ "$DRY" = 0 ]; then
  [ -f "$CKPT" ] || { echo "no such checkpoint: $CKPT" >&2; exit 2; }
  [ -e "$MAP_DIR" ] || { echo "no such map dir: $MAP_DIR" >&2; exit 2; }
  [ -x "$PY" ] || { echo "no python at $PY (set PY=...)" >&2; exit 2; }
  mkdir -p "$OUT_ROOT/logs"
fi

THREADS=${TT_THREADS:-16}
for ((i = 0; i < N; i++)); do
  offset=$((i * M))
  out="$OUT_ROOT/run_$i"
  argv=("$PY" "$ROOT/scripts/tt_rollout_export.py" run --ckpt "$CKPT" --map-dir "$MAP_DIR"
        --num-scenarios "$M" --scenario-length "$SCENARIO_LENGTH" --seed "$SEED"
        --scenario-offset "$offset" --out "$out" --device cpu)
  line="plan	$i"
  for item in "${argv[@]}"; do line="$line	$item"; done
  echo "$line"
  [ "$DRY" = 1 ] && continue
  CUDA_VISIBLE_DEVICES= PYTHONPATH="$ROOT" OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
    setsid nohup "${argv[@]}" >"$OUT_ROOT/logs/run_$i.log" 2>&1 </dev/null &
  echo "pid	$i	$!	$out" | tee -a "$OUT_ROOT/pids.txt"
done

if [ "$DRY" = 1 ]; then
  echo "dry-run: nothing launched ($N processes x $M scenarios would cover scenarios [0, $((N * M)))"
  exit 0
fi
cat <<EOF
launched: $(wc -l <"$OUT_ROOT/pids.txt") background run(s), M=$M scenarios each, seed=$SEED, scenario_length=$SCENARIO_LENGTH
confirm (a run is up iff its replay count grows between two reads, e.g. 2 min apart):
  for d in $OUT_ROOT/run_*/carla/carla/replays_zlib; do echo "\$(ls "\$d" 2>/dev/null | grep -c 'replay.zlib\$') \$d"; done
  pgrep -af 'tt_rollout_export.py run' | grep -c -- " --out $OUT_ROOT/run_"
  tail -n 3 $OUT_ROOT/logs/run_*.log
EOF
