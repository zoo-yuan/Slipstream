#!/bin/bash
# val14_shard.sh -- parallel val14 gate-2 eval. Splits a token list into N disjoint round-robin
# shards, starts scripts/val14_run.sh on all of them at once (one process per shard), waits for
# every shard, then prints each shard's exit code. Per shard this is exactly val14_run.sh; build the
# official-口径 table over the shards afterwards with scripts/val14_pdm.py.
#
# Usage:
#   scripts/val14_shard.sh <CKPT|dummy> <token_file> <city> <N> <OUT dir>
#   DRY_RUN=1 scripts/val14_shard.sh ...   write + print the split plan only, launch nothing
#   e.g. (lab42, pure CPU):
#     CUDA_VISIBLE_DEVICES= NUPLAN_VAL_DB_DIR=/home/zoo/rino_we/nuplan/val_good \
#     CITY_BIN_DIR=$R/artifacts/val14/bins bash scripts/val14_shard.sh \
#       $R/artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1/models/model_puffer_drive_001855.pt \
#       tokens_vegas.txt vegas 8 artifacts/val14/e3_vegas_shard8
#
# Args:
#   CKPT        handed to val14_run.sh, made absolute (the devkit relocates its cwd).
#   token_file  tokens separated by commas and/or newlines; the serial chain's one-line,
#               comma-separated tokens_<city>.txt is accepted as is.
#   city        LABEL ONLY (plan/log lines). It does NOT select a DB dir or a city bin: export
#               NUPLAN_VAL_DB_DIR / CITY_BIN_DIR exactly as for val14_run.sh.
#   N           number of shards; 1 <= N <= number of tokens. A shard never gets an empty token
#               list -- an unset/empty SCENARIO_TOKENS means "no filter" = the whole split.
#   OUT dir     shard i runs with GROUP=$OUT/shard_$i (val14_run.sh's output dir). Also written:
#               OUT/tokens.txt (the list as parsed), OUT/plan.tsv (shard<TAB>token), OUT/logs/,
#               OUT/shard_$i.rc.txt. OUT must not hold an earlier split (rerun into a fresh OUT).
#
# Split: round-robin. Token #k (0-based, file order) goes to shard k % N, file order kept inside
#   a shard -> shards are disjoint and their union is the input list. Duplicate tokens in the file
#   are refused (exit 2): they would land in different shards and be simulated twice.
#
# Env: whatever the caller exports (NUPLAN_VAL_DB_DIR, CITY_BIN_DIR, COSIM_OBS_HTML, WORKER, ...)
#   reaches every shard unchanged, CUDA_VISIBLE_DEVICES included (empty = CPU).
#
# Concurrency of the N shards (checked 2026-11-26 on lab42, see the lane v14 report):
#   GROUP differs per shard and that IS sufficient. The devkit only reads NUPLAN_EXP_ROOT to
#   default `group` (nuplan-devkit nuplan/planning/script/config/common/default_experiment.yaml:3),
#   and val14_run.sh always overrides `group="$GROUP"`; every output path hangs off it:
#   output_dir = group/experiment_name/job_name/experiment_uid = $GROUP/simulation/<challenge>/<ts>
#   (same file :10-11), hydra run dir + hydra config dump (config/simulation/default_simulation.yaml
#   :2-4), metrics, aggregator_metric, simulation_log, nuboard file, obs_html. ~/val14_exp is only
#   mkdir -p'd (it was empty after two full serial runs). Nothing is shared between shards, not
#   even when two shards start in the same second (their GROUP differs). The shard script passes
#   absolute paths, so the devkit's cwd relocation is irrelevant.
#
# Exit: 0 iff every shard's val14_run.sh exited 0, else 1. Bad arguments: 2.
#   rc is not the whole story: on 2026-11-26 val14_run.sh exits 1 even with every simulation
#   successful ("Number of failed simulations: 0") -- the carl_nuplan csv_main_callback
#   (carl_nuplan_runtime/.../main_callback/csv_main_callback.py:120, outside this repo) raises KeyError
#   AFTER the aggregator CSV was written; the official E3 vegas 255 run logs the same "exit 1".
#   So the summary prints each shard's simulation counts and aggregator CSV count next to rc, and the
#   val14_pdm.py --expect-tokens coverage check is the real completeness test.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PD=${PD:-$(cd "$SCRIPT_DIR/.." && pwd)}

usage() {
    # keep in sync with the header
    cat >&2 <<EOF
usage: $0 <CKPT|dummy> <token_file> <city> <N> <OUT dir>
  DRY_RUN=1 ...   write + print the split plan only
  see the header of $(basename "$0") for args, the round-robin split and the env passthrough
EOF
}
die() { echo "[val14_shard] $*" >&2; exit 2; }

[ $# -eq 5 ] || { usage; exit 2; }
CKPT=$1; TOKEN_FILE=$2; CITY=$3; N=$4; OUT=$5
[ -f "$TOKEN_FILE" ] || die "no such token file: $TOKEN_FILE"
[[ "$N" =~ ^[1-9][0-9]*$ ]] || die "N must be a positive integer, got '$N'"
if [ "$CKPT" != "dummy" ]; then
    [ -f "$CKPT" ] || die "no such checkpoint: $CKPT"
    CKPT="$(readlink -f "$CKPT")"
fi
mkdir -p "$OUT" || die "cannot create OUT dir: $OUT"
OUT="$(cd "$OUT" && pwd)"
ls -d "$OUT"/shard_* >/dev/null 2>&1 && die "$OUT already holds a split (shard_* there); use a fresh OUT dir"

# one token per line, file order; separators = commas and/or newlines, surrounding blanks dropped
TOKENS_LF=$OUT/tokens.txt
tr -d ' \t\r' < "$TOKEN_FILE" | tr ',' '\n' | grep -v '^$' > "$TOKENS_LF"
TOTAL=$(wc -l < "$TOKENS_LF")
[ "$TOTAL" -gt 0 ] || die "no tokens in $TOKEN_FILE"
BAD=$(grep -v -c -E '^[0-9a-f]{16}$' "$TOKENS_LF")
[ "$BAD" -eq 0 ] || die "$BAD token(s) in $TOKEN_FILE are not 16-hex, e.g. '$(grep -v -m1 -E '^[0-9a-f]{16}$' "$TOKENS_LF")'"
DUPS=$(sort "$TOKENS_LF" | uniq -d | tr '\n' ' ')
[ -z "$DUPS" ] || die "duplicate token(s) in $TOKEN_FILE: $DUPS"
[ "$N" -le "$TOTAL" ] || die "N=$N exceeds the $TOTAL token(s); a shard would get an empty token list"

PLAN=$OUT/plan.tsv
: > "$PLAN"
for i in $(seq 0 $((N - 1))); do
    awk -v n="$N" -v i="$i" '(NR - 1) % n == i { print i "\t" $0 }' "$TOKENS_LF" >> "$PLAN"
done
echo "[val14_shard] city=$CITY ckpt=$CKPT tokens=$TOTAL shards=$N out=$OUT (plan: $PLAN)"
for i in $(seq 0 $((N - 1))); do
    echo "[val14_shard]   shard_$i tokens=$(awk -F'\t' -v i="$i" '$1 == i' "$PLAN" | wc -l) group=$OUT/shard_$i"
done
[ -n "${DRY_RUN:-}" ] && { echo "[val14_shard] DRY_RUN: nothing launched"; exit 0; }

mkdir -p "$OUT/logs"
PIDS=()
for i in $(seq 0 $((N - 1))); do
    TOKS=$(awk -F'\t' -v i="$i" '$1 == i { print $2 }' "$PLAN" | paste -sd,)
    (
        CKPT="$CKPT" SCENARIO_TOKENS="$TOKS" GROUP="$OUT/shard_$i" \
            bash "$PD/scripts/val14_run.sh" > "$OUT/logs/shard_$i.log" 2>&1
        echo $? > "$OUT/shard_$i.rc.txt"
    ) &
    PIDS+=($!)
    echo "[val14_shard] $(date +%H:%M:%S) launched shard_$i pid=$! ($(echo "$TOKS" | tr ',' '\n' | wc -l) tokens)"
done

for pid in "${PIDS[@]}"; do wait "$pid"; done

FAILED=""
echo "[val14_shard] $(date +%H:%M:%S) all $N shard(s) finished:"
for i in $(seq 0 $((N - 1))); do
    RC=$(cat "$OUT/shard_$i.rc.txt" 2>/dev/null || echo "NO_RC")
    SIMS=$(awk '/Number of successful simulations:/{ok = $NF} /Number of failed simulations:/{bad = $NF}
        END { print (ok == "" ? "sims=unknown" : "sims=" ok " ok / " ok + bad " run, " bad " failed") }' "$OUT/logs/shard_$i.log")
    CSV=$(ls "$OUT/shard_$i"/simulation/*/20*/aggregator_metric/*_weighted_average_metrics_*.csv 2>/dev/null | wc -l)
    echo "[val14_shard]   shard_$i rc=$RC tokens=$(awk -F'\t' -v i="$i" '$1 == i' "$PLAN" | wc -l) $SIMS aggregator_csv=$CSV log=$OUT/logs/shard_$i.log"
    [ "$RC" = "0" ] || FAILED="$FAILED $i"
done

PDM_ARGS=$(for i in $(seq 0 $((N - 1))); do printf '%s/shard_%d ' "$OUT" "$i"; done)
echo "[val14_shard] official table over the shards (its coverage check is the completeness test):"
echo "  python scripts/val14_pdm.py $PDM_ARGS--expect-tokens $TOKENS_LF"
[ -z "$FAILED" ] || { echo "[val14_shard] FAILED shard(s) by rc:$FAILED"; exit 1; }
