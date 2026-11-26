"""scripts/val14_shard.sh: round-robin token split, parallel val14_run.sh launch, per-shard rc summary.

Each test copies the script into a throwaway tree whose scripts/val14_run.sh is a stub: it records
the environment it was called with (SCENARIO_TOKENS, GROUP, CKPT, one passthrough variable), its
start/end time and then exits with a per-shard code -- no nuPlan needed.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "val14_shard.sh"
TOKENS = [f"{i:016x}" for i in range(7)]  # 7 well-formed 16-hex tokens
STUB = """#!/bin/bash
# stub of scripts/val14_run.sh for tests/test_val14_shard.py
i=${GROUP##*/}; i=${i#shard_}
echo "$(date +%s.%N)	start	$SCENARIO_TOKENS	$GROUP	$CKPT	$NUPLAN_VAL_DB_DIR" > "$REC_DIR/$i.rec"
sleep "${STUB_SLEEP:-2}"
echo "$(date +%s.%N)	end" >> "$REC_DIR/$i.rec"
# opt-in stand-ins for what the real run leaves behind: devkit log lines, an aggregator CSV
[ -z "${STUB_LOG_LINES:-}" ] || echo "$STUB_LOG_LINES"
if [ -n "${STUB_AGG_CSV:-}" ]; then
    mkdir -p "$GROUP/simulation/closed_loop_reactive_agents_pufferdrive/2026.01.01.00.00.01/aggregator_metric"
    touch "$GROUP/simulation/closed_loop_reactive_agents_pufferdrive/2026.01.01.00.00.01/aggregator_metric/x_weighted_average_metrics_1.csv"
fi
rc=0; eval "rc=\\${STUB_RC_$i:-0}"
exit "$rc"
"""


def make_tree(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(SCRIPT, scripts / "val14_shard.sh")
    stub = scripts / "val14_run.sh"
    stub.write_text(STUB)
    stub.chmod(0o755)
    rec = tmp_path / "rec"
    rec.mkdir()
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "model.pt").write_bytes(b"x")
    return scripts / "val14_shard.sh", rec


def run(shard, rec, tmp_path, tokens_text, n, out, extra_env=None):
    token_file = tmp_path / "tokens.txt"
    token_file.write_text(tokens_text)
    # the caller's DRY_RUN (if any) must not leak into the tests; only extra_env may set it
    inherited = {k: v for k, v in os.environ.items() if k != "DRY_RUN"}
    env = {**inherited, "REC_DIR": str(rec), "NUPLAN_VAL_DB_DIR": "/dbs/passed-through", **(extra_env or {})}
    started = time.monotonic()
    proc = subprocess.run(
        ["bash", str(shard), "ckpt/model.pt", str(token_file), "vegas", str(n), str(out)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    return proc, time.monotonic() - started


def records(rec):
    """shard index -> what the stub saw."""
    out = {}
    for path in sorted(rec.iterdir()):
        start, _, tokens, group, ckpt, db = path.read_text().splitlines()[0].split("\t")
        out[int(path.stem)] = {
            "start": float(start),
            "end": float(path.read_text().splitlines()[1].split("\t")[0]),
            "tokens": tokens.split(","),
            "group": group,
            "ckpt": ckpt,
            "db": db,
        }
    return out


def test_dry_run_plan_is_round_robin_disjoint_and_complete(tmp_path):
    shard, rec = make_tree(tmp_path)
    text = f"{TOKENS[0]}, {TOKENS[1]}\r\n\n{TOKENS[2]}\t,{TOKENS[3]} \n{TOKENS[4]},{TOKENS[5]},{TOKENS[6]}\n"
    proc, _ = run(shard, rec, tmp_path, text, 3, tmp_path / "out", {"DRY_RUN": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    plan = [line.split("\t") for line in (tmp_path / "out" / "plan.tsv").read_text().splitlines()]
    shards = {i: [] for i in range(3)}
    for i, token in plan:
        shards[int(i)].append(token)
    assert shards == {0: [TOKENS[0], TOKENS[3], TOKENS[6]], 1: [TOKENS[1], TOKENS[4]], 2: [TOKENS[2], TOKENS[5]]}
    flat = [t for i in sorted(shards) for t in shards[i]]
    assert len(flat) == 7 and set(flat) == set(TOKENS)  # pairwise disjoint (len) and complete (set)
    assert not list(rec.iterdir()) and not (tmp_path / "out" / "logs").exists()  # nothing launched
    assert (tmp_path / "out" / "tokens.txt").read_text().split() == TOKENS


def test_launches_every_shard_in_parallel_with_its_tokens_then_summarizes_rc(tmp_path):
    shard, rec = make_tree(tmp_path)
    out = tmp_path / "out"
    proc, wall = run(shard, rec, tmp_path, ",".join(TOKENS), 3, out)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    recs = records(rec)
    assert sorted(recs) == [0, 1, 2]
    for i in range(3):
        r = recs[i]
        assert r["tokens"] == TOKENS[i::3]  # round-robin membership, file order kept
        assert r["group"] == str(out / f"shard_{i}")
        assert r["ckpt"] == str((tmp_path / "ckpt" / "model.pt").resolve())  # made absolute (the devkit relocates cwd)
        assert r["db"] == "/dbs/passed-through"  # exported env reaches every shard
        assert (out / f"shard_{i}.rc.txt").read_text().strip() == "0"
        assert f"shard_{i} rc=0" in proc.stdout
    assert max(r["start"] for r in recs.values()) < min(r["end"] for r in recs.values())  # all ran at the same time
    assert wall < 5.5  # three 2 s stubs in parallel (sequentially it would be >= 6 s)
    assert "all 3 shard(s) finished" in proc.stdout and "FAILED" not in proc.stdout
    hint = next(line for line in proc.stdout.splitlines() if "scripts/val14_pdm.py" in line)
    assert hint.split()[2:5] == [str(out / "shard_0"), str(out / "shard_1"), str(out / "shard_2")]
    assert hint.endswith(f"--expect-tokens {out}/tokens.txt")


def test_failed_shard_is_reported_and_fails_the_run_after_the_others_finish(tmp_path):
    shard, rec = make_tree(tmp_path)
    out = tmp_path / "out"
    proc, _ = run(shard, rec, tmp_path, ",".join(TOKENS), 3, out, {"STUB_RC_1": "7"})
    assert proc.returncode == 1
    assert [line for line in proc.stdout.splitlines() if " rc=" in line] == [
        f"[val14_shard]   shard_0 rc=0 tokens=3 sims=unknown aggregator_csv=0 log={out}/logs/shard_0.log",
        f"[val14_shard]   shard_1 rc=7 tokens=2 sims=unknown aggregator_csv=0 log={out}/logs/shard_1.log",
        f"[val14_shard]   shard_2 rc=0 tokens=2 sims=unknown aggregator_csv=0 log={out}/logs/shard_2.log",
    ]
    assert "FAILED shard(s) by rc: 1" in proc.stdout and "scripts/val14_pdm.py" in proc.stdout
    assert len(records(rec)) == 3  # the good shards were waited for, not abandoned
    assert (out / "shard_1.rc.txt").read_text().strip() == "7"


def test_summary_reads_simulation_counts_and_aggregator_csv(tmp_path):
    shard, rec = make_tree(tmp_path)
    out = tmp_path / "out"
    lines = "Number of successful simulations: 2\nNumber of failed simulations: 1"
    proc, _ = run(shard, rec, tmp_path, ",".join(TOKENS), 1, out, {"STUB_LOG_LINES": lines, "STUB_AGG_CSV": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = [line for line in proc.stdout.splitlines() if " rc=" in line]
    assert summary == [
        f"[val14_shard]   shard_0 rc=0 tokens=7 sims=2 ok / 3 run, 1 failed aggregator_csv=1 log={out}/logs/shard_0.log"
    ]


def test_n1_is_one_plain_serial_run(tmp_path):
    shard, rec = make_tree(tmp_path)
    proc, _ = run(shard, rec, tmp_path, ",".join(TOKENS), 1, tmp_path / "out")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    recs = records(rec)
    assert list(recs) == [0] and recs[0]["tokens"] == TOKENS


@pytest.mark.parametrize(
    "tokens,n,message",
    [
        (f"{TOKENS[0]},{TOKENS[0]}", 2, "duplicate token(s)"),  # would land in two shards
        ("not-hex", 1, "are not 16-hex"),
        (TOKENS[0], 2, "exceeds the 1 token(s)"),  # an empty token list = the whole split in val14_run.sh
        (",".join(TOKENS), "0", "positive integer"),
        (",".join(TOKENS), "x", "positive integer"),
    ],
)
def test_bad_input_launches_nothing(tmp_path, tokens, n, message):
    shard, rec = make_tree(tmp_path)
    proc, _ = run(shard, rec, tmp_path, tokens, n, tmp_path / "out")
    assert proc.returncode == 2
    assert message in proc.stderr
    assert not list(rec.iterdir())
    assert not (tmp_path / "out" / "logs").exists()


def test_refuses_an_out_dir_that_already_holds_a_split(tmp_path):
    shard, rec = make_tree(tmp_path)
    out = tmp_path / "out"
    (out / "shard_0").mkdir(parents=True)
    proc, _ = run(shard, rec, tmp_path, ",".join(TOKENS), 2, out)
    assert proc.returncode == 2 and "already holds a split" in proc.stderr
    assert not list(rec.iterdir())
