"""TT-2a scripts/tt_rollout_parallel.sh: the launch plan in --dry-run mode (nothing is started).
CKPT MAP_DIR M N OUT_ROOT [SEED] [SCENARIO_LENGTH] -> N `tt_rollout_export.py run` argv lists with
disjoint scenario windows [i*M, (i+1)*M), one seed, one out dir and one log per process."""

import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "tt_rollout_parallel.sh"
USAGE = "tt_rollout_parallel.sh CKPT MAP_DIR M N OUT_ROOT [SEED=0] [SCENARIO_LENGTH=300] [--dry-run]"


def plan(out_root, m="256", n="3", extra=()):
    """-> ({run index: argv}, CompletedProcess); aborts the test on a non-zero exit."""
    proc = subprocess.run(["bash", str(SCRIPT), "/ckpt/model.pt", "/maps/bins", m, n, str(out_root), *extra],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    runs = {}
    for line in proc.stdout.splitlines():
        fields = line.split("\t")
        if fields[0] == "plan":
            runs[int(fields[1])] = fields[2:]
    return runs, proc


def flag(argv, name):
    assert name in argv, f"{name} missing from {argv}"
    return argv[argv.index(name) + 1]


@pytest.mark.parametrize("m, n, expected_offsets", [
    ("256", "3", ["0", "256", "512"]),
    ("100", "4", ["0", "100", "200", "300"]),
])
def test_parallel_plan_windows_are_disjoint_with_one_seed(tmp_path, m, n, expected_offsets):
    runs, _ = plan(tmp_path / "out", m, n, extra=["7", "300", "--dry-run"])
    assert sorted(runs) == list(range(int(n)))
    outs = set()
    for i, argv in runs.items():
        assert argv[0].endswith("/.venv/bin/python")
        assert argv[1].endswith("/scripts/tt_rollout_export.py") and argv[2] == "run"
        assert flag(argv, "--ckpt") == "/ckpt/model.pt" and flag(argv, "--map-dir") == "/maps/bins"
        assert flag(argv, "--seed") == "7"  # the same CLI seed for every shard
        assert flag(argv, "--num-scenarios") == m and flag(argv, "--scenario-length") == "300"
        assert flag(argv, "--device") == "cpu"  # lab42: GPU disabled
        assert flag(argv, "--scenario-offset") == expected_offsets[i] == str(i * int(m))
        outs.add(flag(argv, "--out"))
    assert len(outs) == int(n)  # one out dir per process: no two runs share a carla/ dir
    assert all(out.startswith(str(tmp_path / "out") + "/run_") for out in outs)
    # dry-run starts nothing and creates nothing
    assert not (tmp_path / "out").exists()


def test_parallel_plan_defaults_seed_0_and_length_300(tmp_path):
    runs, proc = plan(tmp_path / "out", extra=["--dry-run"])
    assert {flag(argv, "--seed") for argv in runs.values()} == {"0"}
    assert {flag(argv, "--scenario-length") for argv in runs.values()} == {"300"}
    assert "dry-run" in proc.stdout  # the plan is announced as not launched


def test_parallel_refuses_to_launch_twice_into_one_out_root(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "pids.txt").write_text("pid\t0\t12345\t/run_0\n")
    proc = subprocess.run(["bash", str(SCRIPT), "/ckpt/model.pt", "/maps/bins", "256", "3",
                           str(tmp_path / "out"), "--dry-run"], capture_output=True, text=True, check=False)
    assert proc.returncode == 3 and "refusing" in proc.stderr


def test_parallel_memory_gate_refuses_below_the_free_floor(tmp_path):
    """TT_MIN_FREE_GB is the `free -g` available floor; an impossible floor must refuse (exit 4)."""
    import os
    env = dict(os.environ, TT_MIN_FREE_GB="1000000")
    proc = subprocess.run(["bash", str(SCRIPT), "/ckpt/model.pt", "/maps/bins", "256", "3",
                           str(tmp_path / "out"), "--dry-run"], capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 4 and "MemAvailable" in proc.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("argv, extra", [
    (["/ckpt", "/maps", "0", "3"], []),
    (["/ckpt", "/maps", "256", "0"], []),
    (["/ckpt", "/maps", "256", "x"], []),
    (["/ckpt", "/maps", "256"], []),
    (["/ckpt", "/maps", "256", "3"], ["-1"]),
])
def test_parallel_rejects_bad_counts(tmp_path, argv, extra):
    proc = subprocess.run(["bash", str(SCRIPT), *argv, str(tmp_path / "out"), *extra, "--dry-run"],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 2 and USAGE in proc.stderr


def test_parallel_launch_backgrounds_each_run_and_records_pids(tmp_path):
    """Real launch path with a stand-in interpreter (prints nothing, sleeps): N detached processes,
    one log and one out dir each, pids.txt written, a second launch into the root refused."""
    import os
    import signal

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls.txt"
    fake_py = fake_bin / "python"
    fake_py.write_text(f'#!/bin/bash\necho "$*" >> "{calls}"\nexec sleep 30\n')
    fake_py.chmod(0o755)
    ckpt, map_dir, out = tmp_path / "model.pt", tmp_path / "maps", tmp_path / "out"
    ckpt.write_bytes(b"x")
    map_dir.mkdir()
    env = dict(os.environ, PY=str(fake_py), TT_MIN_FREE_GB="0")
    command = ["bash", str(SCRIPT), str(ckpt), str(map_dir), "4", "2", str(out)]
    launched = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    assert launched.returncode == 0, launched.stderr
    records = [line.split("\t") for line in (out / "pids.txt").read_text().splitlines()]
    assert [(r[0], r[1]) for r in records] == [("pid", "0"), ("pid", "1")]
    assert [r[3] for r in records] == [str(out / "run_0"), str(out / "run_1")]
    try:
        for _, _, pid, _ in records:
            os.kill(int(pid), 0)  # still alive after the launcher exited: it was detached
        argv_lines = calls.read_text().splitlines()
        assert len(argv_lines) == 2
        assert "--scenario-offset 0" in argv_lines[0] and f"--out {out / 'run_0'}" in argv_lines[0]
        assert "--scenario-offset 4" in argv_lines[1] and f"--out {out / 'run_1'}" in argv_lines[1]
        assert all("--seed 0 --scenario-offset" in line and "--device cpu" in line for line in argv_lines)
        assert sorted(path.name for path in (out / "logs").iterdir()) == ["run_0.log", "run_1.log"]
    finally:
        for _, _, pid, _ in records:  # only the processes this test started
            os.kill(int(pid), signal.SIGTERM)
    again = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    assert again.returncode == 3 and "refusing" in again.stderr
