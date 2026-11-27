"""scripts/pidfile.sh -- the structure behind docs/lessons.md「按模式杀进程的自匹配」(hit 6+ times).

Start/stop/status long jobs strictly by a repo-persistent PID file; stop kills the job's own process
group (setsid: pid == pgid == sid) and never matches a command-line pattern.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "pidfile.sh"
PIDS = REPO / ".pids"

pytestmark = pytest.mark.skipif(os.name != "posix", reason="setsid / process groups")


def run(*args, check=True):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, check=check)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _cleanup(name):
    (PIDS / f"{name}.pid").unlink(missing_ok=True)


def test_start_status_stop_roundtrip():
    name = f"t_pidfile_{os.getpid()}"
    try:
        r = run("start", name, "--", "sleep", "60")
        assert f"started '{name}' pid=" in r.stdout
        pid = int((PIDS / f"{name}.pid").read_text())
        assert _alive(pid)
        pgid = int(subprocess.run(["ps", "-o", "pgid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip())
        assert pgid == pid, "setsid 必须让 pid == pgid，stop 才能按进程组整组杀"
        assert f"{name}: alive pid={pid}" in run("status", name).stdout
        r = run("stop", name)
        assert f"'{name}' stopped" in r.stdout
        time.sleep(0.3)
        assert not _alive(pid)
        assert not (PIDS / f"{name}.pid").exists()
    finally:
        _cleanup(name)


def test_stop_kills_the_whole_group_and_duplicate_start_is_refused(tmp_path):
    name = f"t_pidfile_grp_{os.getpid()}"
    child_file = tmp_path / "child"
    try:
        job = f'sleep 60 & echo $! > "{child_file}"; wait'
        assert f"started '{name}'" in run("start", name, "--", "bash", "-c", job).stdout
        pid = int((PIDS / f"{name}.pid").read_text())
        for _ in range(50):  # the job writes its child's pid asynchronously
            if child_file.exists():
                break
            time.sleep(0.1)
        child = int(child_file.read_text())
        assert _alive(pid) and _alive(child)
        # a second start under the same live name is refused (exit 3) and says what is running
        dup = run("start", name, "--", "sleep", "61", check=False)
        assert dup.returncode == 3 and f"already running pid={pid}" in dup.stderr
        assert f"'{name}' stopped" in run("stop", name).stdout
        time.sleep(0.3)
        assert not _alive(pid)
        assert not _alive(child), "stop 必须连子进程一起结束（按进程组），而不是只杀首进程"
    finally:
        _cleanup(name)


def test_stop_without_pidfile_and_script_never_pattern_matches():
    missing = run("stop", f"t_pidfile_none_{os.getpid()}", check=False)
    assert missing.returncode == 3
    src = SCRIPT.read_text()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    for banned in ("pkill", "pgrep", "killall"):
        assert banned not in code, f"pidfile.sh 不得使用 {banned}（模式匹配会杀到调用者自己）"
