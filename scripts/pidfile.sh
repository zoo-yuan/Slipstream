#!/bin/bash
# pidfile.sh -- 长任务的 PID 文件助手（docs/lessons.md「按模式杀进程的自匹配」累计第 6 次后的结构化处置，
# 2026-11-27）。规矩：**只按 PID 文件启停，永不 pkill/pgrep -f 模式匹配**。
#   start 把任务放进独立会话（setsid：pid == pgid == sid），PID 写进仓库内 .pids/<name>.pid（/tmp 易失）；
#   stop 只杀该 PID 所在的进程组（连子进程一起），杀之前回显被杀进程的 cmdline 供核对。
#
#   scripts/pidfile.sh start <name> [--cwd DIR] [--log FILE] [--env K=V ...] -- <cmd...>
#   scripts/pidfile.sh stop  <name> [--force]        # TERM 进程组 → 等 5s → 仍存活且 --force 才 KILL
#   scripts/pidfile.sh status [name...]              # 每个 PID 文件：存活与否 + cmdline
# exit: start 同名仍在跑 → 3；stop 无 PID 文件 → 3；参数错 → 2。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/.pids"
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
cmdline() { ps -o args= -p "$1" 2>/dev/null | cut -c1-160; }

case "${1:-}" in
  start)
    name=${2:?name}; shift 2; cwd=$ROOT; log=/dev/null; envs=()
    while [ $# -gt 0 ]; do
      case $1 in
        --cwd) cwd=$2; shift 2 ;;
        --log) log=$2; shift 2 ;;
        --env) envs+=("$2"); shift 2 ;;
        --) shift; break ;;
        *) echo "[pidfile] unknown option $1" >&2; exit 2 ;;
      esac
    done
    [ $# -gt 0 ] || { echo "[pidfile] no command after --" >&2; exit 2; }
    mkdir -p "$DIR"; pf="$DIR/$name.pid"
    if [ -f "$pf" ] && alive "$(cat "$pf" 2>/dev/null)"; then
      echo "[pidfile] '$name' already running pid=$(cat "$pf"): $(cmdline "$(cat "$pf")")" >&2; exit 3
    fi
    # 内层 bash 自己写 $$：写下的就是会话首进程的 PID；exec 后 PID 不变。（bash -c 的 "$@" 不含 $0，不要 shift。）
    # setsid --fork：父进程立刻返回、子进程成为新会话首进程（pid == pgid == sid）。
    # 不用 "( cmd & )" 后台子壳：在调用方捕获管道时（pytest / subprocess.run）那种写法会让调用方
    # 一直等到任务结束才拿到 EOF（首版实测卡满 sleep 时长；--fork 形式实测 0.00s 返回）。
    ( cd "$cwd" && env ${envs[@]+"${envs[@]}"} setsid --fork nohup bash -c 'echo $$ > "$0"; exec "$@"' "$pf" "$@" >> "$log" 2>&1 < /dev/null )
    for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s "$pf" ] && break; sleep 0.2; done
    pid=$(cat "$pf" 2>/dev/null || true)
    if ! alive "$pid"; then echo "[pidfile] '$name' did not come up (log: $log)" >&2; exit 1; fi
    echo "[pidfile] started '$name' pid=$pid pgid=$(ps -o pgid= -p "$pid" | tr -d ' ') : $(cmdline "$pid")"
    ;;
  stop)
    name=${2:?name}; force=0; [ "${3:-}" = "--force" ] && force=1
    pf="$DIR/$name.pid"; [ -f "$pf" ] || { echo "[pidfile] no pidfile for '$name'" >&2; exit 3; }
    pid=$(cat "$pf"); rm -f "$pf"
    if ! alive "$pid"; then echo "[pidfile] '$name' pid=$pid already gone"; exit 0; fi
    pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
    echo "[pidfile] stopping '$name' pid=$pid pgid=$pgid : $(cmdline "$pid")"
    if [ "$pgid" = "$pid" ]; then kill -TERM -- "-$pid" 2>/dev/null || true; else kill -TERM "$pid" 2>/dev/null || true; fi
    for _ in $(seq 1 25); do alive "$pid" || { echo "[pidfile] '$name' stopped"; exit 0; }; sleep 0.2; done
    if [ "$force" = 1 ]; then
      if [ "$pgid" = "$pid" ]; then kill -KILL -- "-$pid" 2>/dev/null || true; else kill -KILL "$pid" 2>/dev/null || true; fi
      echo "[pidfile] '$name' KILLED (was still alive after TERM + 5s)"
    else
      echo "[pidfile] '$name' still alive after TERM + 5s; re-run with --force to KILL" >&2; exit 1
    fi
    ;;
  status)
    shift; names=("$@"); [ ${#names[@]} -eq 0 ] && names=($(ls "$DIR" 2>/dev/null | sed 's/\.pid$//' || true))
    for n in ${names[@]+"${names[@]}"}; do
      pf="$DIR/$n.pid"; [ -f "$pf" ] || { echo "$n: no pidfile"; continue; }
      pid=$(cat "$pf")
      if alive "$pid"; then echo "$n: alive pid=$pid : $(cmdline "$pid")"; else echo "$n: gone pid=$pid"; fi
    done
    ;;
  *) sed -n '2,10p' "$0" >&2; exit 2 ;;
esac
