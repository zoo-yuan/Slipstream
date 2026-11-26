#!/usr/bin/env python3
"""g1_eval_run.py -- pufferl `eval` wrapped so the replay ego starts at its logged speed.

Replaces the `python -m pufferlib.pufferl eval ...` subprocess that scripts/g1_eval.py used to
launch. argv after the script name is the benchmark name plus the same Hydra overrides, so the
resolved config is byte-for-byte what the old command produced.

Why: on the G1 Apollo scenario bins the controlled ego starts at ~0 m/s although the log says
4-9.5 m/s (route doc .scratch/g1fix-route-2026-11-26.md A-①; the kernel-side cause is still
open). The workaround here re-seeds the ego from the log right after `Drive.reset()` through the
existing co-sim setter `Drive.set_agent_states` -- pufferlib/ itself is not modified.

The patch is installed at import time (not under the __main__ guard) and is marked on the
function, so it is active both when the vecenv forks its workers (inherits the patched class)
and when it spawns them (the main module is re-imported as __mp_main__).

Environment:
  G1_EGO_LOG_INIT=1     enable the hook (replay simulation mode only)
  G1_HOOK_STAMP=<path>  where the hook writes its stamp JSON (written even when the ego could
                        not be seeded: valid=0); parent dir must exist

usage: python scripts/g1_eval_run.py <benchmark> [hydra overrides ...]
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ENV_NAME = "puffer_drive"
HOOK_VERSION = 1
EGO_IDX = 0  # global agent index of the ego (pufferlib/ocean/drive/constants.h:161 EGO_IDX)
# pufferlib/ocean/drive/constants.h:140 ACCEL_LONG_LIMIT[2] = {-5.0f, 2.5f}
ACCEL_LONG_LIMIT = (-5.0, 2.5)


def normalize_heading(delta: float) -> float:
    """Wrap a heading difference to (-pi, pi] (drive.h:525-533 normalize_heading)."""
    delta = float(delta)
    if not abs(delta) < 2.0 * np.pi:
        delta = float(np.fmod(delta, 2.0 * np.pi))
    if delta > np.pi:
        delta -= 2.0 * np.pi
    elif delta < -np.pi:
        delta += 2.0 * np.pi
    return float(delta)


def _valid(cols: dict, t: int) -> bool:
    return 0 <= t < len(cols["valid"]) and int(cols["valid"][t]) == 1


def ego_seed_from_log(cols: dict, init_step: int, log_dt: float) -> dict:
    """Numbers handed to set_agent_states for the ego at log frame `init_step`, or valid=0.

    accel_long and yaw_rate follow the kernel's own seeding, drive.h:706-730
    init_dynamics_state_from_log / compute_log_yaw_rate: longitudinal speed = log velocity
    projected on the log heading, differenced over log_dt (NOT env dt).
    """
    n = len(cols["x"])
    k = min(max(int(init_step), 0), n - 1)
    out = {"valid": 0, "init_step": k, "log_dt": float(log_dt)}
    if not _valid(cols, k):
        return out
    h = float(cols["h"][k])
    vx, vy = float(cols["vx"][k]), float(cols["vy"][k])
    cos_h, sin_h = float(np.cos(h)), float(np.sin(h))
    out.update({"x": float(cols["x"][k]), "y": float(cols["y"][k]), "z": float(cols["z"][k]),
                "heading": h, "vx": vx, "vy": vy, "log_v": float(np.hypot(vx, vy))})
    # accel_long (drive.h:716-724): only defined when the next log frame is valid; otherwise the
    # kernel leaves the seeded value alone, which this hook cannot read back -> reported, not guessed.
    nxt = k + 1
    if _valid(cols, nxt):
        speed_now = vx * cos_h + vy * sin_h
        speed_next = float(cols["vx"][nxt]) * cos_h + float(cols["vy"][nxt]) * sin_h
        out["accel_long"] = float(np.clip((speed_next - speed_now) / log_dt, *ACCEL_LONG_LIMIT))
        out["accel_long_source"] = "drive.h:716-724"
    else:
        out["accel_long"] = 0.0
        out["accel_long_source"] = "next log frame invalid: 0.0 passed (drive.h:716 keeps the kernel value)"
    # yaw_rate (drive.h:686-704 compute_log_yaw_rate): centred difference when both neighbours
    # are valid, else forward, else backward; at init_step 0 this is (h[1]-h[0]) / log_dt.
    prev = k - 1
    has_prev, has_next = _valid(cols, prev), _valid(cols, nxt)
    if has_prev and has_next:
        out["yaw_rate"] = normalize_heading(float(cols["h"][nxt]) - float(cols["h"][prev])) / (2.0 * log_dt)
    elif has_next:
        out["yaw_rate"] = normalize_heading(float(cols["h"][nxt]) - h) / log_dt
    elif has_prev:
        out["yaw_rate"] = normalize_heading(h - float(cols["h"][prev])) / log_dt
    else:
        out["yaw_rate"] = 0.0
    out["valid"] = 1
    return out


def seed_ego_from_log(env) -> dict:
    """Run inside Drive.reset() after the original reset. -> stamp dict (raises on misuse)."""
    assert env.num_envs == 1, (
        "set_agent_states only writes vec->envs[0] (env_binding.h:1045/1113); "
        f"this harness supports single-env eval only, got num_envs={env.num_envs}"
    )
    import data_utils.mirror_map_bin as mbin

    data = mbin.read_bin(Path(env.map_files[0]))
    cols = data["agents"][EGO_IDX]["cols"]
    seed = ego_seed_from_log(cols, env.init_step, float(data["log_dt"]))
    stamp = {"hook_version": HOOK_VERSION, "pid": os.getpid(), "num_envs": int(env.num_envs),
             "init_step": int(env.init_step), "dt": float(env.dt), "map": str(env.map_files[0]),
             **seed}
    if seed["valid"]:
        # steering is not passed: c_set_agent_states then derives it from yaw_rate with the same
        # formula init_dynamics_state_from_log uses (drive.h:5097-5107 vs :728-730).
        env.set_agent_states(
            idx=np.array([EGO_IDX], dtype=np.int32),
            x=np.array([seed["x"]], dtype=np.float32),
            y=np.array([seed["y"]], dtype=np.float32),
            z=np.array([seed["z"]], dtype=np.float32),
            heading=np.array([seed["heading"]], dtype=np.float32),
            vx=np.array([seed["vx"]], dtype=np.float32),
            vy=np.array([seed["vy"]], dtype=np.float32),
            yaw_rate=np.array([seed["yaw_rate"]], dtype=np.float32),
            accel_long=np.array([seed["accel_long"]], dtype=np.float32),
        )
        stamp["recompute_observations"] = env.recompute_observations() is not None
    return stamp


def write_stamp(stamp: dict, path: str | None) -> None:
    """Overwrite the stamp file; stamps written by other pids are kept under `other_pids`."""
    if not path:
        raise RuntimeError("G1_EGO_LOG_INIT=1 requires G1_HOOK_STAMP=<json path>")
    path = Path(path)
    previous = []
    if path.exists():
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict) and old.get("pid") != stamp["pid"]:
            previous = [old, *[s for s in old.get("other_pids", []) if s.get("pid") != stamp["pid"]]]
    stamp["other_pids"] = previous
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(stamp, indent=1, sort_keys=True))
    os.replace(tmp, path)


def install_hook():
    """Monkeypatch Drive.reset; idempotent. -> the patched reset."""
    from pufferlib.ocean.drive import drive as drive_module

    if getattr(drive_module.Drive.reset, "_g1_ego_log_init", False):
        return drive_module.Drive.reset
    orig = drive_module.Drive.reset

    def reset(self, seed=None):
        out = orig(self, seed=seed)
        if os.environ.get("G1_EGO_LOG_INIT") == "1" and getattr(self, "simulation_mode_str", "") == "replay":
            write_stamp(seed_ego_from_log(self), os.environ.get("G1_HOOK_STAMP"))
        return out

    reset._g1_ego_log_init = True
    reset._g1_orig_reset = orig
    drive_module.Drive.reset = reset
    return reset


# Import time on purpose: fork inherits the patched class, spawn re-imports this module.
install_hook()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    # pufferl.main() pops mode, env_name and benchmark off sys.argv (pufferlib/pufferl.py:3152-3167).
    sys.argv = [sys.argv[0], "eval", ENV_NAME, *sys.argv[1:]]
    from pufferlib import pufferl

    pufferl.main()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
