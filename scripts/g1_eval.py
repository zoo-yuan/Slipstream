#!/usr/bin/env python3
"""g1_eval.py -- zero-shot replay eval of PufferDrive policies on Apollo scenario
bins (G1 gate-2 P3a, route r1).

Per (model, scenario bin): pufferl eval with env.simulation_mode=replay +
env.control_mode=control_sdc_only (sdc_controller=policy, background = log replay
via move_expert), replays kept (.replay.zlib), then:

  safety   : collision steps from geometry (ego OBB vs background OBB per frame,
             agent_f32 x/y/heading/len/wid) with the glm log-replay attribution
             split -- ego-forward-hit (bearing of bg center in ego frame within
             +-60 deg) vs background-rear/side-rear intrusion (pseudo-collision
             bucket: log background does not yield);
  efficiency: speed attainment, five rules of scripts/speed_attainment.py, with
             the limit source BYPASSED to the bin lane table (review B2): per step
             the ego's current lane index (agent_i32 col6) looks up the bin road
             speed_limit directly; no-lane steps and missing-limit lanes (<=0)
             are excluded and counted separately -- the kernel's 15 m/s fallback
             can never masquerade as a real 15 limit;
  progress : sim route progress = arc length of the driven ego trajectory over
             the safe-driver log arc (the log is the metric denominator, not
             supervision), plus the kernel episode_metrics progress_ratio.

v8 (route doc .scratch/g1fix-route-2026-11-26.md section G, 2026-11-26) is the default:
  harness : env.dt=0.1 (= log rate), collision/offroad_behavior=ignore, ego initial speed
            seeded from the log by scripts/g1_eval_run.py, eval.action_selection left at the
            pufferl default (mean), existing replays refused unless --force;
  gate    : per bag, before any table row -- resolved dt/behaviours, hook stamp, first-step
            displacement (gate_scenario); a failure marks the bag `invalid_harness` and the
            process exits non-zero;
  metrics : scripts/g1_metrics.score_scenario / aggregate (required, no fallback);
  legacy  : the pre-v8 fields above are still computed and kept per row under
            `legacy_v7_fields` for comparison only (not table metrics);
  outputs : <out dir>/eval_v8/<label>/<stem>/, default --out artifacts/g1/g1_results_v8_<label>.json.

Usage (lab42, CPU): G1_CPU=1 python scripts/g1_eval.py --run-evals \
  --scenarios artifacts/g1/scenarios_v7 --models E3=<ckpt .pt>
  python scripts/g1_eval.py --write-void artifacts/g1/g1   # VOID.json for the v1-v7 results
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
F32_X, F32_Y, F32_H, F32_LEN, F32_WID, F32_SPD = 0, 1, 3, 4, 5, 6
I32_ACTIVE, I32_STOPPED, I32_REMOVED, I32_LANE, I32_SLOT = 3, 4, 5, 6, 7
SPEED_CAP = 20.0
MOVING = 2.0

V8_DT = 0.1  # = log rate: replay steps one log frame per sim step (benchmark.yaml:96 comment)
V8_HOOK_VERSION = 1
STAMP_NAME = "g1_hook_stamp.json"
RESOLVED_NAME = "resolved_benchmark.yaml"
V_LOG_MIN = 1.0  # m/s: at or below this the first-step displacement is not asserted
D1_RATIO_MIN, D1_RATIO_MAX = 0.5, 1.5
INVALID_HARNESS = "invalid_harness"
VOID_RESULTS = (
    "g1_results_10.json", "g1_results_10_mode.json", "g1_results_bc400_mode.json",
    "g1_results_v2.json", "g1_results_v3.json", "g1_results_v4.json", "g1_results_v5.json",
    "g1_results_v7.json",
)
VOID_REASON = "harness defects A①-⑤ (see .scratch/g1fix-route-2026-11-26.md)"


def newest_model(ckpt_dir: Path) -> Path:
    models = sorted((ckpt_dir / "models").glob("model_puffer_drive_*.pt"))
    if not models:
        models = sorted((ckpt_dir / "best_models").glob("best_trainer_state_*.pt"))
    if not models:
        raise SystemExit(f"no model .pt under {ckpt_dir}")
    return models[-1]


def run_eval(benchmark, bin_path, model_path, out_dir, scenario_length, num_agents):
    """One pufferl eval over ONE scenario bin (map_dir pinned to the file).

    Same Hydra overrides as the pre-v8 command plus env.dt / collision_behavior /
    offroad_behavior; pufferl main() is entered through scripts/g1_eval_run.py, whose
    Drive.reset hook seeds the ego from the log. eval.action_selection is not overridden
    (pufferl default `mean`); the pre-v8 G1_ACTION_SELECT=mode switch is not honoured."""
    cmd = [
        PY, str(REPO / "scripts" / "g1_eval_run.py"), benchmark,
        f"load_model_path={model_path}",
        f"env.map_dir={bin_path}",
        "env.simulation_mode=replay",
        "env.hazard_enable=false",
        "env.cosim_partner_slots=0",
        "env.control_mode=control_sdc_only",
        "env.sdc_controller=policy",
        "env.non_sdc_controller=replay",
        "env.non_vehicle_controller=replay",
        "env.speed_limit_random_prob=0",  # G1 scenario bins carry no speed-zone section (v4/v5); E3 checkpoint config asks for randomization
        *(["train.device=cpu", "train.compile=false"] if os.environ.get("G1_CPU") == "1" else []),
        f"eval.num_agents={num_agents}",
        f"env.scenario_length={scenario_length}",
        "env.init_step=0",
        "env.num_maps=1",
        "eval.num_scenarios=1",
        "eval.capture_observations=true",
        "eval.keep_zlib_replays=true",
        "eval.render_scenarios=true",
        f"eval.output_dir_name={out_dir}",
        "eval.output_subdir=g1",
        "wandb=False",
        # v8 harness (route doc G, R2): gate_scenario reads these back from resolved_benchmark.yaml
        f"env.dt={V8_DT}",
        "env.collision_behavior=ignore",
        "env.offroad_behavior=ignore",
    ]
    return cmd


def eval_env(out_dir):
    """Environment of one eval subprocess: hook on, stamp inside the bag's eval dir."""
    return dict(os.environ, G1_EGO_LOG_INIT="1", G1_HOOK_STAMP=str(Path(out_dir) / STAMP_NAME))


def load_replay(path, chunk_names=frozenset({"obs", "obs_scale", "agent_f32", "agent_i32"})):
    import pufferlib.viz
    return pufferlib.viz.read_replay_zlib(str(path), chunk_names=set(chunk_names))


def obb_overlap(ax, ay, ah, alen, awid, bx, by, bh, blen, bwid):
    """Axis-aligned test in each frame (SAT on two rotated rects), float32 in/out."""
    def corners(x, y, h, ln, wd):
        c, s = np.cos(h), np.sin(h)
        hl, hw = 0.5 * ln, 0.5 * wd
        dx = np.array([hl, hl, -hl, -hl])
        dy = np.array([hw, -hw, -hw, hw])
        return np.stack([x + dx * c - dy * s, y + dx * s + dy * c], axis=-1)
    a = corners(ax, ay, ah, alen, awid)
    b = corners(bx, by, bh, blen, bwid)
    for rect in (a, b):
        for k in range(4):
            e = rect[(k + 1) % 4] - rect[k]
            n = np.array([-e[1], e[0]])
            n = n / (np.hypot(*n) + 1e-9)
            pa = a @ n
            pb = b @ n
            if pa.min() > pb.max() or pb.min() > pa.max():
                return False
    return True


def collision_attribution(agent_f32, agent_i32):
    """-> (ego_fwd_steps, bg_intrusion_steps, collision_steps, collided_bg ids)."""
    frames, cap, _ = agent_f32.shape
    fwd = intr = 0
    collided = set()
    for t in range(frames):
        ex, ey, eh = (agent_f32[t, 0, F32_X], agent_f32[t, 0, F32_Y], agent_f32[t, 0, F32_H])
        elen, ewid = agent_f32[t, 0, F32_LEN], agent_f32[t, 0, F32_WID]
        for j in range(1, cap):
            if agent_f32[t, j, F32_X] == 0 and agent_f32[t, j, F32_Y] == 0 and agent_f32[t, j, F32_LEN] == 0:
                continue  # uncreated slot
            if agent_i32[t, j, I32_ACTIVE] != 1:
                continue
            bx, by, bh = (agent_f32[t, j, F32_X], agent_f32[t, j, F32_Y], agent_f32[t, j, F32_H])
            if not obb_overlap(ex, ey, eh, elen, ewid, bx, by, bh,
                               agent_f32[t, j, F32_LEN], agent_f32[t, j, F32_WID]):
                continue
            rel = np.arctan2(by - ey, bx - ex) - eh
            rel = (rel + np.pi) % (2 * np.pi) - np.pi
            if abs(rel) <= np.pi / 3:
                fwd += 1
            else:
                intr += 1
            collided.add(int(j))
    return fwd, intr, fwd + intr, sorted(collided)


def arc_len(xy):
    return float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))


def attainment_with_bin_limits(replay, lane_limits):
    """Five rules, limit source = bin lane table via i32 col6 (B2 bypass).

    agent_f32/agent_i32 rows are AGENT indices (speed_attainment's slot map
    resolves per-slot rows of the obs chunk the same way); the ego is agent 0
    (constants.h EGO_IDX), so row 0 is the ego in both chunks."""
    header, chunks = replay
    agent_f32, agent_i32 = chunks["agent_f32"], chunks["agent_i32"]
    frames = min(agent_f32.shape[0], agent_i32.shape[0])
    frame_idx = np.arange(frames)
    speed = agent_f32[frame_idx, 0, F32_SPD]
    lane_idx = agent_i32[frame_idx, 0, I32_LANE]
    active = agent_i32[frame_idx, 0, I32_ACTIVE] == 1
    frozen = ((agent_i32[frame_idx, 0, I32_STOPPED] == 1)
              | (agent_i32[frame_idx, 0, I32_REMOVED] == 1))
    limit = np.array([lane_limits.get(int(li), -1.0) if li != -1 else -1.0
                      for li in lane_idx], dtype=np.float64)
    no_lane = active & ~frozen & (lane_idx == -1)
    missing_limit = active & ~frozen & (lane_idx != -1) & (limit <= 0)
    over_cap = active & ~frozen & (limit > SPEED_CAP)
    included = active & ~frozen & (limit > 0) & (limit <= SPEED_CAP)
    moving = included & (speed >= MOVING)
    res = {
        "steps_active": int(active.sum()),
        "steps_no_lane": int(no_lane.sum()),
        "steps_missing_lane_limit": int(missing_limit.sum()),
        "steps_capped_limit": int(over_cap.sum()),
        "steps_included": int(included.sum()),
    }
    for eps in (0.5, 1.0, 2.0):
        att = included & (np.abs(speed - limit) <= eps)
        res[f"attained@{eps:g}"] = int(att.sum())
        res[f"attained_moving@{eps:g}"] = int((att & moving).sum())
    if res["steps_included"]:
        res["attainment@1.0"] = res["attained@1"] / res["steps_included"]
        res["mean_deficit_mps"] = float(np.mean((speed - limit)[included]))
        res["mean_speed"] = float(np.mean(speed[included]))
    return res


def evaluate_replay(replay_path, scenario_bin):
    """Pre-v8 fields (kept for comparison only; the arc-length progress counts respawns)."""
    import data_utils.mirror_map_bin as mbin
    data = mbin.read_bin(scenario_bin)
    lane_limits = {r["id"]: r["speed_limit"] for r in data["roads"] if 0 <= r["type"] <= 9}
    replay = load_replay(replay_path)
    att = attainment_with_bin_limits(replay, lane_limits)
    agent_f32, agent_i32 = replay[1]["agent_f32"], replay[1]["agent_i32"]
    fwd, intr, total, collided = collision_attribution(agent_f32, agent_i32)
    # progress: driven ego arc / safe-driver log arc
    frames = agent_f32.shape[0]
    ego_xy = agent_f32[:frames, 0, :2]
    log_xy = np.stack([data["agents"][0]["cols"]["x"][:frames],
                       data["agents"][0]["cols"]["y"][:frames]], axis=1)
    prog = arc_len(ego_xy) / arc_len(log_xy) if arc_len(log_xy) > 0 else None
    return {
        "attainment": att,
        "collision": {"ego_forward_steps": fwd, "bg_intrusion_steps": intr,
                      "collision_steps": total, "collided_bg": collided,
                      "any_collision": total > 0,
                      "attribution": "log-replay background never yields; "
                                     "bg_intrusion bucket is the pseudo-collision "
                                     "share (glm r1)"},
        "route_progress_vs_safedriver": None if prog is None else round(prog, 4),
        "log_arc_m": round(arc_len(log_xy), 1),
    }


# ---------------------------------------------------------------- v8 gate + scoring
def first_step_disp(ego_xy):
    """d1 = distance the ego moves between replay frames 0 and 1 (m); None if < 2 frames."""
    xy = np.asarray(ego_xy, dtype=np.float64).reshape(-1, 2)
    return float(np.hypot(*(xy[1] - xy[0]))) if len(xy) >= 2 else None


def first_step_ratio(d1, v_log, dt):
    """d1 / (v_log * dt): 1.0 = the ego covered exactly one dt of its logged speed."""
    return float(d1) / (float(v_log) * float(dt))


def gate_scenario(resolved, stamp, ego_xy, v_log):
    """Table gate for one bag (route doc G, R2 + hook rule 5). Pure.

    resolved: parsed resolved_benchmark.yaml (or None); stamp: parsed hook stamp (or None);
    ego_xy: replay ego x/y per frame from frame 0 (or None); v_log: logged ego speed at
    init_step (m/s, or None). -> {ok, failures, ... the numbers the checks ran on}.
    """
    g = {"ok": True, "failures": [], "resolved_dt": None, "collision_behavior": None,
         "offroad_behavior": None, "action_selection": None, "hook_version": None,
         "stamp_valid": None, "v_log": None, "first_step_disp_m": None,
         "first_step_ratio": None, "first_step_checked": False}
    args_cfg = resolved.get("args") if isinstance(resolved, dict) else None
    env_cfg = args_cfg.get("env") if isinstance(args_cfg, dict) else None
    if not isinstance(env_cfg, dict):
        g["failures"].append(f"{RESOLVED_NAME} missing or has no args.env")
    else:
        g["resolved_dt"] = env_cfg.get("dt")
        g["collision_behavior"] = env_cfg.get("collision_behavior")
        g["offroad_behavior"] = env_cfg.get("offroad_behavior")
        eval_cfg = args_cfg.get("eval")
        g["action_selection"] = eval_cfg.get("action_selection") if isinstance(eval_cfg, dict) else None
        dt = g["resolved_dt"]
        if not (isinstance(dt, (int, float)) and not isinstance(dt, bool) and abs(dt - V8_DT) <= 1e-9):
            g["failures"].append(f"resolved env.dt={dt!r}, expected {V8_DT}")
        if g["collision_behavior"] != "ignore":
            g["failures"].append(f"resolved env.collision_behavior={g['collision_behavior']!r}, expected 'ignore'")
        if g["offroad_behavior"] != "ignore":
            g["failures"].append(f"resolved env.offroad_behavior={g['offroad_behavior']!r}, expected 'ignore'")
    if not isinstance(stamp, dict):
        g["failures"].append(f"hook stamp {STAMP_NAME} missing")
    else:
        g["hook_version"] = stamp.get("hook_version")
        g["stamp_valid"] = stamp.get("valid")
        if g["hook_version"] != V8_HOOK_VERSION:
            g["failures"].append(f"hook_version={g['hook_version']!r}, expected {V8_HOOK_VERSION}")
        elif g["stamp_valid"] != 1:
            g["failures"].append("hook stamp valid=0: the ego was not seeded from the log")
    if v_log is None:
        g["failures"].append("v_log unavailable: no logged ego speed at init_step")
    else:
        g["v_log"] = round(float(v_log), 4)
    if g["v_log"] is not None and g["v_log"] > V_LOG_MIN:
        g["first_step_checked"] = True
        d1 = first_step_disp(ego_xy) if ego_xy is not None else None
        if d1 is not None:
            g["first_step_disp_m"] = round(d1, 4)
        if d1 is None:
            g["failures"].append("replay has no frames 0-1 for the first-step displacement")
        elif isinstance(g["resolved_dt"], (int, float)):
            g["first_step_ratio"] = r = round(first_step_ratio(d1, g["v_log"], g["resolved_dt"]), 4)
            if not D1_RATIO_MIN <= r <= D1_RATIO_MAX:
                g["failures"].append(
                    f"first-step displacement d1={d1:.3f}m, d1/(v_log*dt)={r:.3f} outside "
                    f"[{D1_RATIO_MIN}, {D1_RATIO_MAX}] (v_log={g['v_log']} m/s, dt={g['resolved_dt']})")
    g["ok"] = not g["failures"]
    return g


def find_replays(out_dir):
    return sorted(Path(out_dir).glob("**/*.replay.zlib"))


def check_replay_reuse(out_dirs, force):
    """-> eval dirs that already hold a replay and must be cleared ([] = nothing to clear).
    Raises SystemExit when such a dir exists and force is off: v8 never scores or overwrites
    a replay it did not produce in this run."""
    stale = [Path(d) for d in out_dirs if find_replays(d)]
    if stale and not force:
        raise SystemExit("refusing to reuse existing replays (re-run with --force to clear):\n  "
                         + "\n  ".join(str(d) for d in stale))
    return stale


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def load_resolved(path):
    import yaml
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def log_speed_at(bin_path, k):
    """Logged ego speed hypot(vx, vy) at log frame k (m/s); None if that frame is not valid."""
    import data_utils.mirror_map_bin as mbin
    cols = mbin.read_bin(bin_path)["agents"][0]["cols"]
    if not 0 <= k < len(cols["valid"]) or int(cols["valid"][k]) != 1:
        return None
    return float(np.hypot(cols["vx"][k], cols["vy"][k]))


def load_metrics_module():
    """scripts/g1_metrics.py is REQUIRED by v8 (contract: score_scenario, aggregate)."""
    try:
        return importlib.import_module("scripts.g1_metrics")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"v8 needs scripts/g1_metrics.py (pending merge); there is no fallback. Import error: {exc}") from exc


def _read(fn, *args):
    """-> (value, error text): never raises; the error is reported through the gate."""
    try:
        return fn(*args), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def score_bag(bin_path, out_dir, metrics_module):
    """Read one bag's eval outputs -> row. Any gate failure -> valid=False, invalid_harness."""
    out_dir = Path(out_dir)
    replays = find_replays(out_dir)
    resolved_paths = sorted(out_dir.glob(f"**/{RESOLVED_NAME}"))
    stamp = load_json(out_dir / STAMP_NAME)
    k = stamp.get("init_step") if isinstance(stamp, dict) and isinstance(stamp.get("init_step"), int) else 0
    extra = []
    v_log, err = _read(log_speed_at, bin_path, k)
    if err:
        extra.append(f"log speed: {err}")
    elif v_log is None:
        extra.append(f"log frame {k} of the scenario bin is invalid: no logged ego speed")
    resolved = None
    if len(resolved_paths) != 1:
        extra.append(f"{len(resolved_paths)} {RESOLVED_NAME} files under {out_dir}, expected 1")
    else:
        resolved, err = _read(load_resolved, resolved_paths[0])
        if err:
            extra.append(f"resolved config: {err}")
    ego_xy = None
    if len(replays) != 1:
        extra.append(f"{len(replays)} replays under {out_dir}, expected 1")
    else:
        ego_xy, err = _read(lambda: load_replay(replays[0], frozenset({"agent_f32"}))[1]["agent_f32"][:, 0, :2])
        if err:
            extra.append(f"replay: {err}")
    gate = gate_scenario(resolved, stamp, ego_xy, v_log)
    gate["failures"] = gate["failures"] + extra
    gate["ok"] = not gate["failures"]
    gate["stamp"] = stamp
    base = {"bin": str(bin_path), "replay": str(replays[0]) if len(replays) == 1 else None,
            "eval_dir": str(out_dir), "harness_gate": gate}
    if not gate["ok"]:
        return {**base, "valid": False, "reason": INVALID_HARNESS}
    row, err = _read(metrics_module.score_scenario, bin_path, replays[0])
    if err:  # a metric crash is a harness failure, never a skipped bag
        gate["failures"].append(f"g1_metrics.score_scenario raised {err}")
        gate["ok"] = False
        return {**base, "valid": False, "reason": INVALID_HARNESS}
    row["legacy_v7_fields"], err = _read(evaluate_replay, replays[0], bin_path)
    if err:
        row["legacy_v7_fields"] = {"error": err}
    return {**base, **row, "harness_gate": gate}


def build_void_manifest(directory, names=VOID_RESULTS, reason=VOID_REASON):
    """One entry per pre-v8 result file: {file, status, mtime, size, sha256, reason}.
    Only reads the old files. Result files neither listed nor v8 are reported, not voided."""
    directory = Path(directory)
    entries = []
    for name in names:
        path = directory / name
        if not path.is_file():
            entries.append({"file": name, "status": "missing",
                            "reason": f"not present under {directory} when VOID.json was written"})
            continue
        stat = path.stat()
        entries.append({
            "file": name, "status": "void",
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
            "size": stat.st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "reason": reason,
        })
    listed = set(names)
    unlisted = sorted(p.name for p in directory.glob("g1_results*.json")
                      if p.name not in listed and not p.name.startswith("g1_results_v8_"))
    return {"schema": "g1_void_manifest", "as_of": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "directory": str(directory), "reason": reason, "files": entries,
            "unlisted_result_files": unlisted}


def write_void_manifest(directory):
    """Write <directory>/VOID.json once (an existing manifest is never overwritten)."""
    out = Path(directory) / "VOID.json"
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting (remove it deliberately to regenerate)")
    manifest = build_void_manifest(directory)
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False))
    return 0


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def _threshold_sources(metrics_module) -> list | None:
    """Flat [{name, value, source}] from scripts/g1_metrics.threshold_sources(load_thresholds()); None (with a
    reason string) when the module does not expose them."""
    try:
        return list(metrics_module.threshold_sources(metrics_module.load_thresholds()))
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        return [{"name": "thresholds", "value": None, "source": f"unavailable: {type(exc).__name__}: {exc}"}]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", help="dir of apollo__*.bin scenario bins (required unless --write-void)")
    ap.add_argument("--models", nargs="+",
                    help="LABEL=ckpt_dir_or_pt ... (required unless --write-void)")
    ap.add_argument("--benchmark", default="carla")
    ap.add_argument("--out", default=None,
                    help="results JSON; default artifacts/g1/g1_results_v8_<label>.json. "
                         "Eval dirs = <out dir>/eval_v8/<label>/<stem>")
    ap.add_argument("--run-evals", action="store_true",
                    help="run pufferl eval (default: metrics only, from existing v8 replays)")
    ap.add_argument("--force", action="store_true",
                    help="clear eval dirs that already hold replays (default: refuse)")
    ap.add_argument("--write-void", metavar="DIR",
                    help="write DIR/VOID.json for the v1-v7 result files, then exit")
    args = ap.parse_args()
    if args.write_void:
        return write_void_manifest(args.write_void)
    if not args.scenarios or not args.models:
        ap.error("--scenarios and --models are required")

    metrics_module = load_metrics_module()
    scenario_bins = sorted(Path(args.scenarios).glob("apollo__*.bin"))
    if not scenario_bins:
        raise SystemExit(f"no apollo__*.bin under {args.scenarios}")
    models = {}
    for spec in args.models:
        label, sep, path = spec.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--models expects LABEL=ckpt_dir_or_pt, got {spec!r}")
        model = Path(path)
        models[label] = newest_model(model) if model.is_dir() else model
    if args.out and len(models) > 1:
        raise SystemExit("--out names one file; with several --models labels leave it unset")

    import data_utils.mirror_map_bin as mbin
    plans = {}  # (label, stem) -> model / results file / eval dir / env sizes
    for label, model in models.items():
        out = (Path(args.out).absolute() if args.out
               else Path("artifacts/g1").absolute() / f"g1_results_v8_{label}.json")
        for bin_path in scenario_bins:
            data = mbin.read_bin(bin_path)
            plans[(label, bin_path.stem)] = {
                "model": model, "out": out,
                "eval_dir": out.parent / "eval_v8" / label / bin_path.stem,
                "scenario_length": max(1, data["agents"][0]["T"] - 1) if data["agents"] else 1,
                "num_agents": len(data["agents"]),
            }
    if args.run_evals:
        stale = check_replay_reuse((p["eval_dir"] for p in plans.values()), args.force)
        import shutil
        for d in stale:
            shutil.rmtree(d, ignore_errors=True)

    rc = 0
    for label, model in models.items():
        rows = {}
        for bin_path in scenario_bins:
            plan = plans[(label, bin_path.stem)]
            eval_dir, stem = plan["eval_dir"], bin_path.stem
            if args.run_evals:
                eval_dir.mkdir(parents=True, exist_ok=True)
                cmd = run_eval(args.benchmark, bin_path, plan["model"], eval_dir,
                               plan["scenario_length"], plan["num_agents"])
                log = eval_dir.parent / f"{stem}.log"
                with open(log, "w") as lf:
                    proc_rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO,
                                              env=eval_env(eval_dir))
                if proc_rc != 0:
                    rows[stem] = {"valid": False, "reason": INVALID_HARNESS, "eval_rc": proc_rc,
                                  "bin": str(bin_path), "eval_dir": str(eval_dir), "log": str(log),
                                  "harness_gate": {"ok": False, "failures": [f"eval subprocess rc={proc_rc}"]}}
                    print(f"[{label}] {stem}: eval rc={proc_rc} -> {log}", flush=True)
                    continue
            rows[stem] = score_bag(bin_path, eval_dir, metrics_module)
            row, g = rows[stem], rows[stem]["harness_gate"]
            print(f"[{label}] {stem}: valid={row['valid']} reason={row['reason']} "
                  f"d1={g.get('first_step_disp_m')}m ratio={g.get('first_step_ratio')} "
                  f"dt={g.get('resolved_dt')} stamp_v={g.get('hook_version')}"
                  + ("" if g["ok"] else f" FAIL={g['failures']}"), flush=True)

        row_list = list(rows.values())
        invalid_harness = sorted(s for s, r in rows.items() if r["reason"] == INVALID_HARNESS)
        rc = rc or (1 if invalid_harness else 0)
        aggregate = metrics_module.aggregate(row_list)
        results = {
            "schema": "g1_results_v8",
            "as_of": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": {"label": label, "ckpt": str(model)},
            "scenarios_dir": str(Path(args.scenarios).absolute()),
            "benchmark": args.benchmark,
            "harness": {
                "version": "v8",
                "eval_dt": V8_DT, "collision_behavior": "ignore", "offroad_behavior": "ignore",
                "action_selection": "mean",
                "action_selection_source": "pufferl eval default (pufferlib/config/puffer_drive.yaml "
                                          "action_selection: mean), not overridden; per-bag resolved value "
                                          "in rows[*].harness_gate.action_selection",
                "ego_log_init": "G1_EGO_LOG_INIT=1 -> scripts/g1_eval_run.py Drive.reset hook "
                                f"(hook_version {V8_HOOK_VERSION})",
                "gate": [f"resolved {RESOLVED_NAME}: env.dt=={V8_DT}, collision_behavior==ignore, "
                         "offroad_behavior==ignore",
                         f"hook stamp {STAMP_NAME}: hook_version=={V8_HOOK_VERSION} and the ego was seeded",
                         f"first-step displacement: v_log>{V_LOG_MIN:g} m/s -> "
                         f"{D1_RATIO_MIN} <= d1/(v_log*dt) <= {D1_RATIO_MAX}"],
                "replay_reuse": "refused unless --force",
                "metrics_module": getattr(metrics_module, "__file__", None),
            },
            "n_total": len(row_list),
            "aggregate": aggregate,
            "invalid_harness": invalid_harness,
            "deviations": sorted({d for r in row_list for d in r.get("deviations", [])}),
            # verifier C6 (2026-11-27): rows never carry `thresholds` -> embed the metric module's own table
            # (every constant with its devkit file:line), so the artifact is self-contained (route doc R3).
            "thresholds": _threshold_sources(metrics_module),
            "legacy_v7_fields_note": "rows[*].legacy_v7_fields = pre-v8 definitions kept for "
                                     "comparison only (arc-length progress counts respawn jumps; "
                                     "the collision split is the pseudo-collision bucket); not table metrics",
            "rows": rows,
        }
        out = plans[(label, scenario_bins[0].stem)]["out"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, default=_json_default))
        print(f"[done] -> {out}  n_valid={aggregate['n_valid']}/{len(row_list)} "
              f"invalid_harness={invalid_harness or 0}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
