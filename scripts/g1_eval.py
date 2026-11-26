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

Usage (lab42): python scripts/g1_eval.py --scenarios artifacts/g1/scenarios \
  --models E3=artifacts/t3-sweep/ckpt/E3_lane_progv1/models/< newest .pt > \
           16x=artifacts/t3-f16-16x/ckpt/R_ent5_off23/models/< newest .pt > \
  --out artifacts/g1/g1_results_10.json
"""

from __future__ import annotations

import argparse
import json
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


def newest_model(ckpt_dir: Path) -> Path:
    models = sorted((ckpt_dir / "models").glob("model_puffer_drive_*.pt"))
    if not models:
        models = sorted((ckpt_dir / "best_models").glob("best_trainer_state_*.pt"))
    if not models:
        raise SystemExit(f"no model .pt under {ckpt_dir}")
    return models[-1]


import os


import os


def run_eval(benchmark, bin_path, model_path, out_dir, scenario_length, num_agents):
    """One pufferl eval over ONE scenario bin (map_dir pinned to the file)."""
    cmd = [
        PY, "-m", "pufferlib.pufferl", "eval", "puffer_drive", benchmark,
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
        *(["eval.action_selection=mode"] if os.environ.get("G1_ACTION_SELECT") == "mode" else []),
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
    ]
    return cmd


def load_replay(path):
    import pufferlib.viz
    return pufferlib.viz.read_replay_zlib(str(path), chunk_names={"obs", "obs_scale", "agent_f32", "agent_i32"})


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", required=True, help="dir of apollo__*.bin scenario bins")
    ap.add_argument("--models", nargs="+", required=True,
                    help="LABEL=ckpt_dir_or_pt ...")
    ap.add_argument("--benchmark", default="carla")
    ap.add_argument("--out", default="artifacts/g1/g1_results_10.json")
    ap.add_argument("--run-evals", action="store_true",
                    help="run pufferl eval (default: metrics only, from existing replays)")
    args = ap.parse_args()

    scenario_bins = sorted(Path(args.scenarios).glob("apollo__*.bin"))
    results = {"as_of": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
               "n_scenarios": len(scenario_bins), "models": {}, "per_scenario": {}}

    import data_utils.mirror_map_bin as mbin
    for label, spec in (m.split("=", 1) for m in args.models):
        model = Path(spec)
        if model.is_dir():
            model = newest_model(model)
        results["models"][label] = {"ckpt": str(model)}
        for bin_path in scenario_bins:
            data = mbin.read_bin(bin_path)
            T = data["agents"][0]["T"] if data["agents"] else 0
            n_agents = len(data["agents"])
            out_dir = (Path(args.out).parent / "eval" / label / bin_path.stem).absolute()
            if args.run_evals:
                import shutil
                shutil.rmtree(out_dir, ignore_errors=True)
                cmd = run_eval(args.benchmark, bin_path, model, out_dir, max(1, T - 1), n_agents)
                log = out_dir.parent / f"{bin_path.stem}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "w") as lf:
                    rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)
                if rc != 0:
                    results["per_scenario"].setdefault(label, {})[bin_path.stem] = {
                        "eval_rc": rc, "log": str(log)}
                    continue
            replays = sorted(out_dir.glob("**/*.replay.zlib"))
            if not replays:
                results["per_scenario"].setdefault(label, {})[bin_path.stem] = {
                    "error": "no replay bundle", "out_dir": str(out_dir)}
                continue
            try:
                metrics = evaluate_replay(replays[0], bin_path)
            except Exception as exc:  # noqa: BLE001
                metrics = {"error": f"{type(exc).__name__}: {exc}"}
            metrics["replay"] = str(replays[0])
            results["per_scenario"].setdefault(label, {})[bin_path.stem] = metrics
            print(f"[{label}] {bin_path.stem}: {json.dumps(metrics)[:220]}", flush=True)

    # aggregate three-party readings per model (defensive: keys may be absent per-row)
    import numpy as _np
    for label, scen in results["per_scenario"].items():
        ok = [m for m in scen.values() if "attainment" in m]
        def _agg(key_path, cast=float):
            vals = []
            for m in ok:
                v = m
                for k in key_path:
                    v = v.get(k) if isinstance(v, dict) else None
                    if v is None: break
                if isinstance(v, (int, float)): vals.append(cast(v))
            return (float(_np.mean(vals)) if vals else None)
        agg = {
            "n": len(ok),
            "collision_scenarios": sum(1 for m in ok if m.get("collision", {}).get("any_collision")),
            "ego_forward_steps_total": sum(m.get("collision", {}).get("ego_forward_steps", 0) for m in ok),
            "bg_intrusion_steps_total": sum(m.get("collision", {}).get("bg_intrusion_steps", 0) for m in ok),
            "attainment@1.0_mean": _agg(["attainment", "attainment@1.0"]),
            "attained@1_sum": sum(m.get("attainment", {}).get("attained@1", 0) for m in ok),
            "steps_included_sum": sum(m.get("attainment", {}).get("steps_included", 0) for m in ok),
            "route_progress_mean": _agg(["route_progress_vs_safedriver"]),
        }
        results["models"][label]["aggregate"] = agg
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
