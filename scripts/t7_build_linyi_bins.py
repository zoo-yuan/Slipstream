#!/usr/bin/env python3
"""t7_build_linyi_bins.py -- Linyi (7235_huolalalinyi-1588) pure-map bins, one per spatial bag cluster.

Why: the real-map training pool (t3_sweep RM_n3l1) holds ONE Linyi bin -- the 10-bag cluster
AOI+500m (1294 lanes, artifacts/g1/bins). The group's matched bags span ~42.6 x 51 km and the
whole-city lane graph is infeasible (handoff 2026-11-19-g1-gate2.md), so coverage needs several
smaller bins. gigaflow uses a bin for its map only (agents are regenerated procedurally), so each
bin is pure map: lanes + speed limits + lane graph, no scenarios, no agents.

Pipeline:
  1. read the group's matched-bag poses -> constrained agglomeration (complete + exclusive
     partition; every cluster bbox + margin on each side <= --max-side-m);
  2. parse the city map ONCE (g1_apollo_map_to_bin.merge_tiles) and count each cluster's lanes
     with the same AOI predicate; clusters under --min-lanes are abandoned;
  3. per qualifying cluster, most bags first: the existing builder (val14 build_city_bin --
     per-lane speed limit, directed lane graph, >=5 m decimation, cell cap 64), i.e. the
     g1_apollo_map_to_bin.py semantics with margin 300 m instead of 500 m;
  4. validate every bin in its own subprocess (a kernel hard error must not kill the run):
     (a) mirror_map_bin.read_bin: drive lanes (type==2), speed-limit coverage (speed_limit>0);
     (b) binding.map_cache_preload -- the kernel build-time gate; a grid cell holding more than
         MAX_ENTITIES_PER_CELL (64) road segments fails here (the boston blocker);
     (c) training-config smoke: gigaflow env pinned to the bin, num_agents=64,
         speed_limit_random_prob=0, everything else from pufferlib/config/puffer_drive.yaml;
         reset + 50 random-action steps, spawn stats from the kernel's episode log;
  5. manifest.json (+ <bin>.fingerprint.json, <bin>.validate.json).

Existing files are never overwritten: a bin already in --out is reused, a failed gate moves the
bin to <out>/rejected/ so a pool made from the directory cannot pick it up.

Spawn-stat definitions (kernel Log, binding.c my_log / drive.h add_log): every value is divided
by n = agent-episodes, i.e. summed over the active agents of each completed episode.
  spawn_failed           share of logged (active) agents whose spawn_agent returned false at reset:
                         all 30 attempts (MAX_SPAWN_ATTEMPTS) rejected, or goal generation failed
                         (spawn_failed_goal marks the latter kind)
  spawn_reject_offroad   offroad-rejected spawn attempts of the agent's spawn, per logged agent
  spawn_reject_collision collision-rejected spawn attempts, same basis
They are emitted only when an episode ends, so the smoke keeps stepping after the 50 requested
steps until the first episode's log arrives (cap: scenario_length + 2).

Usage (lab42 lane overlay, pure CPU; nohup for the long run):
  CUDA_VISIBLE_DEVICES= $PY scripts/t7_build_linyi_bins.py \
      --map-dir <7235 dir> --bag-pose <map_match/bag_pose.json> --matched <map_match/matched.tsv> \
      --out <repo>/artifacts/realmaps/bins_linyi
  # time one cluster first: ... --max-bins 1     (the bin is reused by the full run)
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.g1_apollo_map_to_bin import lanes_to_elements, merge_tiles  # noqa: E402
from scripts.val14_build_city_bins import build_city_bin  # noqa: E402

DRIVE_LANE_TYPE = 2  # LANE_SURFACE_STREET: the drivable lane type (cosim/nuplan_bridge.py)
BIN_STEM = "apollo__7235_linyi_c{rank:02d}"
# The kernel's map-cache preload exactly as pufferlib.vector runs it on the training driver env
# (drive.py preload_shared_resources fed with the puffer_drive.yaml observation knobs).
PRELOAD_KWARGS = {
    "use_neighbor_cache": True,
    "obs_lane_stride": 2,
    "obs_boundary_stride": 1,
    "obs_stride_merge_segments": True,
    "obs_range_road_front_m": 200.0,
    "obs_range_road_behind_m": 60.0,
    "obs_range_road_side_m": 50.0,
}
SPAWN_LOG_KEYS = (
    "n",
    "spawn_failed",
    "spawn_reject_collision",
    "spawn_reject_offroad",
    "spawn_reject_stop_line",
    "spawn_reject_empty_cell",
    "spawn_failed_goal",
    "episode_length",
    "early_reset_short",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- bag poses + clustering --
def load_group_bags(bag_pose_path, matched_path, map_name):
    """Bags matched to one map, with their pose bboxes, in matched.tsv order.

    Same selection rule as g1_apollo_map_to_bin.aoi_from_bags: rows whose map column is
    map_name and whose pose entry is not an "err" record. A bag listed on several rows is kept
    once (one bag, one cluster). Returns (bags, counts); bags = [{"bag": name,
    "bbox": (xmin, ymin, xmax, ymax)}]."""
    poses = {r["bag"]: r for r in json.loads(Path(bag_pose_path).read_text())}
    with open(matched_path) as f:
        header = f.readline().rstrip("\n").split("\t")
        i_bag, i_map = header.index("bag"), header.index("map")
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    bags, seen = [], set()
    counts = {"matched_rows": 0, "duplicate_rows": 0, "skipped_no_pose": 0, "skipped_pose_err": 0}
    for parts in rows:
        if parts[i_map] != map_name:
            continue
        counts["matched_rows"] += 1
        name = parts[i_bag]
        if name in seen:
            counts["duplicate_rows"] += 1
            continue
        pose = poses.get(name)
        if pose is None:
            counts["skipped_no_pose"] += 1
            continue
        if "err" in pose:
            counts["skipped_pose_err"] += 1
            continue
        seen.add(name)
        bags.append({"bag": name, "bbox": (float(pose["xmin"]), float(pose["ymin"]),
                                           float(pose["xmax"]), float(pose["ymax"]))})
    return bags, counts


def bbox_union(boxes):
    """(min_e, min_n, max_e, max_n) over (xmin, ymin, xmax, ymax) boxes."""
    boxes = np.asarray(list(boxes), dtype=np.float64).reshape(-1, 4)
    return (float(boxes[:, 0].min()), float(boxes[:, 1].min()),
            float(boxes[:, 2].max()), float(boxes[:, 3].max()))


def cluster_bags(boxes, margin_m, max_side_m):
    """Constrained agglomeration of bag bboxes into clusters.

    Every bag starts alone; repeatedly merge the two clusters with the smallest bbox gap whose
    merged bbox still fits max_side_m - 2 * margin_m per side, so each cluster's AOI (bbox +
    margin) is at most max_side_m per side. The result is a complete, exclusive partition: a
    list of sorted bag-index lists ordered by first member. Deterministic (equal gaps -> the
    lowest pair). A bag whose own bbox exceeds the cap fits no compliant cluster -> ValueError.
    """
    max_extent = float(max_side_m) - 2.0 * float(margin_m)
    if not max_extent > 0:
        raise ValueError(f"max_side_m must leave room for two margins: {max_side_m} <= 2 x {margin_m}")
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(b).all():
        raise ValueError("bag bboxes must be finite (xmin, ymin, xmax, ymax)")
    too_wide = (b[:, 2] - b[:, 0] > max_extent) | (b[:, 3] - b[:, 1] > max_extent)
    if too_wide.any():
        raise ValueError(
            f"{int(too_wide.sum())} bag bbox(es) exceed the per-cluster extent {max_extent} m "
            f"(bag index {int(np.flatnonzero(too_wide)[0])}); no compliant cluster can hold them")
    members = [[i] for i in range(len(b))]
    while len(b) > 1:
        lo = np.minimum(b[:, None, :2], b[None, :, :2])  # merged bbox min_e/min_n, per pair
        hi = np.maximum(b[:, None, 2:], b[None, :, 2:])  # merged bbox max_e/max_n, per pair
        fits = np.all(hi - lo <= max_extent, axis=2)
        gap_x = np.maximum(b[:, None, 0] - b[None, :, 2], b[None, :, 0] - b[:, None, 2])
        gap_y = np.maximum(b[:, None, 1] - b[None, :, 3], b[None, :, 1] - b[:, None, 3])
        pair = np.triu(np.ones((len(b), len(b)), dtype=bool), 1)
        cost = np.where(fits & pair, np.maximum(np.maximum(gap_x, gap_y), 0.0), np.inf)
        if not np.isfinite(cost).any():
            break
        a, c = divmod(int(np.argmin(cost)), len(b))
        b[a] = (lo[a, c, 0], lo[a, c, 1], hi[a, c, 0], hi[a, c, 1])  # lo/hi: (n, n, 2) = (e, n)
        members[a] = sorted(members[a] + members[c])
        b = np.delete(b, c, axis=0)
        members.pop(c)
    return members


# ----------------------------------------------------------------------- map lanes --
def lane_point_index(lanes):
    """Flatten every lane's polyline once -- (points (P, 2), lane_of_point (P,), lane_ids) --
    so the per-cluster AOI filter below is one vectorized pass instead of a Python loop
    over ~388k lanes."""
    lane_ids = list(lanes.keys())
    points = np.concatenate([np.asarray(lanes[lid]["xy"], dtype=np.float64).reshape(-1, 2) for lid in lane_ids])
    owner = np.concatenate([np.full(len(lanes[lid]["xy"]), i, dtype=np.int64) for i, lid in enumerate(lane_ids)])
    return points, owner, lane_ids


def lanes_in_aoi(point_index, aoi, margin_m):
    """Lane ids with ANY vertex inside the AOI bbox expanded by margin_m, in map order.

    This is the predicate of g1_apollo_map_to_bin.merge_tiles (the bins' lane set definition);
    pinned against it on a protobuf tile by tests/unit_tests/test_t7_build_linyi_bins.py.
    """
    points, owner, lane_ids = point_index
    min_e, min_n, max_e, max_n = aoi
    inside = ((points[:, 0] >= min_e - margin_m) & (points[:, 0] <= max_e + margin_m)
              & (points[:, 1] >= min_n - margin_m) & (points[:, 1] <= max_n + margin_m))
    hits = np.bincount(owner[inside], minlength=len(lane_ids))
    return [lane_ids[i] for i in np.flatnonzero(hits)]


def evaluate_clusters(bags, clusters, point_index, margin_m):
    """One record per cluster: bags, bbox (= AOI) and its drive-lane count inside AOI+margin."""
    records = []
    for cluster, members in enumerate(clusters):
        bbox = bbox_union(bags[i]["bbox"] for i in members)
        records.append({
            "cluster": cluster,
            "n_bags": len(members),
            "bags": [bags[i]["bag"] for i in members],
            "bag_bbox": list(bbox),
            "drive_lanes": len(lanes_in_aoi(point_index, bbox, margin_m)),
        })
    return records


def select_clusters(records, min_lanes, max_bins):
    """Split evaluated clusters into (selected, abandoned, deferred).

    Qualifying clusters (>= min_lanes) are ranked by bag count, then lane count, then position
    (rank 1 first); the first max_bins are selected, the rest deferred. Clusters under
    min_lanes are abandoned with that reason. Every input record lands in exactly one list.
    """
    qualifying = sorted(
        (r for r in records if r["drive_lanes"] >= min_lanes),
        key=lambda r: (-r["n_bags"], -r["drive_lanes"], r["bag_bbox"][0], r["bag_bbox"][1], r["cluster"]),
    )
    selected = [dict(r, rank=rank) for rank, r in enumerate(qualifying[:max_bins], start=1)]
    deferred = [
        dict(r, rank=rank, reason=f"qualifying, but beyond --max-bins {max_bins} (rank {rank})")
        for rank, r in enumerate(qualifying[max_bins:], start=max_bins + 1)
    ]
    abandoned = [
        dict(r, reason=f"drive lanes in AOI {r['drive_lanes']} < min_lanes {min_lanes}")
        for r in records if r["drive_lanes"] < min_lanes
    ]
    return selected, abandoned, deferred


def build_cluster_bin(lanes, point_index, record, out_path, margin_m, map_name, code_ref):
    """One pure-map bin over the cluster's AOI with the G1 builder semantics
    (g1_apollo_map_to_bin.py): val14 build_city_bin -- per-lane speed limit, directed lane
    graph, >=5 m decimation, cell cap 64. Writes <stem>.fingerprint.json next to the bin
    (it carries the origin translation, which the bin deliberately does not store)."""
    aoi = tuple(record["bag_bbox"])
    cluster_lanes = {lid: lanes[lid] for lid in lanes_in_aoi(point_index, aoi, margin_m)}
    elements = lanes_to_elements(cluster_lanes)
    origin = np.concatenate([lane["xy"] for lane in cluster_lanes.values()]).mean(axis=0)
    t0 = time.time()
    info = build_city_bin(elements, [], out_path, scenario_id=out_path.stem, origin=origin,
                          decimate=True, cell_cap=64)
    limits = {}
    for lane in cluster_lanes.values():
        key = str(round(lane["speed_limit"], 2)) if lane["speed_limit"] else "None"
        limits[key] = limits.get(key, 0) + 1
    fingerprint = {
        "map": map_name,
        "bin": out_path.name,
        "bin_bytes": out_path.stat().st_size,
        "cluster": record["cluster"],
        "rank": record["rank"],
        "n_bags": record["n_bags"],
        "bags": record["bags"],
        "aoi": {"min_e": aoi[0], "min_n": aoi[1], "max_e": aoi[2], "max_n": aoi[3],
                "margin_m": margin_m,
                "side_m": [aoi[2] - aoi[0] + 2 * margin_m, aoi[3] - aoi[1] + 2 * margin_m]},
        "origin_utm50n_xy": [float(origin[0]), float(origin[1])],
        "origin_stored": False,
        "origin_sidecar": "fingerprint (this file)",
        "num_roads": info["num_roads"],
        "num_lanes": info["num_lanes"],
        "num_traffic": info["num_traffic"],
        "lanes_no_exit": sum(1 for e in elements if not e["exits"]),
        "speed_limit_histogram": dict(sorted(limits.items())),
        "built_by": "scripts/t7_build_linyi_bins.py -> val14_build_city_bins.build_city_bin(decimate=True, cell_cap=64)",
        "code": code_ref,
        "build_seconds": round(time.time() - t0, 1),
    }
    out_path.with_suffix(".fingerprint.json").write_text(json.dumps(fingerprint, indent=1))
    return fingerprint


# ----------------------------------------------------------------- validation gates --
def check_read_bin(bin_path, min_lanes):
    """Gate (a): mirror_map_bin.read_bin -- drive lanes (type==2) and the share with a
    positive speed limit. Fails when the file does not parse or has fewer than min_lanes."""
    import data_utils.mirror_map_bin as mbin

    try:
        parsed = mbin.read_bin(Path(bin_path))
        drive = [r for r in parsed["roads"] if r["type"] == DRIVE_LANE_TYPE]
        covered = sum(1 for r in drive if r["speed_limit"] > 0)
        distances = np.asarray(parsed["lane_graph"]["distances"], dtype=np.float32)
    except Exception as exc:  # a malformed bin must be a verdict, not a crash
        return {"ok": False, "reasons": [f"{type(exc).__name__}: {exc}"]}
    reasons = []
    if len(drive) < min_lanes:
        reasons.append(f"drive lanes {len(drive)} < min_lanes {min_lanes}")
    if not drive:
        reasons.append("no drive lane (type==2) in the bin")
    if parsed["lane_graph"]["n"] != len(drive):
        reasons.append(f"lane graph n={parsed['lane_graph']['n']} != drive lanes {len(drive)}")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "drive_lanes": len(drive),
        "other_roads": len(parsed["roads"]) - len(drive),
        "speed_limit_covered": covered,
        "speed_limit_coverage": covered / len(drive) if drive else None,
        "lane_graph_n": parsed["lane_graph"]["n"],
        "finite_pair_fraction": float(np.isfinite(distances).mean()) if distances.size else None,
    }


def check_preload(bin_path):
    """Gate (b): binding.map_cache_preload with the training observation knobs. The kernel
    builds the map grid here and refuses a cell with more than MAX_ENTITIES_PER_CELL road
    segments (the kernel prints the reason to stderr; RuntimeError here)."""
    from pufferlib.ocean.drive import binding

    try:
        cached = binding.map_cache_preload(map_files=[str(bin_path)], **PRELOAD_KWARGS)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "cached": int(cached)}


def release_map_cache(bin_path):
    """Drop the kernel's cache entry a passed gate (b) holds; in a long-lived process each
    entry pins the map's n x n lane graph. Returns an error string or None."""
    from pufferlib.ocean.drive import binding

    try:
        binding.map_cache_release(map_files=[str(bin_path)], **PRELOAD_KWARGS)
    except Exception as exc:  # cache hygiene only: never turns a verdict into a crash
        return f"{type(exc).__name__}: {exc}"
    return None


@functools.lru_cache(maxsize=None)
def _training_env_defaults():
    """The env section of pufferlib/config/puffer_drive.yaml as the trainer loads it
    (pufferlib.pufferl.load_config, the t2_hazsmoke/t3_sweep path). load_config reads
    sys.argv as Hydra overrides, so argv is cleared around the call and restored."""
    import pufferlib.pufferl as pufferl

    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        return dict(pufferl.load_config("puffer_drive")["env"])
    finally:
        sys.argv = argv


def training_env_defaults():
    return copy.deepcopy(_training_env_defaults())


def env_smoke(bin_path, num_agents, steps, seed):
    """Gate (c): training-config smoke on the bin.

    Drive(**yaml env defaults) with exactly four overrides: the map pinned to this bin,
    num_maps=1, num_agents, speed_limit_random_prob=0 (zone-less real-map bins reject the
    yaml's 1.0 at init). Same driver-env sequence as pufferlib.vector (preload_shared_resources,
    then reset), then random actions from the action space. The kernel reports spawn stats
    only when an episode ends, so after the requested `steps` the rollout continues until the
    first episode log arrives (cap scenario_length + 2).
    """
    from pufferlib.ocean.drive.drive import Drive

    overrides = {"map_dir": str(bin_path), "num_maps": 1, "num_agents": num_agents,
                 "speed_limit_random_prob": 0.0}
    env_cfg = training_env_defaults()
    env_cfg.update(overrides)
    result = {"ok": False, "env_overrides": overrides, "steps_requested": steps, "seed": seed}
    env = None
    try:
        env = Drive(**env_cfg)
        env.preload_shared_resources()
        env.single_action_space.seed(seed)
        env.reset(seed=seed)
        result.update(num_envs=int(env.num_envs), num_agents_env=int(env.num_agents),
                      num_obs=int(env.observations.shape[1]),
                      scenario_length=int(env_cfg["scenario_length"]), dt=float(env_cfg["dt"]))
        cap = int(env_cfg["scenario_length"]) + 2
        first_episode, logs = None, []
        obs_finite = reward_finite = True
        terminals = truncations = 0
        for step in range(1, cap + 1):
            actions = np.asarray([env.single_action_space.sample() for _ in range(env.num_agents)],
                                 dtype=env.actions.dtype)
            obs, rewards, term, trunc, info = env.step(actions)
            obs_finite = obs_finite and bool(np.isfinite(obs).all())
            reward_finite = reward_finite and bool(np.isfinite(rewards).all())
            terminals += int(np.sum(term))
            truncations += int(np.sum(trunc))
            episode_logs = [entry for entry in info if isinstance(entry, dict) and "spawn_reject_offroad" in entry]
            logs.extend(episode_logs)
            if first_episode is None and logs:
                first_episode = {k: float(logs[0][k]) for k in SPAWN_LOG_KEYS}
                result["steps_to_first_episode_log"] = step
            if step >= steps and first_episode is not None:
                break
        result.update(
            steps_run=step, obs_finite=obs_finite, reward_finite=reward_finite,
            terminals=terminals, truncations=truncations,
            episode_logs=len(logs), first_episode=first_episode,
        )
        reasons = []
        if not obs_finite:
            reasons.append("non-finite observations")
        if not reward_finite:
            reasons.append("non-finite rewards")
        if first_episode is None:
            reasons.append(f"no episode ended within {cap} steps: spawn stats not reported by the kernel")
        elif first_episode["spawn_failed"] >= 1.0:
            reasons.append("no agent could spawn at reset (spawn_failed == 1.0): the bin cannot host training")
        result["reasons"] = reasons
        result["ok"] = not reasons
    except Exception as exc:
        result.update(ok=False, reasons=[f"{type(exc).__name__}: {exc}"])
    finally:
        if env is not None:
            env.close()
    return result


def validate_bin(bin_path, min_lanes, num_agents, steps, seed):
    """All three gates for one bin. Gate (c) is skipped when (b) fails: the env loads the
    same map through the same loader and cannot succeed where the kernel refused it."""
    bin_path = Path(bin_path)
    checks = {"read_bin": check_read_bin(bin_path, min_lanes), "preload": check_preload(bin_path)}
    try:
        if checks["preload"]["ok"]:
            checks["smoke"] = env_smoke(bin_path, num_agents, steps, seed)
        else:
            checks["smoke"] = {"ok": False, "status": "skipped",
                               "reason": "map did not pass the preload gate"}
    finally:
        if checks["preload"]["ok"]:
            release_error = release_map_cache(bin_path)
            if release_error:
                checks["preload"]["release_error"] = release_error
    return {
        "bin": bin_path.name,
        "bin_bytes": bin_path.stat().st_size if bin_path.exists() else None,
        "min_lanes": min_lanes,
        "num_agents": num_agents,
        "steps": steps,
        "seed": seed,
        "checks": checks,
        "passed": all(check["ok"] for check in checks.values()),
    }


def run_validate_one(args):
    """Subprocess entry: validate one bin, write the verdict JSON. Exit status is 0 whenever the
    verdict was written (the verdict itself carries pass/fail); nonzero only on a crash."""
    result = validate_bin(args.validate_one, args.min_lanes, args.num_agents, args.smoke_steps, args.smoke_seed)
    Path(args.result).write_text(json.dumps(result, indent=1))
    log(f"[validate-one] {Path(args.validate_one).name}: passed={result['passed']}")
    return 0


def spawn_stats_row(log_row):
    return {k: float(log_row[k]) for k in SPAWN_LOG_KEYS}


# ------------------------------------------------------------------- orchestration --
def code_ref():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                             cwd=Path(__file__).resolve().parents[1]).stdout.strip()
        return {"script": Path(__file__).name, "git_sha": sha}
    except (subprocess.CalledProcessError, OSError):
        return {"script": Path(__file__).name, "git_sha": "unknown (not a git checkout)"}


def validate_in_subprocess(bin_path, result_path, args):
    """Run --validate-one in a fresh interpreter. A kernel hard error (abort, timeout) then
    costs one bin's verdict instead of the whole run; the kernel prints its reasons to
    stderr, so those lines are kept with the verdict."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--validate-one", str(bin_path),
           "--result", str(result_path), "--min-lanes", str(args.min_lanes),
           "--num-agents", str(args.num_agents), "--smoke-steps", str(args.smoke_steps),
           "--smoke-seed", str(args.smoke_seed)]
    # Mapping (not **kwargs): the lane overlay already exports CUDA_VISIBLE_DEVICES, and
    # dict(**os.environ, CUDA_VISIBLE_DEVICES="") raises TypeError on a duplicate key.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=args.validate_timeout_s, env=env)
        output, rc = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        output, rc = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "timeout"
    kernel_errors = [line for line in output.splitlines() if "[ERROR]" in line]
    if Path(result_path).exists():
        result = json.loads(Path(result_path).read_text())
    else:
        result = {"passed": False, "checks": {}, "error": f"validator exited without a verdict (rc={rc})"}
    result["validator"] = {"rc": rc, "seconds": round(time.time() - t0, 1), "kernel_errors": kernel_errors,
                           "output_tail": output.splitlines()[-25:]}
    Path(result_path).write_text(json.dumps(result, indent=1))
    return result


def cluster_entry(record, margin_m):
    bbox = record["bag_bbox"]
    return {
        "cluster": record["cluster"], "rank": record.get("rank"), "n_bags": record["n_bags"],
        "bags": record["bags"],
        "aoi": {"min_e": bbox[0], "min_n": bbox[1], "max_e": bbox[2], "max_n": bbox[3], "margin_m": margin_m,
                "side_m": [bbox[2] - bbox[0] + 2 * margin_m, bbox[3] - bbox[1] + 2 * margin_m]},
        "drive_lanes": record["drive_lanes"],
        "reason": record.get("reason"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-dir", help="Apollo map dir (sim_map.bin preferred, tiles fallback)")
    ap.add_argument("--bag-pose", help="map_match/bag_pose.json")
    ap.add_argument("--matched", help="map_match/matched.tsv")
    ap.add_argument("--map", default="7235_huolalalinyi-1588")
    ap.add_argument("--out", help="output dir (bins, fingerprints, validate jsons, manifest.json)")
    ap.add_argument("--margin", type=float, default=300.0, help="AOI margin around the cluster bbox (m)")
    ap.add_argument("--max-side", type=float, default=1200.0, help="max AOI side incl. both margins (m)")
    ap.add_argument("--min-lanes", type=int, default=800, help="clusters under this AOI lane count are abandoned")
    ap.add_argument("--max-bins", type=int, default=10, help="clusters to build, most bags first")
    ap.add_argument("--budget-s", type=float, default=1500.0,
                    help="stop launching new builds once this many seconds elapsed since start")
    ap.add_argument("--num-agents", type=int, default=64, help="smoke num_agents")
    ap.add_argument("--smoke-steps", type=int, default=50, help="smoke random-action steps")
    ap.add_argument("--smoke-seed", type=int, default=0)
    ap.add_argument("--validate-timeout-s", type=float, default=900.0)
    ap.add_argument("--revalidate", action="store_true",
                    help="do not reuse a passed <bin>.validate.json; run all gates again")
    ap.add_argument("--validate-one", metavar="BIN", help=argparse.SUPPRESS)
    ap.add_argument("--result", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.validate_one:
        if not args.result:
            ap.error("--validate-one needs --result")
        return run_validate_one(args)
    for required in ("map_dir", "bag_pose", "matched", "out"):
        if not getattr(args, required):
            ap.error(f"--{required.replace('_', '-')} is required")
    return build_all(args)


def build_all(args):
    t_start = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"bags -> clustering (margin {args.margin} m, max side {args.max_side} m)")
    bags, counts = load_group_bags(args.bag_pose, args.matched, args.map)
    if not bags:
        raise SystemExit(f"no matched bags with poses for {args.map}")
    clusters = cluster_bags([b["bbox"] for b in bags], args.margin, args.max_side)
    sizes = sorted((len(c) for c in clusters), reverse=True)
    log(f"[cluster] {len(bags)} bags -> {len(clusters)} clusters; sizes {sizes}")

    log(f"[map] parsing {args.map_dir}")
    t0 = time.time()
    lanes, map_stats = merge_tiles(args.map_dir, args.margin, aoi=None)
    point_index = lane_point_index(lanes)
    map_seconds = time.time() - t0
    log(f"[map] {len(lanes)} lanes in {map_seconds:.0f}s ({map_stats.get('source', 'tiles')})")

    records = evaluate_clusters(bags, clusters, point_index, args.margin)
    selected, abandoned, deferred = select_clusters(records, args.min_lanes, args.max_bins)
    log(f"[select] qualifying {len(selected) + len(deferred)} / abandoned {len(abandoned)} / "
        f"selected {len(selected)} (max {args.max_bins})")
    manifest = {
        "schema": "t7_linyi_bins/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "code": code_ref(),
        "inputs": {"map": args.map, "map_dir": str(args.map_dir), "bag_pose": str(args.bag_pose),
                   "matched": str(args.matched), "n_bags": len(bags), "bag_counts": counts},
        "params": {"margin_m": args.margin, "max_side_m": args.max_side, "min_lanes": args.min_lanes,
                   "max_bins": args.max_bins, "budget_s": args.budget_s, "num_agents": args.num_agents,
                   "smoke_steps": args.smoke_steps, "smoke_seed": args.smoke_seed},
        "clustering": {"n_clusters": len(clusters), "cluster_sizes_desc": sizes,
                       "method": "constrained agglomeration: merge the closest bbox pair while the merged bbox + 2*margin fits max_side per side"},
        "map": {"lanes_total": len(lanes), "parse_seconds": round(map_seconds, 1),
                "source": map_stats.get("source", "tiles")},
        "bins": [],
        "abandoned": [cluster_entry(r, args.margin) for r in abandoned],
        "deferred": [cluster_entry(r, args.margin) for r in deferred],
        "definitions": {
            "drive_lanes": "roads with type==2 (LANE_SURFACE_STREET) read back by mirror_map_bin.read_bin",
            "speed_limit_coverage": "drive lanes with speed_limit > 0 / drive lanes",
            "preload": "binding.map_cache_preload with the training obs knobs; the kernel build-time gate "
                       "(MAX_ENTITIES_PER_CELL 64)",
            "spawn_stats": "kernel episode log summed over the env's active agents at log time, divided by n = that "
                           "active-agent count (num_agents agents requested; the rest is not accounted for here): "
                           "spawn_failed = share of logged agents whose spawn returned false at reset (30 attempts "
                           "rejected, or goal generation failed -- see spawn_failed_goal); spawn_reject_offroad / "
                           "spawn_reject_collision = rejected spawn attempts of that kind per logged agent. "
                           "first_episode = the FIRST log emission of the smoke's rollout (64 agents, random actions), "
                           "a snapshot that is not comparable with a training aggregate",
            "reference_spawn_reject_offroad": 0.475,
            "reference_note": "existing Linyi bin (g1/bins) at mixed-pool training epoch 2, a training aggregate "
                             "over 16 envs x 256 agents -- same kernel metric, not the same protocol as this smoke",
        },
        "notes": [
            "bins are pure map: no agents, no scenarios (gigaflow regenerates agents procedurally)",
            "only new files are written; a bin already in --out is reused, a failed gate moves it to rejected/",
        ],
    }
    manifest_path = out_dir / "manifest.json"

    def flush():
        manifest["elapsed_seconds"] = round(time.time() - t_start, 1)
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

    flush()
    for record in selected:
        entry = cluster_entry(record, args.margin)
        entry["name"] = BIN_STEM.format(rank=record["rank"])
        out_path = out_dir / f"{entry['name']}.bin"
        result_path = out_path.with_suffix(".validate.json")
        fingerprint_path = out_path.with_suffix(".fingerprint.json")
        if time.time() - t_start >= args.budget_s:
            entry["status"] = "deferred"
            entry["reason"] = f"budget {args.budget_s:.0f}s exhausted before its build started"
            manifest["deferred"].append(entry)
            log(f"[skip] {entry['name']}: {entry['reason']}")
            flush()
            continue
        try:
            if out_path.exists():
                prior = json.loads(fingerprint_path.read_text())
                if prior.get("bags") != record["bags"]:
                    raise SystemExit(
                        f"{out_path} exists but was built for other bags; refusing to overwrite or reuse")
                entry["status"] = "reused"
                entry.update(bin_bytes=prior["bin_bytes"], build_seconds=prior["build_seconds"],
                             origin_utm50n_xy=prior["origin_utm50n_xy"],
                             lanes_no_exit=prior["lanes_no_exit"])  # the manifest must carry them too
            else:
                log(f"[build] {entry['name']}: {entry['n_bags']} bags, AOI side "
                    f"{entry['aoi']['side_m'][0]:.0f}x{entry['aoi']['side_m'][1]:.0f} m, "
                    f"{entry['drive_lanes']} lanes")
                fingerprint = build_cluster_bin(lanes, point_index, record, out_path, args.margin,
                                                 args.map, manifest["code"])
                entry.update(status="built", bin_bytes=fingerprint["bin_bytes"],
                             build_seconds=fingerprint["build_seconds"],
                             origin_utm50n_xy=fingerprint["origin_utm50n_xy"],
                             lanes_no_exit=fingerprint["lanes_no_exit"])
                log(f"[build] {entry['name']}: {fingerprint['num_lanes']} lanes, "
                    f"{fingerprint['bin_bytes'] / 1e6:.1f} MB in {fingerprint['build_seconds']}s")
            reused = False
            if out_path.exists() and result_path.exists() and not args.revalidate:
                prior = json.loads(result_path.read_text())
                reused = prior.get("passed") is True and prior.get("bin_bytes") == out_path.stat().st_size
            if reused:
                validation = prior
                log(f"[validate] {entry['name']}: reused {result_path.name}")
            else:
                validation = validate_in_subprocess(out_path, result_path, args)
                ok = validation.get("passed")
                log(f"[validate] {entry['name']}: passed={ok} "
                    f"(read_bin={validation['checks'].get('read_bin', {}).get('ok')} "
                    f"preload={validation['checks'].get('preload', {}).get('ok')} "
                    f"smoke={validation['checks'].get('smoke', {}).get('ok')}) "
                    f"{validation.get('validator', {}).get('seconds', '?')}s")
            entry["validation"] = validation
            entry["passed"] = bool(validation.get("passed"))
            if not entry["passed"]:
                rejected_dir = out_dir / "rejected"
                rejected_dir.mkdir(exist_ok=True)
                out_path.rename(rejected_dir / out_path.name)
                entry["status"] = "rejected"
                entry["bin"] = f"rejected/{out_path.name}"
                entry["reason"] = "failed a validation gate: " + "; ".join(
                    r for check in validation["checks"].values() for r in check.get("reasons", [])[:1]
                ) + "; ".join(validation["checks"].get("preload", {}).get("error", "").splitlines()[:1])
                manifest["abandoned"].append(entry)
                log(f"[reject] {entry['name']}: moved to rejected/")
            else:
                entry["bin"] = out_path.name
                manifest["bins"].append(entry)
                if validation["checks"]["smoke"].get("first_episode"):
                    s = validation["checks"]["smoke"]["first_episode"]
                    log(f"[smoke] {entry['name']}: spawn_failed={s['spawn_failed']:.3f} "
                        f"offroad={s['spawn_reject_offroad']:.3f} collision={s['spawn_reject_collision']:.3f} "
                        f"(n={s['n']:.0f} agent-episodes)")
        except Exception as exc:
            entry["status"] = "build_failed"
            entry["reason"] = f"{type(exc).__name__}: {exc}"
            manifest["abandoned"].append(entry)
            log(f"[fail] {entry['name']}: {entry['reason']}")
        flush()
    flush()
    passed = sum(1 for b in manifest["bins"] if b.get("passed"))
    log(f"[done] {passed} bins passed, {len(manifest['abandoned'])} abandoned, "
        f"{len(manifest['deferred'])} deferred, {time.time() - t_start:.0f}s -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
