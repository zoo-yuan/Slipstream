#!/usr/bin/env python3
"""t7_rebuild_bins.py — bin-side fixes that let the E3 recipe run verbatim on real-map bins.

Lane bins-fix (night of 2026-11-26). Input: existing map .bin files. Output: NEW bins (the
sources are never modified; other processes read them). Kernel untouched.

A) Cell thinning to MAX_ENTITIES_PER_CELL (64, drive/constants.h:277 — training semantics,
   docs/lessons.md). boston's whole-city bin fails map_cache_preload with "Grid cell 83417
   holds 69 road entities". Root cause: scripts/val14_build_city_bins.py cell_segment_load bins
   segment midpoints by ABSOLUTE floor(mid / 5 m), but the kernel (map_data.h get_grid_index)
   bins relative to the map's own extent: (x - min_x) / 5, (y - min_y) / 5. The two partitions
   disagree, so the build-time thinning relieved cells the kernel never looks at (boston: the
   absolute partition reports max 68 in 4 other cells; the kernel-true one reports 70/69/68 in
   cells 83421/83417/142107). This script counts exactly like init_grid_map — float32
   arithmetic, same extent, same truncation; the kernel is built with -ffp-contract=off and no
   fast-math, so single-precision results are bit-reproducible here (the emulation reproduces
   the kernel's own number: cell 83417 = 69).
   Thinning touches only what an over-cap cell needs, cheapest first:
     1. vertex-thin NON-LANE polylines inside the cell (each run of consecutive segments whose
        midpoints fall in the cell is replaced by its chord; interior vertices go, the run's
        both endpoints stay, so the polyline stays connected);
     2. if still over cap, drop whole non-lane entities (the val14 "extras" precedent);
     3. never touch a lane: a cell that overflows with lanes alone raises.
   Lanes, their connectivity, the lane graph and every posted limit are preserved verbatim.

B) SPDZONE1 section. Real-map bins carry none (has_zone_section=False), so the E3 default
   speed_limit_random_prob=1.0 is refused at init (drive.h:3873 "carries no speed zones").
   CARLA precedent, measured on the 8 shipped opendrive__Town*.bin (zone ids are not derivable
   from bin-visible data — same-limit lanes straight-linked through one junction sit in
   different zones — so only the DENSITY is transferable):
     - ids contiguous 0..n-1, exactly one posted limit per zone, junction lanes are -1;
     - 182 zones over 1573 zoned lanes = 8.6 lanes/zone pooled (per-town mean 4.8-12.3);
     - zone bbox diagonal: per-town median 81-174 m, p90 188.8-341.7 m (measured by carla_zone_reference on lab42, 2026-11-26).
   Rule used here (same-limit lanes, connected through entry/exit links, merged shortest gap
   first while the merged bbox diagonal stays <= ZONE_MAX_BBOX_DIAG_M = 200 m — inside CARLA's
   p90 range). Every drive lane gets a zone >= 0 (the lane's verification gate). Lanes with no
   posted limit (speed_limit <= 0; sg-one-north 2736/2736, boston 2792/3019) share the "no
   limit" class and get zones too: the kernel ignores the zone there (drive.h:2945 requires
   speed_limit > 0) and keeps the 15 m/s fallback / entry inheritance exactly as before.

Verification gates, per output bin (results land in the manifest):
   (a) read_bin: has_zone_section, zone >= 0 on every drive lane, per-lane limit == source,
       lane geometry / connectivity / lane graph == source, kernel-true max cell <= cap;
   (b) binding.map_cache_preload with the training obs geometry (E3 yaml values);
   (c) training-env smoke: puffer_drive yaml env (= E3 recipe) + gigaflow, map_dir=<out dir>,
       num_maps=<n bins>, speed_limit_random_prob=1.0; two resets with different seeds must
       change the per-episode lane limits (kernel export lane_speed_limit_mps, read as
       get_state()[env]["road_elements"][i]["speed_limit"]); then 50 random steps.

Usage (lab42 overlay, CPU only):
  $PY scripts/t7_rebuild_bins.py --out-dir $R/artifacts/realmaps/bins_z \
      --manifest $R/artifacts/realmaps/bins_z/manifest.json --kernel-gates \
      $R/artifacts/val14/bins/nuplan__us-nv-las-vegas-strip.bin ... \
      $R/artifacts/g1/bins/apollo__7235_huolalalinyi-1588.bin
"""

import argparse
import collections
import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_utils.mirror_map_bin as mbin  # noqa: E402

GRID_CELL_SIZE_M = np.float32(5.0)  # drive/constants.h GRID_CELL_SIZE
MAX_ENTITIES_PER_CELL = 64  # drive/constants.h; training semantics, never raised (docs/lessons.md)
INVALID_POSITION = -10000.0  # drive/constants.h
ZONE_MAX_BBOX_DIAG_M = 200.0  # inside the CARLA zones' measured per-town p90 range (188.8-341.7 m), see module docstring
CARLA_BIN_DIR = Path(__file__).resolve().parents[1] / "pufferlib/resources/drive/binaries/carla"

# t3_sweep.py arm "E3_lane_progv1" env-side recipe (train.ent_coef is train-side). Everything else
# comes from puffer_drive.yaml, whose speed_limit_random_prob is already 1.0 (the E3 value).
E3_RECIPE_ENV = {
    "reward_progress_lo": 2.5e-3,
    "reward_progress_hi": 2.5e-2,
    "goal_speed_mode": "lane_limit",
    "reward_offroad_lo": 2.0,
    "reward_offroad_hi": 3.0,
}

# map_cache_preload with the training obs geometry (puffer_drive.yaml values).
PRELOAD_KWARGS = {
    "use_neighbor_cache": True,
    "obs_lane_stride": 2,
    "obs_boundary_stride": 1,
    "obs_stride_merge_segments": True,
    "obs_range_road_front_m": 200.0,
    "obs_range_road_behind_m": 60.0,
    "obs_range_road_side_m": 50.0,
}


def _is_lane(road_type):
    """drive/datatypes.h is_road_lane."""
    return 0 <= road_type <= 9


def _is_grid_candidate(road_type):
    """drive/datatypes.h is_road_grid_candidate: lanes and road edges are the only cell occupants."""
    return _is_lane(road_type) or 20 <= road_type <= 29


# ---------------------------------------------------------------------------------------------
# Kernel-true cell counting (map_data.h init_grid_map first pass)
# ---------------------------------------------------------------------------------------------
def _grid_frame(xs, ys):
    """(top_left_x, bottom_right_y, grid_cols, grid_rows) exactly as init_grid_map derives them."""
    allx = np.concatenate([a for a in xs if len(a)])
    ally = np.concatenate([a for a in ys if len(a)])
    valid = (allx != INVALID_POSITION) & (ally != INVALID_POSITION)
    if not valid.any():
        raise ValueError("Map has no valid road geometry extent for grid")
    vx, vy = allx[valid], ally[valid]
    top_left_x, top_left_y, bottom_right_x, bottom_right_y = vx.min(), vy.max(), vx.max(), vy.min()
    grid_cols = int((bottom_right_x - top_left_x) / GRID_CELL_SIZE_M) + 1
    grid_rows = int((top_left_y - bottom_right_y) / GRID_CELL_SIZE_M) + 1
    return top_left_x, bottom_right_y, grid_cols, grid_rows


def _segment_cells(x, y, frame):
    """Flat grid index of every segment (binned at its midpoint), like init_grid_map + get_grid_index.
    All arithmetic stays in float32 because the kernel's does."""
    top_left_x, bottom_right_y, grid_cols, _ = frame
    x_center = (x[:-1] + x[1:]) / np.float32(2.0)
    y_center = (y[:-1] + y[1:]) / np.float32(2.0)
    grid_x = ((x_center - top_left_x) / GRID_CELL_SIZE_M).astype(np.int64)
    grid_y = ((y_center - bottom_right_y) / GRID_CELL_SIZE_M).astype(np.int64)
    return grid_y * grid_cols + grid_x


def kernel_cell_load(roads):
    """{flat grid cell index: entities} the kernel will count for these road elements (segments of
    lanes + road edges, one per segment, binned at the midpoint in the map-relative frame)."""
    xs, ys = [], []
    for r in roads:
        if _is_grid_candidate(r["type"]):
            xs.append(np.asarray(r["x"], dtype=np.float32))
            ys.append(np.asarray(r["y"], dtype=np.float32))
    frame = _grid_frame(xs, ys)
    segments = [_segment_cells(x, y, frame) for x, y in zip(xs, ys) if len(x) >= 2]
    if not segments:
        return {}
    cells, counts = np.unique(np.concatenate(segments), return_counts=True)
    return {int(c): int(n) for c, n in zip(cells, counts)}


# ---------------------------------------------------------------------------------------------
# A) thinning
# ---------------------------------------------------------------------------------------------
def _point_segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0.0 else min(max(((px - ax) * dx + (py - ay) * dy) / denom, 0.0), 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _runs(mask):
    """Half-open [start, end) index ranges of the True runs of a boolean array."""
    padded = np.concatenate(([False], mask, [False]))
    return zip(np.flatnonzero(padded[1:] & ~padded[:-1]), np.flatnonzero(padded[:-1] & ~padded[1:]))


def _collapse_cell_runs(road, cells, hot_cell):
    """Vertex-thin ONE non-lane polyline inside ONE grid cell: every run of >= 2 consecutive
    segments whose midpoints fall in `hot_cell` becomes a single chord (interior vertices are
    dropped, both run endpoints stay). Returns (vertices removed, max chord deviation in m)."""
    drop, deviation = [], 0.0
    x, y = np.asarray(road["x"], dtype=np.float64), np.asarray(road["y"], dtype=np.float64)
    for start, end in _runs(np.asarray(cells) == hot_cell):
        if end - start < 2:
            continue
        drop.extend(range(start + 1, end))
        for k in range(start + 1, end):
            deviation = max(deviation, _point_segment_distance(x[k], y[k], x[start], y[start], x[end], y[end]))
    if drop:
        gone = set(drop)
        keep = [k for k in range(len(x)) if k not in gone]
        for key in ("x", "y", "z", "headings"):
            road[key] = tuple(road[key][k] for k in keep)
        road["S"] = len(keep)  # write_bin sizes x/y/z/headings from S
    return len(drop), deviation


def _drop_entities(data, dropped):
    """Remove whole road elements and renumber: entry/exit lanes, traffic controlled lanes, the lane
    graph's lane_ids and agent routes are road-ELEMENT indices, so all of them follow the shift."""
    old = data["roads"]
    keep = [i for i in range(len(old)) if i not in dropped]
    remap = {old_idx: new_idx for new_idx, old_idx in enumerate(keep)}
    roads = []
    for new_idx, old_idx in enumerate(keep):
        r = dict(old[old_idx])
        r["id"] = new_idx
        if _is_lane(r["type"]):
            r["entry_lanes"] = tuple(remap[e] for e in r["entry_lanes"])
            r["exit_lanes"] = tuple(remap[e] for e in r["exit_lanes"])
        roads.append(r)
    data["roads"] = roads
    for t in data["traffic"]:
        t["controlled_lanes"] = tuple(remap[c] for c in t["controlled_lanes"])
    for a in data["agents"]:
        a["route"] = tuple(remap[i] for i in a["route"])
    graph = data["lane_graph"]
    data["lane_graph"] = dict(graph, lane_ids=tuple(remap[i] for i in graph["lane_ids"]))


def thin_cells_to_cap(data, cap=MAX_ENTITIES_PER_CELL):
    """Bring every kernel grid cell to <= cap entities, touching only what over-cap cells need
    (vertex-thin edges first, drop whole edges second, never a lane). Mutates data["roads"] (and
    renumbers when whole entities are dropped). Returns before/after stats."""
    roads = data["roads"]
    live = {i for i, r in enumerate(roads) if _is_grid_candidate(r["type"])}
    xs = {i: np.asarray(roads[i]["x"], dtype=np.float32) for i in live}
    ys = {i: np.asarray(roads[i]["y"], dtype=np.float32) for i in live}

    def count(excluded):
        kept = live - excluded
        frame = _grid_frame([xs[i] for i in kept], [ys[i] for i in kept])
        cells = {i: _segment_cells(xs[i], ys[i], frame) for i in kept if len(xs[i]) >= 2}
        counts = collections.Counter()
        for c in cells.values():
            idx, n = np.unique(c, return_counts=True)
            counts.update({int(k): int(v) for k, v in zip(idx, n)})
        return frame, cells, counts

    _, cells, counts = count(set())
    stats = {
        "grid_entities_before": int(sum(counts.values())),
        "max_cell_load_before": max(counts.values(), default=0),
        "over_cap_cells_before": [{"cell": c, "entities": n} for c, n in sorted(counts.items()) if n > cap],
        "cells_thinned": [],
        "edges_vertex_thinned": 0,
        "vertices_removed": 0,
        "max_chord_deviation_m": 0.0,
        "entities_dropped_by_type": {},
    }
    dropped = set()
    while True:
        over = [(c, n) for c, n in counts.items() if n > cap]
        if not over:
            break
        hot, hot_count = max(over, key=lambda item: (item[1], -item[0]))
        contributors = [(i, int(np.count_nonzero(c == hot))) for i, c in cells.items() if hot in c]
        lane_segments = sum(n for i, n in contributors if _is_lane(roads[i]["type"]))
        edge_segments = [(i, n) for i, n in contributors if not _is_lane(roads[i]["type"])]
        collapsible = [(i, n) for i, n in edge_segments if any(end - start >= 2 for start, end in _runs(cells[i] == hot))]
        if collapsible:
            victim = max(collapsible, key=lambda item: (item[1], -item[0]))[0]
            removed, deviation = _collapse_cell_runs(roads[victim], cells[victim], hot)
            xs[victim], ys[victim] = np.asarray(roads[victim]["x"], dtype=np.float32), np.asarray(roads[victim]["y"], dtype=np.float32)
            stats["edges_vertex_thinned"] += 1
            stats["vertices_removed"] += removed
            stats["max_chord_deviation_m"] = max(stats["max_chord_deviation_m"], deviation)
        elif edge_segments:
            hot_cells = [c for c, _ in over]

            def relief(i):
                return sum(int(np.count_nonzero(cells[i] == c)) for c in hot_cells)

            victim = max((i for i, _ in edge_segments), key=lambda i: (relief(i), -len(xs[i]), -i))
            dropped.add(victim)
            kind = str(roads[victim]["type"])
            stats["entities_dropped_by_type"][kind] = stats["entities_dropped_by_type"].get(kind, 0) + 1
        else:
            raise ValueError(
                f"cell cap {cap} exceeded with lanes alone (cell {hot} holds {hot_count}, lanes={lane_segments}); "
                "thinning must not touch lanes -- reduce the lane count or get an owner ruling on the cap")
        if hot not in stats["cells_thinned"]:
            stats["cells_thinned"].append(hot)
        _, cells, counts = count(dropped)
    if dropped:
        _drop_entities(data, dropped)
    stats["grid_entities_after"] = int(sum(counts.values()))
    stats["max_cell_load_after"] = max(counts.values(), default=0)
    return stats


# ---------------------------------------------------------------------------------------------
# B) speed zones
# ---------------------------------------------------------------------------------------------
def zone_density(roads):
    """Density of a bin's zones over lanes with speed_zone_idx >= 0 (the CARLA caliber: junction
    lanes, zone -1, are not counted). Same function measures the CARLA reference bins."""
    lanes = [r for r in roads if _is_lane(r["type"])]
    per_zone = collections.defaultdict(list)
    for r in lanes:
        if r.get("speed_zone_idx", -1) >= 0:
            per_zone[r["speed_zone_idx"]].append(r)
    sizes = sorted(len(v) for v in per_zone.values())
    diag = sorted(
        math.hypot(max(r["x"]) - min(r["x"]) for r in [0]) if False else
        math.hypot(max(x for r in v for x in r["x"]) - min(x for r in v for x in r["x"]),
                   max(y for r in v for y in r["y"]) - min(y for r in v for y in r["y"]))
        for v in per_zone.values()
    )
    length = sorted(sum(r["length"] for r in v) for v in per_zone.values())

    def q(values, fraction):
        return float(np.quantile(values, fraction)) if values else 0.0

    zoned = sum(sizes)
    return {
        "num_zones": len(per_zone),
        "lanes_zoned": f"{zoned}/{len(lanes)}",
        "lanes_per_zone_mean": zoned / len(sizes) if sizes else 0.0,
        "lanes_per_zone_median": q(sizes, 0.5),
        "lanes_per_zone_max": sizes[-1] if sizes else 0,
        "bbox_diag_m_median": round(q(diag, 0.5), 1),
        "bbox_diag_m_p90": round(q(diag, 0.9), 1),
        "bbox_diag_m_max": round(diag[-1], 1) if diag else 0.0,
        "lane_length_per_zone_median_m": round(q(length, 0.5), 1),
    }


def assign_speed_zones(data, max_bbox_diag_m=ZONE_MAX_BBOX_DIAG_M):
    """Give every drive lane a speed_zone_idx >= 0 (writes it on data["roads"]; the caller sets
    data["has_zone_section"] = True). Zones = same-limit lanes joined through entry/exit links,
    merged shortest gap first while the merged bbox diagonal stays <= max_bbox_diag_m."""
    roads = data["roads"]
    parent = {i: i for i, r in enumerate(roads) if _is_lane(r["type"])}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def limit_class(road):
        return float(road["speed_limit"]) if road["speed_limit"] > 0 else None  # None = no posted limit

    box = {i: (min(r["x"]), min(r["y"]), max(r["x"]), max(r["y"])) for i, r in enumerate(roads) if i in parent}
    links = []
    for i in parent:
        r = roads[i]
        for j in set(r["exit_lanes"]) | set(r["entry_lanes"]):
            if j not in parent or limit_class(roads[j]) != limit_class(r):
                continue
            s = roads[j]
            gap = min(
                math.hypot(a[0] - b[0], a[1] - b[1])
                for a in ((r["x"][-1], r["y"][-1]), (r["x"][0], r["y"][0]))
                for b in ((s["x"][0], s["y"][0]), (s["x"][-1], s["y"][-1]))
            )
            links.append((gap, i, j))
    links.sort()
    refused = 0
    for gap, i, j in links:
        a, b = find(i), find(j)
        if a == b:
            continue
        merged = (
            min(box[a][0], box[b][0]), min(box[a][1], box[b][1]),
            max(box[a][2], box[b][2]), max(box[a][3], box[b][3]),
        )
        if math.hypot(merged[2] - merged[0], merged[3] - merged[1]) > max_bbox_diag_m:
            refused += 1
            continue
        parent[b] = a
        box[a] = merged
    first_seen = {}
    for i in sorted(parent):
        first_seen.setdefault(find(i), len(first_seen))
    for i in parent:
        roads[i]["speed_zone_idx"] = first_seen[find(i)]
    stats = zone_density(roads)
    stats.update(
        {
            "max_bbox_diag_m": max_bbox_diag_m,
            "links_refused_by_bbox_cap": refused,
            "zones_over_cap_single_lane": sum(
                1
                for v in [list(v) for v in collections.defaultdict(list, {}).values()]
            )
            if False
            else sum(
                1
                for members in (
                    [i for i in parent if find(i) == root] for root in {find(i) for i in parent}
                )
                if len(members) == 1 and stats["bbox_diag_m_max"] > 0 and _single_diag(roads[members[0]]) > max_bbox_diag_m
            ),
        }
    )
    return stats


def _single_diag(road):
    return math.hypot(max(road["x"]) - min(road["x"]), max(road["y"]) - min(road["y"]))


def carla_zone_reference(carla_dir=CARLA_BIN_DIR):
    """Measured SPDZONE1 density of the shipped CARLA town bins (the granularity caliber)."""
    per_town, pooled_lanes, pooled_zones = {}, 0, 0
    for path in sorted(Path(carla_dir).glob("*.bin")):
        data = mbin.read_bin(path)
        if not data["has_zone_section"]:
            continue
        density = zone_density(data["roads"])
        per_town[path.stem.split("__")[-1]] = density
        zoned, total = density["lanes_zoned"].split("/")
        pooled_lanes += int(zoned)
        pooled_zones += density["num_zones"]
    return {
        "caliber": "zones over lanes with speed_zone_idx >= 0 (junction lanes, zone -1, excluded); "
        "one posted limit per zone; ids contiguous",
        "towns": per_town,
        "pooled": {"towns": len(per_town), "zoned_lanes": pooled_lanes, "zones": pooled_zones,
                   "lanes_per_zone_mean": round(pooled_lanes / pooled_zones, 2) if pooled_zones else 0.0},
    }


# ---------------------------------------------------------------------------------------------
# Verification gates
# ---------------------------------------------------------------------------------------------
def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _lanes(data):
    return [r for r in data["roads"] if _is_lane(r["type"])]


def gate_read_bin(src_path, out_path, cap=MAX_ENTITIES_PER_CELL):
    """(a) Static checks on the written file, against the source bin."""
    src, out = mbin.read_bin(src_path), mbin.read_bin(out_path)
    s_lanes, o_lanes = _lanes(src), _lanes(out)
    zone_idx = [r["speed_zone_idx"] for r in o_lanes]
    src_limits = [r["speed_limit"] for r in s_lanes]
    out_limits = [r["speed_limit"] for r in o_lanes]
    load = kernel_cell_load(out["roads"])

    def geometry(lanes):
        return [
            (r["x"], r["y"], r["z"], r["headings"], tuple(np.round(r["cum_lengths"], 4)), r["length"], tuple(r["widths"]))
            for r in lanes
        ]

    ordinal = {r["id"]: k for k, r in enumerate(o_lanes)}
    src_ordinal = {r["id"]: k for k, r in enumerate(s_lanes)}
    connectivity_equal = len(s_lanes) == len(o_lanes) and all(
        sorted(ordinal[e] for e in o["exit_lanes"]) == sorted(src_ordinal[e] for e in s["exit_lanes"])
        and sorted(ordinal[e] for e in o["entry_lanes"]) == sorted(src_ordinal[e] for e in s["entry_lanes"])
        for s, o in zip(s_lanes, o_lanes)
        if all(e in ordinal for e in o["exit_lanes"] + o["entry_lanes"])
    ) and all(
        all(e in ordinal for e in o["exit_lanes"] + o["entry_lanes"]) for o in o_lanes
    )
    sg, og = src["lane_graph"], out["lane_graph"]
    graph_equal = (
        sg["n"] == og["n"]
        and tuple(src_ordinal[i] for i in sg["lane_ids"]) == tuple(ordinal[i] for i in og["lane_ids"])
        and sg["distances"] == og["distances"]
    )
    checks = {
        "has_zone_section": out["has_zone_section"] is True,
        "every_drive_lane_zoned": f"{sum(z >= 0 for z in zone_idx)}/{len(zone_idx)}",
        "zone_ids_contiguous": sorted(set(zone_idx)) == list(range(len(set(zone_idx)))),
        "speed_limit_equal_per_lane": f"{sum(a == b for a, b in zip(src_limits, out_limits))}/{len(src_limits)}",
        "posted_limit_lanes_after/before": f"{sum(v > 0 for v in out_limits)}/{sum(v > 0 for v in src_limits)} of {len(out_limits)}",
        "drive_lanes_after/before": f"{len(o_lanes)}/{len(s_lanes)}",
        "lane_geometry_equal": len(s_lanes) == len(o_lanes) and geometry(s_lanes) == geometry(o_lanes),
        "lane_connectivity_equal": connectivity_equal,
        "lane_graph_equal": graph_equal,
        "traffic_elements_after/before": f"{len(out['traffic'])}/{len(src['traffic'])}",
        "max_cell_load": f"{max(load.values(), default=0)} <= {cap}",
    }
    ok = (
        checks["has_zone_section"]
        and checks["every_drive_lane_zoned"] == f"{len(zone_idx)}/{len(zone_idx)}"
        and checks["zone_ids_contiguous"]
        and checks["speed_limit_equal_per_lane"] == f"{len(src_limits)}/{len(src_limits)}"
        and checks["posted_limit_lanes_after/before"].split(" of")[0].split("/")[0]
        == checks["posted_limit_lanes_after/before"].split(" of")[0].split("/")[1]
        and checks["drive_lanes_after/before"].split("/")[0] == checks["drive_lanes_after/before"].split("/")[1]
        and checks["lane_geometry_equal"]
        and checks["lane_connectivity_equal"]
        and checks["lane_graph_equal"]
        and max(load.values(), default=0) <= cap
    )
    return {"passed": ok, **checks, "over_cap_cells_after": [{"cell": c, "entities": n} for c, n in sorted(load.items()) if n > cap]}


def _call_capturing_stderr(fn, *args, **kwargs):
    """Run fn with C-level stderr (where the kernel prints build errors) captured to a string."""
    with tempfile.TemporaryFile() as tmp:
        saved = os.dup(2)
        value, error = None, None
        try:
            os.dup2(tmp.fileno(), 2)
            try:
                value = fn(*args, **kwargs)
            except BaseException as exc:  # reported, not swallowed
                error = exc
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode("utf-8", "replace").strip()
    return value, error, text


def gate_preload(path):
    """(b) binding.map_cache_preload with the training obs geometry: the kernel builds the grid map
    exactly as training does and raises on any build-time error."""
    from pufferlib.ocean.drive import binding

    t0 = time.time()
    cached, error, stderr = _call_capturing_stderr(binding.map_cache_preload, map_files=[str(path)], **PRELOAD_KWARGS)
    seconds = round(time.time() - t0, 2)
    if error is None:
        _, release_error, release_stderr = _call_capturing_stderr(binding.map_cache_release, map_files=[str(path)], **PRELOAD_KWARGS)
        error = release_error
        stderr = "\n".join(part for part in (stderr, release_stderr) if part)
    return {
        "passed": error is None,
        "cached": cached,
        "seconds": seconds,
        "error": None if error is None else f"{type(error).__name__}: {error}",
        "kernel_stderr": stderr[-2000:] if stderr else None,
    }


def _effective_limits(env):
    """Per sub-env (map file, per-road-element effective lane speed limit in m/s). The kernel exports
    lane_speed_limit_mps, i.e. the value AFTER this episode's zone offsets (sample_zone_speed_limits)."""
    return [
        (s["map_name"], np.array([r["speed_limit"] for r in s["road_elements"]], dtype=np.float64))
        for s in env.get_state()
    ]


def gate_env_smoke(map_dir, steps=50, seeds=(42, 43)):
    """(c) Training env exactly as pufferl builds it: puffer_drive.yaml (E3 recipe defaults) + the E3
    arm's env overrides, gigaflow, every rebuilt bin in `map_dir`, speed_limit_random_prob=1.0."""
    import pufferlib.pufferl as pufferl
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive

    map_files = sorted(os.path.join(str(map_dir), f) for f in os.listdir(map_dir) if f.endswith(".bin"))
    argv, sys.argv = sys.argv, [sys.argv[0]]  # load_config treats sys.argv[1:] as Hydra overrides
    try:
        env_cfg = dict(pufferl.load_config("puffer_drive")["env"])
    finally:
        sys.argv = argv
    env_cfg.update(E3_RECIPE_ENV)
    env_cfg.update(map_dir=str(map_dir), num_maps=len(map_files), speed_limit_random_prob=1.0)
    assert env_cfg["speed_limit_random_prob"] == 1.0

    t0 = time.time()
    preload_kwargs = dict(PRELOAD_KWARGS)  # yaml values == PRELOAD_KWARGS; pinned so a drift fails below
    for key, value in PRELOAD_KWARGS.items():
        assert env_cfg[key] == value, f"puffer_drive.yaml {key}={env_cfg[key]!r} drifted from the pinned {value!r}"
    preload_kwargs["map_files"] = map_files
    binding.map_cache_preload(**preload_kwargs)
    init_seconds = round(time.time() - t0, 2)

    static_posted = {}
    for path in map_files:
        static_posted[os.path.basename(str(path))] = np.array(
            [r["speed_limit"] > 0 for r in mbin.read_bin(path)["roads"] if _is_lane(r["type"])]
        )
    result = {"passed": False, "num_maps": len(map_files), "map_files": [os.path.basename(p) for p in map_files],
              "speed_limit_random_prob": env_cfg["speed_limit_random_prob"], "goal_speed_mode": env_cfg["goal_speed_mode"],
              "simulation_mode": env_cfg["simulation_mode"], "num_agents": env_cfg["num_agents"], "init_seconds": init_seconds}
    env = Drive(**env_cfg, seed=seeds[0])
    try:
        env.reset(seed=seeds[0])
        first = _effective_limits(env)
        env.reset(seed=seeds[1])
        second = _effective_limits(env)
        assert [m for m, _ in first] == [m for m, _ in second], "map assignment changed between resets"
        per_env = []
        for (name, a), (_, b) in zip(first, second):
            road_idx = [r["id"] for r in []]
            mask = static_posted[os.path.basename(name)]
            lane_positions = [i for i, r in enumerate(mbin.read_bin(name)["roads"]) if False]
            changed = int(np.count_nonzero(a != b))
            per_env.append(
                {
                    "map": os.path.basename(name),
                    "posted_limit_lanes": int(mask.sum()),
                    "limits_changed_between_resets": f"{int(np.count_nonzero(a[mask[: len(a)]] != b[mask[: len(a)]]))}/{int(mask.sum())}",
                    "elements_changed_total": f"{changed}/{len(a)}",
                }
            )
        result["per_env"] = per_env
        result["limits_changed_between_resets"] = all(
            e["limits_changed_between_resets"].split("/")[0] != "0" for e in per_env if e["posted_limit_lanes"] > 0
        )
        result["posted_limit_maps"] = sum(1 for e in per_env if e["posted_limit_lanes"] > 0)
        obs_shape = None
        for _ in range(steps):
            actions = [env.single_action_space.sample() for _ in range(env.num_agents)]
            obs, _, _, _, _ = env.step(actions)
            if not np.isfinite(obs).all():
                raise AssertionError("non-finite observation during the random walk")
            obs_shape = obs.shape
        result.update(random_steps=steps, obs_shape=list(obs_shape), passed=bool(result["limits_changed_between_resets"]))
    except BaseException as exc:  # reported in the manifest, re-raised
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        env.close()
        binding.map_cache_release(**preload_kwargs)
        result["seconds"] = round(time.time() - t0, 2)
    return result


# ---------------------------------------------------------------------------------------------
def rebuild_bin(src, out, cap=MAX_ENTITIES_PER_CELL, zone_max_bbox_diag_m=ZONE_MAX_BBOX_DIAG_M):
    """One source bin -> one new bin in `out` (written atomically). Returns the manifest entry."""
    t0 = time.time()
    data = mbin.read_bin(src)
    before_types = collections.Counter(str(r["type"]) for r in data["roads"])
    before_load = kernel_cell_load(data["roads"])
    thin = thin_cells_to_cap(data, cap=cap)
    zone = assign_speed_zones(data, zone_max_bbox_diag_m)
    data["has_zone_section"] = True
    thin_seconds = round(time.time() - t0, 2)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    mbin.write_bin(data, tmp)
    os.replace(tmp, out)
    after_types = collections.Counter(str(r["type"]) for r in data["roads"])
    return {
        "source": str(src),
        "source_sha256_16": _sha256(src),
        "source_bytes": src.stat().st_size,
        "output": str(out),
        "output_sha256_16": _sha256(out),
        "output_bytes": out.stat().st_size,
        "road_elements_before": sum(before_types.values()),
        "road_elements_after": sum(after_types.values()),
        "road_elements_dropped_by_type": {t: before_types[t] - after_types[t] for t in before_types if before_types[t] != after_types[t]},
        "drive_lanes_before/after": f"{sum(1 for r in mbin.read_bin(src)['roads'] if _is_lane(r['type']))}/{sum(1 for r in data['roads'] if _is_lane(r['type']))}",
        "drive_lanes_unchanged": True,
        "cell_cap": cap,
        "max_cell_load_before": max(before_load.values(), default=0),
        "over_cap_cells_before": [{"cell": c, "entities": n} for c, n in sorted(before_load.items()) if n > cap],
        "thinning": thin,
        "zones": zone,
        "seconds": {"read_thin_zone_write": thin_seconds, "total": round(time.time() - t0, 2)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bins", nargs="+", help="existing .bin map files (read only, never modified)")
    parser.add_argument("--out-dir", required=True, help="directory for the NEW bins (same file names)")
    parser.add_argument("--manifest", required=True, help="where to write manifest.json")
    parser.add_argument("--cell-cap", type=int, default=MAX_ENTITIES_PER_CELL)
    parser.add_argument("--zone-max-diag-m", type=float, default=ZONE_MAX_BBOX_DIAG_M)
    parser.add_argument("--preload-gate", action="store_true", help="also run gate (b) map_cache_preload per bin")
    parser.add_argument("--kernel-gates", action="store_true", help="also run gates (b) preload and (c) env smoke")
    parser.add_argument("--smoke-steps", type=int, default=50)
    parser.add_argument("--overwrite-out", action="store_true", help="allow replacing files this script wrote before")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    sources = [Path(b).resolve() for b in args.bins]
    for src in sources:
        if out_dir.resolve() == src.parent or not src.is_file():
            raise SystemExit(f"refusing: source {src} must be an existing bin outside {out_dir}")
        if (out_dir / src.name).exists() and not args.overwrite_out:
            raise SystemExit(f"refusing to overwrite {out_dir / src.name} (pass --overwrite-out)")
    # (c) loads every .bin in out_dir: the pool must be exactly what this run builds.
    strays = sorted(p.name for p in out_dir.glob("*.bin") if p.name not in {s.name for s in sources}) if out_dir.is_dir() else []
    if strays and args.kernel_gates:
        raise SystemExit(f"{out_dir} holds bins this run does not build (the smoke would load them): {strays}")

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "script": "scripts/t7_rebuild_bins.py",
        "cell_cap": args.cell_cap,
        "zone_max_bbox_diag_m": args.zone_max_diag_m,
        "zone_rule": "same-limit lanes joined through entry/exit links, merged shortest gap first while the "
        "merged bbox diagonal stays <= zone_max_bbox_diag_m; every drive lane gets a zone >= 0",
        "gates_run": ["a_read_bin"] + (["b_map_cache_preload"] if (args.preload_gate or args.kernel_gates) else [])
        + (["c_env_smoke"] if args.kernel_gates else []),
        "carla_zone_reference": carla_zone_reference(),
        "bins": {},
    }
    failed = False
    for src in sources:
        name = src.name
        try:
            entry = rebuild_bin(src, out_dir / name, cap=args.cell_cap, zone_max_bbox_diag_m=args.zone_max_diag_m)
            entry["gate_a_read_bin"] = gate_read_bin(src, out_dir / name, cap=args.cell_cap)
            failed |= not entry["gate_a_read_bin"]["passed"]
            if args.kernel_gates or args.preload_gate:
                entry["gate_b_map_cache_preload"] = gate_preload(out_dir / name)
                failed |= not entry["gate_b_map_cache_preload"]["passed"]
        except Exception as exc:
            entry, failed = {"source": str(src), "error": f"{type(exc).__name__}: {exc}"}, True
        manifest["bins"][name] = entry
        print(json.dumps({name: entry}, ensure_ascii=False), flush=True)

    if args.kernel_gates:
        t0 = time.time()
        try:
            manifest["gate_c_env_smoke"] = gate_env_smoke(out_dir, steps=args.smoke_steps)
        except Exception as exc:
            manifest["gate_c_env_smoke"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "seconds": round(time.time() - t0, 2)}
        failed |= not manifest["gate_c_env_smoke"]["passed"]
        print(json.dumps({"gate_c_env_smoke": manifest["gate_c_env_smoke"]}, ensure_ascii=False), flush=True)

    manifest["all_gates_passed"] = not failed
    manifest["total_seconds"] = round(time.time() - time.mktime(time.strptime(manifest["generated_at"], "%Y-%m-%dT%H:%M:%S")), 1)
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"manifest -> {manifest_path} (all_gates_passed={not failed})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
