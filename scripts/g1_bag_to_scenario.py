#!/usr/bin/env python3
"""g1_bag_to_scenario.py -- Apollo bag -> PufferDrive replay scenario bin
(G1 gate-2, route r1; B1/B3 adopted).

Per bag (route r1 §3): localization pose stream (100 Hz -> 0.1 s grid) is the ego
(safe-driver) log_trajectory; PerceptionObstacles -> background agents by id
association = nearest neighbour <=2 m under constant-velocity gating + >=3 frames
(cross-traffic flicker merges/tracks correctly); ego route (B1) = localization
map-match to the AOI lane graph (per-sample nearest lane, consecutive duplicates
collapsed) -> road element indices + route_gt_len + gt_goal = endpoint in the bin
ENU frame (origin = city-bin fingerprint UTM50N translation, B3: gate-2 overlap
measured AFTER transform). Four gates: (1) four-channel presence 25/2.5/2.5/25 Hz
dual thresholds, (2) >=80% localization steps inside the map AOI, (3) >=1 object
trackable >=15 s, (4) bin written + read back.

Usage (lab42, apollo-audit venv):
  python3 scripts/g1_bag_to_scenario.py --bins artifacts/g1/bins \
      --matched <matched.tsv> --bag-dir <normal_cases> --bags n1.bag,n2.bag \
      --out artifacts/g1/scenarios
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.g1_apollo_map import iter_fields, WT_VARINT, WT_F64, WT_LEN  # noqa: E402
from scripts.val14_build_city_bins import build_lane_graph, decimate_polyline  # noqa: E402

from pufferlib.ocean.cosim import nuplan_bridge as nb
from pufferlib.ocean.cosim.nuplan_bridge import LANE_SURFACE_STREET

VEHICLE_TYPE = 1  # kernel agent type VEHICLE (pufferlib/ocean/drive/constants.h:27 UNKNOWN 0 / VEHICLE 1 / PEDESTRIAN 2 / CYCLIST 3;
               # same ids as pufferlib/ocean/cosim/nuplan_bridge._NUPLAN_AGENT_TYPE). Was 0 = UNKNOWN until 2026-11-27:
               # every Apollo vehicle and the ego were typed UNKNOWN in all G1 scenario bins (verifier finding).
# Apollo PerceptionObstacle.type -> kernel agent type (VEHICLE 1, PEDESTRIAN 2, CYCLIST 3; constants.h:26-30).
# Static kinds (UNKNOWN_UNMOVABLE / TRAFFICCONE / others) go to bin OBJECTS as MISC_UNKNOWN statics, not replayed agents.
APOLLO_TYPE_TO_AGENT = {5: VEHICLE_TYPE, 3: 2, 4: 3, 0: VEHICLE_TYPE, 1: VEHICLE_TYPE}  # Apollo obstacle type -> kernel agent type
APOLLO_TYPE_STATIC = {2, 6}  # UNKNOWN_UNMOVABLE, TRAFFICCONE; anything unmapped also static  # drive/datatypes.h agent type VEHICLE
LANE_SPEED_LIMIT_MISSING = -1.0
FALLBACK_LANE_WIDTH_M = 3.7
STEP_S = 0.1
GAP_FILL_STEPS = 3  # <=0.3 s holes interpolate (valid=1); longer holes -> valid=0


# ---------------------------------------------------------------------------
# stream decoding (record payloads -> plain dicts; pure, testable)
# ---------------------------------------------------------------------------
def decode_pose(payload: bytes) -> dict:
    """apollo.localization.LocalizationEstimate -> {t_s, x, y, heading, vx, vy}."""
    t_s = None
    x = y = heading = vx = vy = None
    for fn, wt, v in iter_fields(payload):
        if fn == 2 and wt == WT_LEN:  # pose
            for f2, w2, v2 in iter_fields(v):
                if f2 == 1 and w2 == WT_LEN:  # position
                    for f3, w3, v3 in iter_fields(v2):
                        if f3 == 1 and w3 == WT_F64:
                            x = v3
                        elif f3 == 2 and w3 == WT_F64:
                            y = v3
                elif f2 == 3 and w2 == WT_LEN:  # velocity
                    for f3, w3, v3 in iter_fields(v2):
                        if f3 == 1 and w3 == WT_F64:
                            vx = v3
                        elif f3 == 2 and w3 == WT_F64:
                            vy = v3
                elif f2 == 6 and w2 == WT_F64:
                    heading = v2
        elif fn == 4 and wt == WT_F64:  # header.timestamp_sec (measurement_time)
            t_s = v
    if None in (x, y, heading):
        return {}
    return {"t_s": t_s, "x": x, "y": y, "heading": heading,
            "vx": vx or 0.0, "vy": vy or 0.0}


def decode_obstacles(payload: bytes):
    """apollo.perception.PerceptionObstacles -> [(t_s, {id,x,y,theta,vx,vy,len,wid,hgt})].

    PerceptionObstacle: id=1 (varint), position=2 {x=1,y=2}, theta=3, velocity=4,
    length=5, width=6, height=7; per-message header timestamp at field 2 of the
    wrapper when present, else the record time is used by the caller."""
    t_msg = None
    out = []
    for fn, wt, v in iter_fields(payload):
        if fn == 1 and wt == WT_LEN:
            o = {"id": None, "x": None, "y": None, "theta": 0.0, "vx": 0.0, "vy": 0.0,
                 "len": 4.5, "wid": 2.0, "hgt": 1.8}
            for f2, w2, v2 in iter_fields(v):
                if f2 == 1 and w2 == WT_VARINT:
                    o["id"] = v2
                elif f2 == 2 and w2 == WT_LEN:
                    for f3, w3, v3 in iter_fields(v2):
                        if f3 == 1 and w3 == WT_F64:
                            o["x"] = v3
                        elif f3 == 2 and w3 == WT_F64:
                            o["y"] = v3
                elif f2 == 3 and w2 == WT_F64:
                    o["theta"] = v2
                elif f2 == 4 and w2 == WT_LEN:
                    for f3, w3, v3 in iter_fields(v2):
                        if f3 == 1 and w3 == WT_F64:
                            o["vx"] = v3
                        elif f3 == 2 and w3 == WT_F64:
                            o["vy"] = v3
                elif f2 == 5 and w2 == WT_F64:
                    o["len"] = v2
                elif f2 == 6 and w2 == WT_F64:
                    o["wid"] = v2
                elif f2 == 7 and w2 == WT_F64:
                    o["hgt"] = v2
            if o["id"] is not None and o["x"] is not None:
                out.append(o)
        elif fn == 2 and wt == WT_LEN:  # header
            for f2, w2, v2 in iter_fields(v):
                if f2 == 1 and w2 == WT_F64:
                    t_msg = v2
    return t_msg, out


# ---------------------------------------------------------------------------
# id association: nearest neighbour <=max_dist under CV gating (r1 §3)
# ---------------------------------------------------------------------------
def associate_tracks(frames, max_dist_m=2.0, min_frames=3, max_miss=2):
    """frames: [{t, objects: [{id, x, y, vx, vy, theta?, len?, wid?, hgt?}]}] ->
    tracks [{track_id, t, x, y, heading, vx, vy, len, wid, hgt}] (>= min_frames).

    Matching is on PHYSICAL continuity, not perception id: each object attaches to
    the open track whose constant-velocity prediction (last pos + vel * dt) is the
    nearest within max_dist_m; unmatched objects open new tracks; tracks missing
    more than max_miss consecutive frames close. Perception-id flicker on a
    physically continuous object therefore merges into one track.
    """
    tracks = []
    for frame in frames:
        t = frame["t"]
        objs = [dict(o) for o in frame.get("objects", [])]
        used = set()
        for tr in tracks:
            if tr["closed"]:
                continue
            last_t = tr["t"][-1]
            dt = t - last_t
            pred_x = tr["x"][-1] + tr["vx"][-1] * dt
            pred_y = tr["y"][-1] + tr["vy"][-1] * dt
            best, best_d = None, max_dist_m
            for k, o in enumerate(objs):
                if k in used or o["x"] is None:
                    continue
                d = float(np.hypot(o["x"] - pred_x, o["y"] - pred_y))
                if d <= best_d:
                    best, best_d = k, d
            if best is not None:
                o = objs[best]
                used.add(best)
                tr["miss"] = 0
                tr["t"].append(t)
                tr["x"].append(o["x"])
                tr["y"].append(o["y"])
                tr["heading"].append(o.get("theta", np.arctan2(o.get("vy", 0), o.get("vx", 1))))
                tr["vx"].append(o.get("vx", 0.0))
                tr["vy"].append(o.get("vy", 0.0))
                tr["len"].append(o.get("len", 4.5))
                tr["wid"].append(o.get("wid", 2.0))
                tr["hgt"].append(o.get("hgt", 1.8))
                tr.setdefault("types", []).append(int(o.get("type", 0)))
            else:
                tr["miss"] += 1
                if tr["miss"] > max_miss:
                    tr["closed"] = True
        for k, o in enumerate(objs):
            if k in used or o["x"] is None:
                continue
            tracks.append({
                "track_id": o["id"], "closed": False, "miss": 0, "types": [int(o.get("type", 0))],
                "t": [t], "x": [o["x"]], "y": [o["y"]],
                "heading": [o.get("theta", np.arctan2(o.get("vy", 0), o.get("vx", 1)))],
                "vx": [o.get("vx", 0.0)], "vy": [o.get("vy", 0.0)],
                "len": [o.get("len", 4.5)], "wid": [o.get("wid", 2.0)],
                "hgt": [o.get("hgt", 1.8)],
            })
    return [tr for tr in tracks if len(tr["t"]) >= min_frames]


# ---------------------------------------------------------------------------
# ego route: map-match localization to the AOI lane graph (B1)
# ---------------------------------------------------------------------------
def _lane_element_indices(elements):
    return [i for i, e in enumerate(elements) if "exits" in e]


def match_route(elements, ego_stream, hop_m=5.0):
    """Ego trajectory -> lane ELEMENT indices along it (v3: strictly monotone).

    v3 fixes the residual zig-zag (29 reversals across 10 bags after v2's
    coarse first-tail direction filter):
      1. per-attach LOCAL tangent check -- the candidate lane's tangent AT the
         nearest point must agree with the ego displacement (cos > 0), not just
         the lane's coarse first->tail vector (long curved lanes mispass that);
      2. monotone arc-length: re-attaching the current lane is legal only if the
         attachment point advances along that lane; a new lane must not enter
         "behind" the last attachment's projected position on the route.
    """
    lane_idx = _lane_element_indices(elements)
    if not lane_idx:
        return []
    lanes_xy = {i: np.asarray(elements[i]["xy"], dtype=np.float64).reshape(-1, 2)
                for i in lane_idx}
    # per-lane: segment unit tangents + cumulative arc length at segment midpoints
    lane_tan, lane_s = {}, {}
    for i, xy in lanes_xy.items():
        d = np.diff(xy, axis=0)
        L = np.hypot(d[:, 0], d[:, 1])
        ok = L > 1e-6
        t = np.zeros_like(d)
        t[ok] = d[ok] / L[ok, None]
        lane_tan[i] = t
        lane_s[i] = np.concatenate([[0.0], np.cumsum(L)])
    xs = np.asarray(ego_stream["x"], dtype=np.float64)
    ys = np.asarray(ego_stream["y"], dtype=np.float64)
    if len(xs) < 1:
        return []
    seg = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    picks = [0]
    for sv in np.arange(hop_m, cum[-1], hop_m):
        picks.append(int(np.searchsorted(cum, sv)))
    picks.append(len(xs) - 1)
    route = []          # lane indices
    attach_s = []       # arc-length of each lane's attachment point (for monotonicity)
    used_done = set()   # lanes fully behind us: never re-enter
    prev_pt = None
    for k in picks:
        p = np.array([xs[k], ys[k]])
        move = (p - prev_pt) if prev_pt is not None else None
        prev_pt = p
        best = None  # (dist, lane, seg_idx, s)
        for i in lane_idx:
            if i in used_done and (not route or i != route[-1]):
                continue
            xy = lanes_xy[i]
            d = xy - p
            dist = np.hypot(d[:, 0], d[:, 1])
            j = int(np.argmin(dist))
            if route and i == route[-1]:
                # re-attach current lane: must advance along it
                if lane_s[i][j] <= attach_s[-1]:
                    continue
            if move is not None and len(lane_tan[i]) > j:
                tan = lane_tan[i][min(j, len(lane_tan[i]) - 1)]
                if float(np.hypot(*tan)) > 0 and float(np.dot(tan, move)) / (np.hypot(*move) + 1e-9) < 0.0:
                    continue  # local tangent opposes ego motion
            cand = (float(dist[j]), i, j, float(lane_s[i][j]))
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            continue
        _, li, _, s_along = best
        if route and li == route[-1]:
            attach_s[-1] = max(attach_s[-1], s_along)  # advanced within same lane
            continue
        # entering a new lane: mark the previous one as done (no re-entry)
        if route:
            used_done.add(route[-1])
        route.append(li)
        attach_s.append(s_along)
    return route


def _grid_resample(t, values, t0, T):
    """Sample {t: values} onto the 0.1 s grid [t0, t0+T*0.1); linear interp with
    valid flags; holes <= GAP_FILL_STEPS interpolate, longer holes invalid."""
    t = np.asarray(t, dtype=np.float64)
    grid = t0 + STEP_S * np.arange(T)
    out = {k: np.zeros(T, dtype=np.float64) for k in values}
    valid = np.zeros(T, dtype=np.int32)
    order = np.argsort(t)
    ts = t[order]
    for k, v in values.items():
        arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
        if arr.size == 1:
            arr = np.full(len(t), arr[0])
        out[k] = np.interp(grid, ts, arr[order])
    idx = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    hole = np.minimum(np.abs(grid - ts[idx - 1]), np.abs(ts[idx] - grid))
    valid[hole <= STEP_S] = 1
    # gap-fill: valid runs extended across short holes (CV-consistent interp)
    steps = np.where(valid == 1)[0]
    if len(steps) > 1:
        for a, b in zip(steps[:-1], steps[1:]):
            if 1 < b - a <= GAP_FILL_STEPS + 1:
                valid[a:b] = 1
    return out, valid



def _agent_entry(agent_id, cols, valid, T, route=(), route_gt_len=0, goal=(0, 0, 0),
                 mark_as_expert=0, agent_type=VEHICLE_TYPE):
    return {
        "id": agent_id, "type": int(agent_type), "T": T,
        "cols": {
            "x": tuple(cols["x"]), "y": tuple(cols["y"]), "z": tuple(cols["z"]),
            "h": tuple(cols["h"]), "vx": tuple(cols["vx"]), "vy": tuple(cols["vy"]),
            "len": tuple(cols["len"]), "wid": tuple(cols["wid"]),
            "hgt": tuple(cols["hgt"]), "valid": tuple(int(v) for v in valid),
        },
        "route": tuple(int(r) for r in route), "route_gt_len": int(route_gt_len),
        "goal": tuple(float(g) for g in goal), "mark_as_expert": int(mark_as_expert),
    }


# ---------------------------------------------------------------------------
# scenario bin assembly (roads identical to g1_apollo_map_to_bin semantics)
# ---------------------------------------------------------------------------
def build_scenario_roads(elements, origin):
    """Elements -> mirror_map_bin road dicts (val14 builder semantics: decimate,
    entry/exit element indices, speed_limit -1 when missing, uniform widths)."""
    roads = []
    lane_positions = _lane_element_indices(elements)
    for i, element in enumerate(elements):
        xy = np.asarray(element["xy"], dtype=np.float64).reshape(-1, 2) - origin
        if "exits" not in element:
            r = nb._road_entry(i, int(element["type"]), xy,
                               speed_limit=(float(element["speed_limit"])
                                            if element.get("speed_limit") is not None else -1.0))
            if "widths" not in r and 0 <= int(element["type"]) <= 9 and len(r["x"]):
                r["widths"] = tuple([FALLBACK_LANE_WIDTH_M] * len(r["x"]))
            roads.append(r)
            continue
        position_of_key = {elements[j]["key"]: j for j in lane_positions}
        kept = [elements[j]["key"] for j in lane_positions]
        upstream = [j for j in lane_positions if element["key"] in elements[j].get("exits", [])]
        entry = nb._road_entry(
            i, LANE_SURFACE_STREET, decimate_polyline(xy),
            entry=sorted(upstream),
            exit_=sorted(position_of_key[k] for k in element.get("exits", []) if k in kept),
            speed_limit=(float(element["speed_limit"])
                         if element.get("speed_limit") is not None else LANE_SPEED_LIMIT_MISSING),
        )
        entry["widths"] = tuple([FALLBACK_LANE_WIDTH_M] * len(entry["x"]))
        roads.append(entry)
    return roads


def write_scenario_bin(elements, bag, ego_stream, object_streams, out_path, origin,
                       vehicle_size=(4.5, 2.0), hop_m=5.0):
    """Write one replay scenario bin (map + agents); -> info dict.

    ego_stream: {t, x, y, heading, vx, vy} (map frame, any rate; resampled 0.1 s).
    object_streams: [{track_id, t, x, y, heading, vx, vy, len, wid, hgt}] tracks.
    origin: (e, n) map-frame UTM50N point of the bin ENU origin (fingerprint).
    """
    origin = np.asarray(origin, dtype=np.float64).reshape(2)
    t = np.asarray(ego_stream["t"], dtype=np.float64)
    t0 = t[0]
    T = max(1, int(round((t[-1] - t[0]) / STEP_S)) + 1)
    grid = t0 + STEP_S * np.arange(T)

    def _series(values, n):
        arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
        return np.full(n, arr[0]) if arr.size == 1 else arr

    n_t = len(t)
    ex = _series(ego_stream["x"], n_t) - origin[0]
    ey = _series(ego_stream["y"], n_t) - origin[1]
    eh = _series(ego_stream["heading"], n_t)
    evx = _series(ego_stream["vx"], n_t)
    evy = _series(ego_stream["vy"], n_t)
    order = np.argsort(t)
    ts = t[order]
    ego_cols = {
        "x": np.interp(grid, ts, ex[order]),
        "y": np.interp(grid, ts, ey[order]),
        "z": np.zeros(T),
        "h": np.unwrap(np.interp(grid, ts, np.unwrap(eh[order]))),
        "vx": np.interp(grid, ts, evx[order]),
        "vy": np.interp(grid, ts, evy[order]),
        "len": np.full(T, float(vehicle_size[0])),
        "wid": np.full(T, float(vehicle_size[1])),
        "hgt": np.full(T, 1.8),
    }
    ego_valid = np.ones(T, dtype=np.int32)
    # v4 route: single SYNTHETIC expert-route lane appended to the elements.
    # Ground truth = the ego's own future path (resampled every ~8 m of arc
    # length): zero zig-zag by construction, monotone, and it is exactly the
    # "expert route" the progress metric should follow (nuPlan semantics).
    # Lane-graph matching (match_route, v1-v3) is retained only to borrow a
    # plausible speed limit for the synthetic lane.
    ego_xy = np.stack([np.asarray(ego_cols["x"], dtype=np.float64),
                       np.asarray(ego_cols["y"], dtype=np.float64)], axis=1)
    step = np.hypot(np.diff(ego_xy[:, 0]), np.diff(ego_xy[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(step)])
    keep = [0]
    for sv in np.arange(8.0, cum[-1], 8.0):
        keep.append(int(np.searchsorted(cum, sv)))
    keep.append(len(ego_xy) - 1)
    keep = sorted(set(keep))
    # ego_cols is already origin-subtracted (local ENU); elements live in global
    # map coords and build_scenario_roads subtracts origin once -- undo it here.
    synth_xy = ego_xy[keep] + np.asarray(origin, dtype=np.float64).reshape(2)
    ref_route = match_route(elements, ego_stream, hop_m=hop_m)
    limits = [float(elements[i].get("speed_limit")) for i in ref_route
              if elements[i].get("speed_limit") is not None]
    synth_limit = float(np.median(limits)) if limits else LANE_SPEED_LIMIT_MISSING
    # v7: the route element must be a LANE-type road (the C reset path treats
    # route members as lanes -- MISC types segfault on missing lane sections).
    # Full lane fields: exits/entry graph (empty), widths via the build branch,
    # speed_limit passthrough.
    elements.append({"xy": synth_xy.copy(), "speed_limit": synth_limit,
                     "key": f"expert_route_{bag}", "exits": [], "type": LANE_SURFACE_STREET})
    synth_idx = len(elements) - 1
    route = [synth_idx]
    goal = (float(ego_cols["x"][-1]), float(ego_cols["y"][-1]), 0.0)
    agents = [_agent_entry(0, ego_cols, ego_valid, T, route=route,
                           route_gt_len=max(1, len(route)), goal=goal,
                           mark_as_expert=1)]

    static_objects = []
    for k, track in enumerate(object_streams, start=1):
        tt = np.asarray(track["t"], dtype=np.float64)
        span_T = T
        cols, valid = _grid_resample(
            tt,
            {"x": np.asarray(track["x"]) - origin[0],
             "y": np.asarray(track["y"]) - origin[1],
             "h": np.asarray(track.get("heading", np.zeros(len(track["t"])))),
             "vx": np.asarray(track.get("vx", np.zeros(len(track["t"])))),
             "vy": np.asarray(track.get("vy", np.zeros(len(track["t"])))),
             "len": np.asarray(track.get("len", np.full(len(track["t"]), 4.5))),
             "wid": np.asarray(track.get("wid", np.full(len(track["t"]), 2.0))),
             "hgt": np.asarray(track.get("hgt", np.full(len(track["t"]), 1.8)))},
            t0, span_T)
        cols["z"] = np.zeros(span_T)
        types = track.get("types") or [0]
        majority = max(set(types), key=types.count)
        if majority in APOLLO_TYPE_STATIC or majority not in APOLLO_TYPE_TO_AGENT:
            # Static obstacle (fence/cone/unmovable): bin OBJECTS, single pose, no replay.
            import struct as _st
            raw = _st.pack("<9f i",
                           float(cols["x"][0]), float(cols["y"][0]), 0.0,
                           float(cols["h"][0]) if cols.get("h") is not None else 0.0,
                           0.0, 0.0,
                           float(cols["len"][0]), float(cols["wid"][0]), float(cols["hgt"][0]),
                           1)
            static_objects.append({"id": 10000 + k, "type": 30, "T": 1, "raw": raw})
        else:
            agents.append(_agent_entry(len(agents), cols, valid, span_T,
                                       agent_type=APOLLO_TYPE_TO_AGENT[majority]))

    roads = build_scenario_roads(elements, origin)
    lane_positions = _lane_element_indices(elements)
    graph_lanes = [dict(elements[i]) for i in lane_positions]
    lane_ids, distances = build_lane_graph(graph_lanes, node_ids=lane_positions)

    import data_utils.mirror_map_bin as mbin
    data = {
        "agents": agents, "roads": roads, "traffic": [],
        "objects": static_objects,
        "lane_graph": {"n": len(lane_ids), "lane_ids": tuple(int(v) for v in lane_ids),
                       "distances": tuple(np.asarray(distances).ravel().tolist())},
        "scenario_id": f"apollo__{bag}"[:128].encode("utf-8").ljust(128, b"\0"),
        "dataset_name": b"apollo".ljust(32, b"\0"),
        "log_length": T, "log_dt": STEP_S,
        "objects_of_interest": (), "tracks_to_predict": (),
        "has_phase_section": True,
        "has_width_section": any("widths" in r for r in roads),
        "has_zone_section": False,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mbin.write_bin(data, out_path)
    return {"T": T, "n_agents": len(agents), "route_lanes": route,
            "goal": goal, "origin": [float(origin[0]), float(origin[1])]}


# ---------------------------------------------------------------------------
# bag scan (cyber_record; lazy) + four gates
# ---------------------------------------------------------------------------
def full_pose_bbox(bag_path):
    """Full-trajectory pose bbox (scan_bag) -- the map_match bag_pose.json only
    carries the first 60 frames (~0.7 s); a 20 s drive leaves that bbox by 1-2 km,
    so AOI bins built from it miss the second half of every route."""
    scan = scan_bag(bag_path)
    poses = scan["poses"]
    if not poses:
        return None
    return (min(p["x"] for p in poses), min(p["y"] for p in poses),
            max(p["x"] for p in poses), max(p["y"] for p in poses))


def scan_bag(bag_path):
    """One record pass: channel counts (gate 1) + pose stream + obstacle frames.

    Decoder swap (2026-11-19): the hand-rolled iter_fields pose decoder crashed
    (len() on LocalizationEstimate); the sibling repo PufferDrive-Z ships a
    battle-tested decoder family (data_utils/apollo_record.py, validated over all
    3807 bags by map_match/extract_pose.py) -- pose AND obstacles both. Read-only
    reference per AGENTS.md.
    """
    import sys as _sys
    _PZ = "/media/pc/data2/rino_we/808-Scale-AD/PufferDrive-Z"
    if _PZ not in _sys.path:
        _sys.path.insert(0, _PZ)
    from data_utils.apollo_record import iter_messages, decode_localization_pose, decode_perception_obstacles
    counts = {}
    poses = []
    frames = []
    want = {"/apollo/localization/pose", "/apollo/perception/obstacles",
            "/apollo/planning", "/apollo/control"}
    for chan, t_ns, payload in iter_messages(str(bag_path), channels=want):
        counts[chan] = counts.get(chan, 0) + 1
        if chan == "/apollo/localization/pose":
            p = decode_localization_pose(payload)
            if p:
                poses.append({
                    "t_rec": t_ns / 1e9, "t_s": p.get("measurement_time_s"),
                    "x": p.get("x_m"), "y": p.get("y_m"),
                    "heading": p.get("heading_rad"),
                    "vx": p.get("vx_mps"), "vy": p.get("vy_mps"),
                })
        elif chan in ("/apollo/planning", "/apollo/control"):
            pass  # presence-only subscription (gate 1 counts); payload unused here
        elif chan == "/apollo/perception/obstacles":
            decoded = decode_perception_obstacles(payload)
            objs = []
            for o in decoded.get("obstacles", []):
                objs.append({
                    "id": o.get("id"), "type": o.get("type"),
                    "x": o.get("x_m"), "y": o.get("y_m"),
                    "vx": o.get("vx_mps"), "vy": o.get("vy_mps"),
                    "theta": o.get("theta"),
                    "length": o.get("length_m") if "length_m" in o else o.get("length"),
                    "width": o.get("width_m") if "width_m" in o else o.get("width"),
                    "height": o.get("height_m") if "height_m" in o else o.get("height"),
                })
            frames.append({"t": t_ns / 1e9, "objects": objs})
    t_vals = [p_["t_rec"] for p_ in poses if p_.get("t_rec") is not None]
    duration_s = (max(t_vals) - min(t_vals)) if len(t_vals) >= 2 else 0.0
    poses.sort(key=lambda p: p["t_rec"])
    frames.sort(key=lambda f: f["t"])
    return {"counts": counts, "duration_s": duration_s, "poses": poses, "frames": frames}


MIN_HZ = {"localization": 25.0, "perception": 2.5, "planning": 2.5, "control": 25.0}
ROLE_TOPICS = {"localization": "/apollo/localization/pose",
               "perception": "/apollo/perception/obstacles",
               "planning": "/apollo/planning",
               "control": "/apollo/control"}


def gate_presence(counts, duration_s):
    """Gate 1: dual-threshold presence (n >= hz*T and n/T >= hz), audit ruling."""
    if duration_s <= 0:
        return False, {}
    detail = {}
    ok = True
    for role, topic in ROLE_TOPICS.items():
        n = counts.get(topic, 0)
        rate = n / duration_s
        role_ok = n >= MIN_HZ[role] * duration_s - 1e-9 and rate >= MIN_HZ[role] - 1e-9
        detail[role] = {"n": n, "hz": round(rate, 2), "ok": role_ok}
        ok = ok and role_ok
    return ok, detail


def gate_map_overlap(poses, aoi, margin_m=0.0):
    """Gate 2 (B3: after transform to map frame -- poses already map-frame UTM)."""
    if not poses:
        return 0.0, False
    inside = sum(1 for p in poses
                 if aoi[0] - margin_m <= p["x"] <= aoi[2] + margin_m
                 and aoi[1] - margin_m <= p["y"] <= aoi[3] + margin_m)
    frac = inside / len(poses)
    return frac, frac >= 0.8


def gate_trackable(frames):
    """Gate 3: >=1 physical track alive >=15 s (association output)."""
    tracks = associate_tracks(frames)
    best = 0.0
    for tr in tracks:
        best = max(best, tr["t"][-1] - tr["t"][0])
    return tracks, best >= 15.0, best


def convert_one_bag(bag_path, elements, aoi, origin, out_path, vehicle_size):
    t0 = time.time()
    scan = scan_bag(bag_path)
    g1_ok, g1_detail = gate_presence(scan["counts"], scan["duration_s"])
    overlap, g2_ok = gate_map_overlap(scan["poses"], aoi)
    tracks, g3_ok, track_span = gate_trackable(scan["frames"])
    gates = {"presence": g1_ok, "map_overlap": g2_ok, "trackable": g3_ok}
    result = {"bag": Path(bag_path).name, "gates": gates,
              "g1_detail": g1_detail, "map_overlap": round(overlap, 4),
              "longest_track_s": round(track_span, 1),
              "n_pose": len(scan["poses"]), "n_frames": len(scan["frames"]),
              "n_tracks": len(tracks)}
    if not all(gates.values()):
        result["stage"] = "gate_fail"
        return result, None
    pose_t = [p.get("t_s") or p["t_rec"] for p in scan["poses"]]
    ego_stream = {
        "t": pose_t, "x": [p["x"] for p in scan["poses"]],
        "y": [p["y"] for p in scan["poses"]],
        "heading": [p["heading"] for p in scan["poses"]],
        "vx": [p["vx"] for p in scan["poses"]], "vy": [p["vy"] for p in scan["poses"]],
    }
    object_streams = [{"track_id": tr["track_id"], "t": tr["t"], "x": tr["x"],
                       "y": tr["y"], "heading": tr["heading"], "vx": tr["vx"],
                       "vy": tr["vy"], "len": tr["len"], "wid": tr["wid"],
                       "hgt": tr["hgt"], "types": tr.get("types", [])} for tr in tracks]
    try:
        info = write_scenario_bin(elements, ego_stream=ego_stream,
                                  object_streams=object_streams,
                                  out_path=out_path, origin=origin, bag=Path(bag_path).name,
                                  vehicle_size=vehicle_size)
    except Exception as exc:  # gate 4 writer failure
        result["stage"] = "write_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result, None
    import data_utils.mirror_map_bin as mbin
    readback = mbin.read_bin(out_path)  # gate 4 readback
    ok4 = (len(readback["agents"]) >= 1 and readback["agents"][0]["T"] == info["T"]
           and len(readback["agents"][0]["route"]) > 0)
    gates["written"] = ok4
    result["stage"] = "ok" if ok4 else "readback_fail"
    result.update({"T": info["T"], "n_agents": info["n_agents"],
                   "route_lanes": info["route_lanes"][:8],
                   "route_len": len(info["route_lanes"]),
                   "bin_bytes": Path(out_path).stat().st_size,
                   "elapsed_s": round(time.time() - t0, 1)})
    return result, readback


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", required=True, help="dir with apollo__<map>.bin + fingerprint")
    ap.add_argument("--map", default="7235_huolalalinyi-1588")
    ap.add_argument("--bag-dir", required=True)
    ap.add_argument("--matched", required=True)
    ap.add_argument("--bags", default="", help="comma list; default = first N of --limit")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--out", default="artifacts/g1/scenarios")
    ap.add_argument("--vehicle-len", type=float, default=5.1)
    ap.add_argument("--vehicle-wid", type=float, default=1.9)
    args = ap.parse_args()

    fp = json.loads((Path(args.bins) / f"apollo__{args.map}.fingerprint.json").read_text())
    origin = tuple(fp["origin_utm50n_xy"])
    aoi = (fp["aoi"]["min_e"], fp["aoi"]["min_n"], fp["aoi"]["max_e"], fp["aoi"]["max_n"])

    import data_utils.mirror_map_bin as mbin
    city = mbin.read_bin(Path(args.bins) / f"apollo__{args.map}.bin")
    # rebuild the pure-layer elements the writer consumes from the city bin itself
    # (roads identical by construction: element i == road i)
    elements = []
    for road in city["roads"]:
        xy = np.stack([np.asarray(road["x"]), np.asarray(road["y"])], axis=1) + origin
        if road["type"] == LANE_SURFACE_STREET:
            lane_id = city["lane_graph"]["lane_ids"][list(city["lane_graph"]["lane_ids"]).index(road["id"])]
            elements.append({"key": str(lane_id), "xy": xy,
                             "speed_limit": road["speed_limit"] if road["speed_limit"] > 0 else None,
                             "exits": []})
        else:
            elements.append({"type": road["type"], "xy": xy})
    exits_by_road = {}
    for road in city["roads"]:
        if road["type"] == LANE_SURFACE_STREET:
            exits_by_road[road["id"]] = list(road["exit_lanes"])
    for e in elements:
        if "exits" in e:
            e["exits"] = [str(k) for k in exits_by_road.get(
                _lane_element_index_of(elements, e), [])]

    bags = []
    if args.bags:
        bags = [b.strip() for b in args.bags.split(",") if b.strip()]
    else:
        with open(args.matched) as f:
            f.readline()
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 5 and parts[4] == args.map:
                    bags.append(parts[0])
        bags = bags[:args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for bag in bags:
        path = Path(args.bag_dir) / bag
        try:
            result, _ = convert_one_bag(path, elements, aoi, origin,
                                        out_dir / f"apollo__{bag}.bin",
                                        vehicle_size=(args.vehicle_len, args.vehicle_wid))
        except Exception as exc:  # noqa: BLE001
            result = {"bag": bag, "stage": "scan_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result), flush=True)
        results.append(result)
    summary = {"as_of": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
               "map": args.map, "n_bags": len(results),
               "n_ok": sum(1 for r in results if r.get("stage") == "ok"),
               "results": results}
    (out_dir / "scenarios_10.json").write_text(json.dumps(summary, indent=1))
    print(f"[done] ok={summary['n_ok']}/{summary['n_bags']} -> {out_dir}")


def _lane_element_index_of(elements, e):
    for i, el in enumerate(elements):
        if el is e:
            return i
    return -1


if __name__ == "__main__":
    main()
