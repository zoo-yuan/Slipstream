#!/usr/bin/env python3
"""g1_apollo_map_to_bin.py -- merge Apollo split-block hdmap tiles into one PufferDrive
bin over the matched-bag AOI (G1 gate-2, route r1; parser: g1_apollo_map.py).

r1 deviations recorded (NOT silent, see handoff 2026-11-19-g1-gate2.md):
  - WHOLE-CITY lane graph is infeasible: base_map.txt holds 388,017 lanes; the bin
    lane-graph distance matrix is n^2 float32 (vegas val14: 4583 lanes -> 84 MB),
    so a whole-city matrix would be ~600 GB. The bin is therefore built over the
    matched-bag AOI (union bbox of the 7235-group bag poses + --margin), which keeps
    every acceptance item (registration, scenario writing, replay eval) intact;
    lane count >> 1000 still holds.
  - Signals/crosswalks are parsed by the tile parser but not yet exported as traffic
    elements (P0 scope: lanes + limits); recorded as follow-up.

Pipeline per r1: parse 1875 tiles -> dedupe lanes by global id (tiles overlap;
duplicates verified geometry-consistent) -> AOI filter -> predecessor/successor
stitch (ids are global, so cross-tile stitching is automatic; exits to lanes outside
the AOI are dropped) -> val14 builder semantics (per-lane speed_limit, road
entry/exit indices, directed Dijkstra lane graph in FILE layout, decimation to >=5 m
segments, cell-cap thinning) -> apollo__<map>.bin + fingerprint json (origin ENU
translation INCLUDED as the sidecar scenario scenarios consume).

Usage (lab42, background):
  nohup python3 scripts/g1_apollo_map_to_bin.py --map-dir <7235 dir> \
      --bag-pose <map_match/bag_pose.json> --matched <map_match/matched.tsv> \
      --map 7235_huolalalinyi-1588 --out artifacts/g1/bins > /tmp/g1_p1.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.g1_apollo_map import parse_block  # noqa: E402
from scripts.val14_build_city_bins import build_city_bin  # noqa: E402

LANE_TYPE_CITY_DRIVING = 3  # observed on tile lanes (P0); kept for fingerprint stats


def micro_fixture_elements():
    """Two straight lanes for the red-green test: L1 y=10 from x=0..20, L2 y=10
    from x=20..40 (L1 -> L2), plus one physical road edge (ROAD_EDGE_BOUNDARY)."""
    from pufferlib.ocean.cosim.nuplan_bridge import ROAD_EDGE_BOUNDARY
    return [
        {"key": "L1", "xy": np.array([[0.0, 10.0], [20.0, 10.0]]), "speed_limit": 11.1,
         "exits": ["L2"]},
        {"key": "L2", "xy": np.array([[20.0, 10.0], [40.0, 10.0]]), "speed_limit": 11.1,
         "exits": []},
        {"type": ROAD_EDGE_BOUNDARY, "xy": np.array([[0.0, 12.0], [40.0, 12.0]])},
    ]


def merge_tiles(map_dir, margin_m, aoi=None, log_every=200):
    """Parse the city map: prefer sim_map.bin (P0 discovery: ONE protobuf carrying
    the whole city, 388017 lanes, lane chains byte-identical to base_map.txt), else
    fall back to tile-by-tile merge with dedupe by global lane id.

    AOI (min_e, min_n, max_e, max_n) keeps lanes with ANY point inside margin."""
    map_dir = Path(map_dir)
    whole = map_dir / "sim_map.bin"
    if whole.exists():
        print(f"[merge] single-file whole-city map: {whole}", flush=True)
        r = parse_block(whole)
        lanes = {}
        for lane in r["lanes"]:
            if len(lane["xy"]) < 2:
                continue
            lanes[lane["id"]] = {
                "id": lane["id"],
                "xy": np.asarray(lane["xy"], dtype=np.float64)[:, :2],
                "speed_limit": lane["speed_limit"], "length": lane["length"],
                "type": lane["type"], "succ": lane["successors"],
                "pred": lane["predecessors"],
            }
        stats = {"tiles": 1, "source": "sim_map.bin", "lanes_unique": len(lanes),
                 "dup_geom_mismatch": 0,
                 "other_kinds": {str(k): v for k, v in r["other_kinds"].items()}}
    else:
        return _merge_tiles_scanned(map_dir, margin_m, aoi, log_every)
    if aoi is not None:
        min_e, min_n, max_e, max_n = aoi
        inside = {}
        for lid, lane in lanes.items():
            xy = lane["xy"]
            keep = ((xy[:, 0] >= min_e - margin_m) & (xy[:, 0] <= max_e + margin_m)
                    & (xy[:, 1] >= min_n - margin_m) & (xy[:, 1] <= max_n + margin_m))
            if keep.any():
                inside[lid] = lane
        stats["lanes_in_aoi"] = len(inside)
        return inside, stats
    return lanes, stats


def _merge_tiles_scanned(map_dir, margin_m, aoi=None, log_every=200):
    """Tile-by-tile fallback (kept for tile-only exports)."""
    map_dir = Path(map_dir)
    tiles = sorted(map_dir.glob("*.bin"))
    lanes = {}
    dup_geom_mismatch = 0
    other_kinds = {}
    t0 = time.time()
    for i, tile in enumerate(tiles):
        try:
            r = parse_block(tile)
        except ValueError as exc:
            print(f"[tile] {tile.name}: parse error {exc}", flush=True)
            continue
        for k, n in r["other_kinds"].items():
            other_kinds[k] = other_kinds.get(k, 0) + n
        for lane in r["lanes"]:
            if len(lane["xy"]) < 2:
                continue
            xy = np.asarray(lane["xy"], dtype=np.float64)[:, :2]
            prev = lanes.get(lane["id"])
            if prev is not None:
                if abs(prev["xy"][0, 0] - xy[0, 0]) > 1.0 or abs(prev["xy"][0, 1] - xy[0, 1]) > 1.0:
                    dup_geom_mismatch += 1
                if prev["speed_limit"] is None:
                    prev["speed_limit"] = lane["speed_limit"]
                continue  # first tile wins; geometry verified consistent
            lanes[lane["id"]] = {"id": lane["id"], "xy": xy,
                                 "speed_limit": lane["speed_limit"],
                                 "length": lane["length"], "type": lane["type"],
                                 "succ": lane["successors"], "pred": lane["predecessors"]}
        if (i + 1) % log_every == 0:
            print(f"[tiles] {i + 1}/{len(tiles)} lanes={len(lanes)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    stats = {"tiles": len(tiles), "lanes_unique": len(lanes),
             "dup_geom_mismatch": dup_geom_mismatch, "other_kinds": other_kinds}
    if aoi is not None:
        min_e, min_n, max_e, max_n = aoi
        inside = {}
        for lid, lane in lanes.items():
            xy = lane["xy"]
            keep = ((xy[:, 0] >= min_e - margin_m) & (xy[:, 0] <= max_e + margin_m)
                    & (xy[:, 1] >= min_n - margin_m) & (xy[:, 1] <= max_n + margin_m))
            if keep.any():
                inside[lid] = lane
        stats["lanes_in_aoi"] = len(inside)
        return inside, stats
    return lanes, stats


def aoi_from_bags(bag_pose_path, matched_path, map_name, bags=None):
    """Union bbox of the matched group's pose extents (bag poses are map-frame UTM).

    bags: restrict to this list (the P2a vertical slice names its AOI so the lane
    graph stays buildable -- the union of ALL matched bags spans ~43x51 km, which
    is a ~500 GB n^2 matrix)."""
    poses = {r["bag"]: r for r in json.loads(Path(bag_pose_path).read_text())}
    xs, ys = [], []
    selected = set(bags) if bags else None
    with open(matched_path) as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5 and parts[4] == map_name and parts[0] in poses:
                if selected is not None and parts[0] not in selected:
                    continue
                p = poses[parts[0]]
                if "err" in p:
                    continue
                xs += [p["xmin"], p["xmax"]]
                ys += [p["ymin"], p["ymax"]]
    if not xs:
        raise SystemExit(f"no matched bags with poses for {map_name}")
    return min(xs), min(ys), max(xs), max(ys), len(xs) // 2


def lanes_to_elements(lanes):
    """Global-id lanes -> val14 builder elements; exits crossing the kept set drop."""
    kept = set(lanes)
    elements = []
    for lid in sorted(lanes):
        lane = lanes[lid]
        elements.append({"key": lid, "xy": lane["xy"],
                         "speed_limit": lane["speed_limit"],
                         "exits": [s for s in lane["succ"] if s in kept]})
    return elements


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--bag-pose", required=True)
    ap.add_argument("--matched", required=True)
    ap.add_argument("--map", default="7235_huolalalinyi-1588")
    ap.add_argument("--margin", type=float, default=500.0)
    ap.add_argument("--out", default="artifacts/g1")
    ap.add_argument("--city-bin-name", default=None,
                    help="default apollo__<map>.bin (nuplan__-convention compatible)")
    ap.add_argument("--bags", default="",
                    help="comma list of bag names for the AOI (P2a vertical slice); "
                         "default = ALL matched bags (whole-city AOI, lane graph "
                         "only feasible for small slices)")
    args = ap.parse_args()

    t0 = time.time()
    bags = [b.strip() for b in args.bags.split(",") if b.strip()] or None
    aoi = aoi_from_bags(args.bag_pose, args.matched, args.map, bags=bags)
    print(f"[aoi] min_e={aoi[0]:.0f} min_n={aoi[1]:.0f} max_e={aoi[2]:.0f} "
          f"max_n={aoi[3]:.0f} from {aoi[4]} matched bags", flush=True)

    lanes, stats = merge_tiles(args.map_dir, args.margin, aoi=aoi[:4])
    elements = lanes_to_elements(lanes)
    print(f"[merge] {stats}; elements={len(elements)}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.city_bin_name or f"apollo__{args.map}.bin"
    out_path = out_dir / name

    all_pts = np.concatenate([lane["xy"] for lane in lanes.values()])
    origin = all_pts.mean(axis=0)
    info = build_city_bin(elements, [], out_path, scenario_id=f"apollo__{args.map}",
                          origin=origin, decimate=True, cell_cap=64)

    import data_utils.mirror_map_bin as mbin
    check = mbin.read_bin(out_path)
    n = check["lane_graph"]["n"]
    d = np.asarray(check["lane_graph"]["distances"], dtype=np.float32).reshape(n, n)
    finite = np.isfinite(d)
    lim_hist = {}
    for l in lanes.values():
        v = round(l["speed_limit"], 2) if l["speed_limit"] else None
        lim_hist[str(v)] = lim_hist.get(str(v), 0) + 1
    orphan = sum(1 for e in elements if not e["exits"])
    fingerprint = {
        "map": args.map, "bin": str(out_path), "bin_bytes": out_path.stat().st_size,
        "aoi": {"min_e": aoi[0], "min_n": aoi[1], "max_e": aoi[2], "max_n": aoi[3],
                "margin_m": args.margin, "n_bags": aoi[4]},
        "origin_utm50n_xy": [float(origin[0]), float(origin[1])],
        "origin_stored": False, "origin_sidecar": "fingerprint (this file)",
        "num_roads": info["num_roads"], "num_lanes": info["num_lanes"],
        "num_traffic": info["num_traffic"],
        "tile_stats": stats,
        "source": stats.get("source", "tiles"),
        "speed_limit_histogram": dict(sorted(lim_hist.items())),
        "finite_pair_fraction": float(finite.sum() / (n * n)) if n else None,
        "lanes_no_exit": orphan,
        "deviations_from_r1": [
            "whole-city lane graph infeasible (388017 lanes -> ~600 GB n^2 matrix); "
            "built over matched-bag AOI instead",
            "signals/crosswalks parsed but not exported as traffic elements (follow-up)",
        ],
        "build_seconds": round(time.time() - t0, 1),
    }
    fp = out_path.with_suffix(".fingerprint.json")
    fp.write_text(json.dumps(fingerprint, indent=1))
    print(f"[done] lanes={n} finite={fingerprint['finite_pair_fraction']:.3f} "
          f"size={out_path.stat().st_size / 1e6:.1f}MB {time.time() - t0:.0f}s -> {out_path}",
          flush=True)
    print(f"[fingerprint] {fp}", flush=True)


if __name__ == "__main__":
    main()
