#!/usr/bin/env python3
"""t9_da_gap_probe.py — DA 裁剪补丁的量化探针 v3（只读，不改任何 bin）。

死因史：v1 对全城 b3 并集 buffer+difference（33 GB RSS 爆炸）；v2 按 ring 局部化——
但 vegas 的 DA 并集溶成 3 个巨多边形（62.9 km 边界 / 22k 顶点），单 ring 包络 = 半城，
候选集照爆。v3：**ring 先切成 ~25 m 小段**，段级 STRtree 局部化（候选集必然小）。

问题（ADR-0014 处方前置）：bin 路面 ⊄ nuPlan DA 的「泄露带」多大、补 DA 边界路沿线
新增多少实体、会不会与 lane 冲突 / 顶爆 cell cap。

官方 DA 真源（devkit 同源，nuplan/common/maps/nuplan_map/nuplan_map.py:432-446）：
  drivable_area = road_segments ∪ intersections ∪ generic_drivable_areas ∪ carpark_areas
官方 metric（.../drivable_area_compliance.py:56）：ego 四角逐帧 is_in_layer(DRIVABLE_AREA)。

读数（全部带分母）：
  P1 DA 并集边界总长 / 距 type-3 路沿线 <=eps 的「已覆盖」长 / gap 长（全 gap 与
     近-lane gap 两口径）；P1b 边界点到最近 b3 距离分布（p50/p90/max）。
  P2 两变体 decimate（5 m/15°）后实体数 + 顶点数（A=全 gap，B=仅近 lane 的 gap）。
  P3 lane 基线在 DA 外长度占比（>0.5 m 单列）。
  P4 lane 可走面（基线 ± bin 宽/2，connector 用入口 lane 宽）DA 外面积占比 = 泄露面。
  P5 两变体 extras 的 cell 负载 max（cap=64 语义）。

近似声明（预登记，进 caveat）：gap/coverage 判定在 ring 原始顶点粒度上做——
两 covered 顶点之间的段中点可能 >eps（直线 b3 时罕见）；over-emit 数米无害（重复执法）。
用法（lab42）：
  $PY scripts/t9_da_gap_probe.py --map us-nv-las-vegas-strip \
      --maps-root /home/zoo/rino_we/nuplan/maps_root --out da_gap_vegas.json
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

BUILDER = "val14_build_city_bins"
SEG_LEN_M = 25.0


def _load_builder():
    spec = importlib.util.spec_from_file_location(BUILDER, Path(__file__).parent / f"{BUILDER}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_da_parts(maps_root, map_version, map_name):
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
    import pandas as pd
    maps_db = GPKGMapsDB(map_root=str(maps_root), map_version=str(map_version))
    frames = []
    for layer in ("road_segments", "intersections", "generic_drivable_areas", "carpark_areas"):
        try:
            frames.append(maps_db.load_vector_layer(map_name, layer))
        except Exception as e:
            raise RuntimeError(f"DA source layer {layer} not loadable: {e}") from e
    gdf = pd.concat(frames)
    return [g for g in gdf.geometry if g is not None and not g.is_empty]


def _split_ring(xy, seg_len=SEG_LEN_M):
    """ring 坐标 -> 切成 ~seg_len 米的连续段（保留原顶点，只在顶点处下刀）。"""
    pieces = []
    start = 0
    acc = 0.0
    for i in range(len(xy) - 1):
        d = float(np.hypot(*(xy[i + 1] - xy[i])))
        acc += d
        if acc >= seg_len:
            pieces.append(xy[start:i + 2])
            start = i + 1
            acc = 0.0
    if start < len(xy) - 1:
        tail = xy[start:]
        if pieces and len(tail) < 3 and np.hypot(*(tail[-1] - tail[0])) < seg_len:
            pieces[-1] = np.concatenate([pieces[-1], tail[1:]])
        else:
            pieces.append(tail)
    return [p for p in pieces if len(p) >= 2]


def probe(map_name, maps_root, map_version, eps_m=1.0, near_lane_m=5.0):
    import shapely
    from shapely.ops import unary_union
    from shapely import STRtree

    t0 = time.time()
    b = _load_builder()
    layers = b.load_gpkg_layers(maps_root, map_version, map_name)
    lanes, _, _ = b.gpkg_lanes(layers)
    extra_roads = b.gpkg_extra_roads(layers)

    da_parts = _load_da_parts(maps_root, map_version, map_name)
    da_union = unary_union(da_parts)
    da_polys = list(da_union.geoms) if hasattr(da_union, "geoms") else [da_union]
    da_poly_tree = STRtree(da_polys)
    # P3/P4 用原始部件（并集前）的局部并集：巨多边形（vegas 并集只3块）逐 lane difference
    # 会卡死；局部部件并集与全量并集在 lane±50m 邻域内几何等价（差集只受相交部件影响）。
    da_parts_tree = STRtree(da_parts)

    b3_xy = [np.asarray(r["xy"], dtype=np.float64) for r in extra_roads if r["type"] == 21]
    b3_lines = [shapely.LineString(xy) for xy in b3_xy]
    b3_tree = STRtree(b3_lines)
    b3_total_len = sum(l.length for l in b3_lines)

    # rings -> 段
    ring_pieces = []
    da_boundary_len = 0.0
    for poly in da_polys:
        for ring in [poly.exterior] + list(poly.interiors):
            xy = np.asarray(ring.coords, dtype=np.float64)
            da_boundary_len += float(np.hypot(*np.diff(xy, axis=0).T).sum())
            ring_pieces.extend(_split_ring(xy))
    print(f"[{time.time()-t0:.0f}s] da_polys={len(da_polys)} rings_pieces={len(ring_pieces)} "
          f"boundary={da_boundary_len/1000:.1f}km b3={len(b3_lines)} ({b3_total_len/1000:.0f}km)", flush=True)

    # lane surfaces
    lane_lines = []
    lane_surfaces = []
    for lane in lanes:
        line = shapely.LineString(lane["xy"])
        lane_lines.append(line)
        width = float(lane.get("width", b.FALLBACK_LANE_WIDTH_M))
        width = min(max(width, b.MIN_LANE_WIDTH_M), b.MAX_LANE_WIDTH_M)
        lane_surfaces.append(line.buffer(width / 2.0))
    surf_tree = STRtree(lane_surfaces)

    # --- P1: 段级 coverage + gap（变体 A/B）---
    covered_len = 0.0
    gap_full_len = 0.0
    gap_near_len = 0.0
    gap_full_entities = []
    gap_near_entities = []
    for pi, piece_xy in enumerate(ring_pieces):
        piece = shapely.LineString(piece_xy)
        try:
            cand_idx = b3_tree.query(piece, predicate="dwithin", distance=eps_m)
        except TypeError:
            cand_idx = b3_tree.query(piece.buffer(eps_m + 5.0))
        cand = [b3_lines[i] for i in cand_idx]
        if cand:
            local_b3 = unary_union(cand)
            gap = piece.difference(local_b3.buffer(eps_m))
        else:
            gap = piece
        covered_len += piece.length - gap.length
        gap_full_len += gap.length
        if gap.is_empty:
            continue
        gi = surf_tree.query(gap.buffer(near_lane_m))
        keep_near = len(gi) > 0
        parts = list(shapely.get_parts(gap.geoms)) if hasattr(gap, "geoms") else [gap]
        for g in parts:
            if g.length < 1e-3 or g.geom_type != "LineString":
                continue
            xy = np.asarray(g.coords, dtype=np.float64)
            if len(xy) < 2:
                continue
            xy_d = b.decimate_polyline(xy)
            if len(xy_d) >= 2:
                gap_full_entities.append(xy_d)
                if keep_near:
                    gap_near_entities.append(xy_d)
                    gap_near_len += g.length
        if (pi + 1) % 500 == 0:
            print(f"[{time.time()-t0:.0f}s] piece {pi+1}/{len(ring_pieces)} "
                  f"gap_full={gap_full_len/1000:.1f}km near={gap_near_len/1000:.1f}km", flush=True)

    # --- P1b: 顶点距离分布（一次批量 nearest）---
    ring_pts = np.concatenate([p for p in ring_pieces])
    pts = shapely.points(ring_pts)
    ii = b3_tree.query_nearest(pts, all_matches=False, return_distance=True)
    d_all = np.atleast_1d(ii[1])

    # --- P3/P4: 逐 lane vs DA（巨多边形直接用，bbox 短路在 GEOS 内部）---
    base_total = 0.0
    base_out = 0.0
    base_out05 = 0.0
    surf_total = 0.0
    surf_out = 0.0
    lanes_deep = 0
    for li, (lane, line) in enumerate(zip(lanes, lane_lines)):
        ci = da_parts_tree.query(line.buffer(50.0))
        local_da = unary_union([da_parts[i] for i in ci]) if len(ci) else None
        base_total += line.length
        width = float(lane.get("width", b.FALLBACK_LANE_WIDTH_M))
        width = min(max(width, b.MIN_LANE_WIDTH_M), b.MAX_LANE_WIDTH_M)
        surface = line.buffer(width / 2.0)
        surf_total += surface.area
        if local_da is None:
            base_out += line.length
            base_out05 += line.length
            lanes_deep += 1
            surf_out += surface.area
            continue
        base_out += line.difference(local_da).length
        deep = line.difference(local_da.buffer(0.5))
        base_out05 += deep.length
        if deep.length > 1.0:
            lanes_deep += 1
        surf_out += surface.difference(local_da).area
        if (li + 1) % 500 == 0:
            print(f"[{time.time()-t0:.0f}s] lane {li+1}/{len(lanes)}", flush=True)
    print(f"[{time.time()-t0:.0f}s] lanes done", flush=True)

    # --- P5: cell 负载（实体计数，decimate 后；内核 cap 单位=实体/cell≤64，
    # t7_rebuild_bins 教训：绝对分区≠内核 extent-相对分区 → 本探针只能是弱证据，
    # 真背书 = t7 --kernel-gates 的 preload/烟测） ---
    old_extras = [{"xy": b.decimate_polyline(np.asarray(r["xy"], dtype=np.float64)),
                   "type": r["type"]} for r in extra_roads]
    cell_m = 5.0

    def _grid_stats(elements):
        cells = {}
        for e in elements:
            xy = e["xy"]
            for i in range(len(xy) - 1):
                mid = 0.5 * (xy[i] + xy[i + 1])
                key = (int(mid[0] // cell_m), int(mid[1] // cell_m))
                cells.setdefault(key, set()).add(id(e))
        return max((len(v) for v in cells.values()), default=0), sum(len(v) for v in cells.values())

    old_max, old_sum = _grid_stats(old_extras)
    full_extras = old_extras + [{"xy": xy, "type": 21} for xy in gap_full_entities]
    near_extras = old_extras + [{"xy": xy, "type": 21} for xy in gap_near_entities]
    full_max, full_sum = _grid_stats(full_extras)
    near_max, near_sum = _grid_stats(near_extras)

    # --- P6: lane 占用区（基线 ± (width + 1.0 m)，width≈真半宽；DA 外沿距离的余量分布 ---
    # 回答：栅栏贴 DA 边界后，跟车道行驶的 ego 盒（角）离栅栏多近（触发面/过紧税）。
    clearance_samples = []
    tight_lanes = 0
    for lane in lanes:
        ci = da_parts_tree.query(shapely.LineString(lane["xy"]).buffer(80.0))
        if not len(ci):
            continue
        local_da = unary_union([da_parts[i] for i in ci])
        width = float(lane.get("width", b.FALLBACK_LANE_WIDTH_M))
        width = min(max(width, b.MIN_LANE_WIDTH_M), b.MAX_LANE_WIDTH_M)
        zone = shapely.LineString(lane["xy"]).buffer(width + 1.0)
        if local_da.contains(zone):
            # 余量 = 占用区到 DA 边界的最短距（unary_union 无内部缝，boundary 全是真实边）
            clearance_samples.append(float(local_da.boundary.distance(zone)))
        else:
            clearance_samples.append(0.0)
            tight_lanes += 1
    clr = np.array(clearance_samples) if clearance_samples else np.array([99.0])
    print(f"[{time.time()-t0:.0f}s] P6 clearance done", flush=True)

    report = {
        "map": map_name,
        "eps_m": eps_m,
        "near_lane_m": near_lane_m,
        "P1": {
            "da_boundary_len_m": da_boundary_len,
            "type3_len_m": b3_total_len,
            "type3_entities": len(b3_lines),
            "covered_len_m": covered_len,
            "gap_full_len_m": gap_full_len,
            "gap_full_fraction": gap_full_len / da_boundary_len if da_boundary_len else None,
            "gap_near_lane_len_m": gap_near_len,
            "gap_near_lane_fraction": gap_near_len / da_boundary_len if da_boundary_len else None,
        },
        "P1b": {
            "ring_vertex_dist_to_b3": {
                "n": int(len(d_all)),
                "p50": float(np.percentile(d_all, 50)),
                "p90": float(np.percentile(d_all, 90)),
                "max": float(np.max(d_all)),
            },
        },
        "P2": {
            "variant_full": {"entities": len(gap_full_entities),
                             "vertices": int(sum(len(xy) for xy in gap_full_entities))},
            "variant_near_lane": {"entities": len(gap_near_entities),
                                  "vertices": int(sum(len(xy) for xy in gap_near_entities))},
        },
        "P3": {
            "n_lanes": len(lanes),
            "baseline_total_m": base_total,
            "baseline_outside_da_m": base_out,
            "baseline_outside_da_fraction": base_out / base_total if base_total else None,
            "baseline_outside_da_gt05_m": base_out05,
            "baseline_outside_da_gt05_fraction": base_out05 / base_total if base_total else None,
            "lanes_with_gt1m_deep_out": lanes_deep,
        },
        "P4": {
            "surface_total_m2": surf_total,
            "surface_outside_da_m2": surf_out,
            "surface_outside_da_fraction": surf_out / surf_total if surf_total else None,
        },
        "P6": {
            "n_lanes_measured": int(len(clr)),
            "occupation_zone_outside_da": tight_lanes,
            "clearance_p1_m": float(np.percentile(clr, 1)),
            "clearance_p5_m": float(np.percentile(clr, 5)),
            "clearance_p50_m": float(np.percentile(clr, 50)),
            "clearance_min_m": float(np.min(clr)),
            "note": "余量 = DA 边界到 lane 占用区（基线±width+1m）的最短距；0 = 占用区已出 DA；栅栏贴边界时余量即跟车触发余量",
        },
        "P5": {
            "cell_cap": 64,
            "old_max_cell_load": old_max,
            "variant_full_max_cell_load": full_max,
            "variant_near_max_cell_load": near_max,
            "old_total_load": old_sum,
            "variant_full_total_load": full_sum,
            "variant_near_total_load": near_sum,
        },
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--map-version", default="nuplan-maps-v1.0")
    ap.add_argument("--eps", type=float, default=1.0, help="type-3 覆盖判定距离（m）")
    ap.add_argument("--near-lane", type=float, default=5.0, help="变体 B 的 lane 邻近阈值（m）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = probe(args.map, args.maps_root, args.map_version, eps_m=args.eps, near_lane_m=args.near_lane)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
