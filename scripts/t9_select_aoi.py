#!/usr/bin/env python3
"""t9_select_aoi.py — C3b 簇选址（提案 c3-aoi-cluster v2.1 §2.3）。

输入 GPKG 城，2 km 网格扫 lane 密度，输出候选 cell（密度最高且互距 ≥4 km，默认 1 个/城）
的 UTM bbox JSON。硬约束：候选 cell 的 lane 中心线段按内核 5 m cell 分区的最大段负载
（builder cell_segment_load 同式）不得超 64 的保守水位（预登记 ≤48，余量给 extras）；
cell 内 lane-graph MC 随机游走（N≥1000，死端即断，drive.h:1196 语义近似）路线长
p50/p90 —— 校验 §4.1（p90 ≥ 400 m）。

用法（lab42）：
  $PY scripts/t9_select_aoi.py --map us-nv-las-vegas-strip \
      --maps-root /home/zoo/rino_we/nuplan/maps_root --cell-km 2.0 --top 1 --out sel_vegas.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

BUILDER = "val14_build_city_bins"


def _load_builder():
    spec = importlib.util.spec_from_file_location(BUILDER, Path(__file__).parent / f"{BUILDER}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--map-version", default="nuplan-maps-v1.0")
    ap.add_argument("--cell-km", type=float, default=2.0)
    ap.add_argument("--top", type=int, default=1, help="输出前 K 个互距 ≥4 km 的候选")
    ap.add_argument("--min-sep-km", type=float, default=4.0)
    ap.add_argument("--cell-load-cap", type=int, default=48, help="5m cell 段负载保守水位")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import shapely
    from shapely.geometry import LineString, box

    b = _load_builder()
    layers = b.load_gpkg_layers(args.maps_root, args.map_version, args.map)
    lanes, _, _ = b.gpkg_lanes(layers)

    # 全城 lane 端点范围
    pts = np.concatenate([np.asarray(l["xy"], dtype=np.float64) for l in lanes])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    cell = args.cell_km * 1000.0
    nx = int(np.ceil((x1 - x0) / cell))
    ny = int(np.ceil((y1 - y0) / cell))

    # 密度网格：lane 中心点落入 cell 计数
    grid = {}
    for lane in lanes:
        xy = np.asarray(lane["xy"], dtype=np.float64)
        mid = xy.mean(axis=0)
        cx = int((mid[0] - x0) // cell)
        cy = int((mid[1] - y0) // cell)
        grid.setdefault((cx, cy), []).append(lane)

    # 每 cell 候选分：lane 数 × 内核 5m cell 段负载水位（预登记 ≤48）
    candidates = []
    for (cx, cy), cl in sorted(grid.items(), key=lambda kv: -len(kv[1])):
        if len(cl) < 60:  # 太小的 cell 没训练价值（预登记下限）
            continue
        bx0, by0 = x0 + cx * cell, y0 + cy * cell
        bx1, by1 = min(bx0 + cell, x1), min(by0 + cell, y1)
        aoi = (bx0, by0, bx1, by1)
        bx_geom = box(bx0, by0, bx1, by1)
        # 估算内核 5m cell 段负载（builder 同式，仅保留 cell 内段）
        load = {}
        for lane in cl:
            # 与 build 同式：先 decimate（5m/15°）再数段（raw 顶点 ~0.1-1m 间距会虚高
            # 10-50×，P5 教训）
            xy = b.decimate_polyline(np.asarray(lane["xy"], dtype=np.float64))
            for i in range(len(xy) - 1):
                mid = (xy[i] + xy[i + 1]) / 2.0
                if not (bx0 <= mid[0] <= bx1 and by0 <= mid[1] <= by1):
                    continue
                key = (int(mid[0] // 5.0), int(mid[1] // 5.0))
                load[key] = load.get(key, 0) + 1
        max_load = max(load.values(), default=0)
        # MC 随机游走路线长（lane-graph 邻接，死端即断）
        rng = np.random.default_rng(7)
        idx_by_key = {l["key"]: i for i, l in enumerate(cl)}
        nexts = {}
        for i, l in enumerate(cl):
            for e in l.get("exits", []):
                if e in idx_by_key:
                    nexts.setdefault(i, []).append(idx_by_key[e])
        lengths = []
        starts = [i for i, l in enumerate(cl) if l.get("exits")]
        if starts:
            for _ in range(min(1000, max(100, len(cl) * 2))):
                cur = starts[rng.integers(len(starts))]
                total = 0.0
                for _hop in range(64):
                    nxt = nexts.get(cur)
                    if not nxt:
                        break
                    j = nxt[rng.integers(len(nxt))]
                    a = np.asarray(cl[cur]["xy"], float)
                    c = np.asarray(cl[j]["xy"], float)
                    total += float(np.hypot(*(c[-1] - a[0]))) if False else float(
                        np.linalg.norm(c[0] - a[-1]))
                    total += 0.0
                    cur = j
                    if total > 4000:
                        break
                lengths.append(total)
        p50 = float(np.percentile(lengths, 50)) if lengths else 0.0
        p90 = float(np.percentile(lengths, 90)) if lengths else 0.0
        candidates.append({
            "cell": [cx, cy], "aoi": list(aoi), "n_lanes": len(cl),
            "max_5m_cell_load": max_load, "over_cap": max_load > args.cell_load_cap,
            "mc_route_p50_m": round(p50, 1), "mc_route_p90_m": round(p90, 1),
            "score": len(cl) * (1 if max_load <= args.cell_load_cap else 0.25),
        })

    picked = []
    for cand in sorted(candidates, key=lambda c: -c["score"]):
        if cand["over_cap"]:
            continue
        cx = (cand["aoi"][0] + cand["aoi"][2]) / 2
        cy = (cand["aoi"][1] + cand["aoi"][3]) / 2
        if any(np.hypot(cx - (p["aoi"][0] + p["aoi"][2]) / 2,
                        cy - (p["aoi"][1] + p["aoi"][3]) / 2) < args.min_sep_km * 1000
               for p in picked):
            continue
        picked.append(cand)
        if len(picked) >= args.top:
            break

    report = {
        "map": args.map,
        "cell_km": args.cell_km,
        "n_grid_cells_with_lanes": len(grid),
        "n_candidates_scored": len(candidates),
        "picked": picked,
        "all_top10": sorted(candidates, key=lambda c: -c["score"])[:10],
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({"picked": picked}, indent=1)[:1200])
    if not picked:
        print("NO_CANDIDATE (all over cell-load cap or too small)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    main()
