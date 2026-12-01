#!/usr/bin/env python3
"""t9_fence_continuity.py — 机制门①：静态栅栏连续性（与策略无关，从最终 bin 离线算）。

判定（提案 v2.1 §3 门①）：DA 并集边界上，距 bin 内任何 type-21 线 > R（= margin+0.25 m）
的弧长占比 ≤ 1%（逐城）。R 覆盖 decimate 弦偏差（0.16-0.33 m）与 margin 外推。

bin 侧 type-21 = 原始 type-3 路沿线 + da_clip_edge 栅栏（都进 bin）。坐标：bin 帧 -> UTM
用 fingerprint 的 origin_mean_xy（lanes 未变，origin 与官方 bin 相同，字节回归已证）。

用法（lab42）：
  $PY scripts/t9_fence_continuity.py --map us-nv-las-vegas-strip \
      --bin $R/artifacts/val14/bins_da/nuplan__us-nv-las-vegas-strip.bin \
      --fingerprint <同 bin 的 .fingerprint.json> \
      --maps-root /home/zoo/rino_we/nuplan/maps_root --margin 0.5 --out fence_cont_vegas.json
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
    ap.add_argument("--bin", required=True)
    ap.add_argument("--fingerprint", required=True)
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--map-version", default="nuplan-maps-v1.0")
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.01, help="未覆盖弧长占比门（1%）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import shapely
    from shapely import STRtree
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_utils"))
    from mirror_map_bin import read_bin

    b = _load_builder()
    fp = json.loads(Path(args.fingerprint).read_text())
    ox, oy = fp["origin_mean_xy"]

    bin_roads = read_bin(Path(args.bin))["roads"]
    t21 = [r for r in bin_roads if r["type"] == 21]
    fence_lines = []
    for r in t21:
        xy = np.stack([np.asarray(r["x"], dtype=np.float64), np.asarray(r["y"], dtype=np.float64)], axis=1)
        if len(xy) < 2:
            continue
        fence_lines.append(LineString(xy + np.array([ox, oy])))
    tree = STRtree(fence_lines) if fence_lines else None
    R = args.margin + 0.25

    da_geoms = b._load_da_geoms(args.maps_root, args.map_version, args.map)
    da_union = unary_union(da_geoms)
    da_polys = list(da_union.geoms) if hasattr(da_union, "geoms") else [da_union]

    total = 0.0
    covered = 0.0
    worst_runs = []
    for poly in da_polys:
        for ring in [poly.exterior] + list(poly.interiors):
            xy = np.asarray(ring.coords, dtype=np.float64)
            if len(xy) < 4:
                continue
            for piece_xy in b._split_ring_xy(xy):
                piece = LineString(piece_xy)
                total += piece.length
                if tree is None:
                    worst_runs.append((piece.length, piece.centroid.x, piece.centroid.y))
                    continue
                try:
                    cand = tree.query(piece, predicate="dwithin", distance=R)
                except TypeError:
                    cand = tree.query(piece.buffer(R))
                if len(cand):
                    covered += piece.length
                else:
                    worst_runs.append((piece.length, piece.centroid.x, piece.centroid.y))

    uncovered_frac = (total - covered) / total if total else 0.0
    report = {
        "map": args.map,
        "bin": str(args.bin),
        "n_type21_in_bin": len(fence_lines),
        "R_m": R,
        "da_boundary_len_m": total,
        "covered_len_m": covered,
        "uncovered_len_m": total - covered,
        "uncovered_fraction": uncovered_frac,
        "threshold": args.threshold,
        "verdict": "PASS" if uncovered_frac <= args.threshold else "FAIL",
        "worst_uncovered_runs_top5": [
            {"len_m": float(l), "cx": float(x), "cy": float(y)} for l, x, y in sorted(worst_runs, reverse=True)[:5]
        ],
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
