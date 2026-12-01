#!/usr/bin/env python3
"""t9_probe_profile.py — 找 t9_da_gap_probe v2 的热点：分段计时 + 子集。只读。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

spec = importlib.util.spec_from_file_location("val14_build_city_bins", Path(__file__).parent / "val14_build_city_bins.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

import numpy as np
import shapely
from shapely.ops import unary_union
from shapely import STRtree

t0 = time.time()


def tick(label):
    print(f"[{time.time()-t0:7.1f}s] {label}", flush=True)


maps_root = "/home/zoo/rino_we/nuplan/maps_root"
layers = b.load_gpkg_layers(maps_root, "nuplan-maps-v1.0", "us-nv-las-vegas-strip")
tick("layers")
lanes, _, _ = b.gpkg_lanes(layers)
extra_roads = b.gpkg_extra_roads(layers)
tick(f"lanes={len(lanes)} extras")

from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
import pandas as pd

maps_db = GPKGMapsDB(map_root=maps_root, map_version="nuplan-maps-v1.0")
frames = [maps_db.load_vector_layer("us-nv-las-vegas-strip", l)
          for l in ("road_segments", "intersections", "generic_drivable_areas", "carpark_areas")]
da_parts = [g for g in pd.concat(frames).geometry if g is not None]
tick(f"da_parts rows={len(da_parts)}")
da_union = unary_union(da_parts)
tick(f"da_union type={da_union.geom_type}")
da_polys = list(da_union.geoms) if hasattr(da_union, "geoms") else [da_union]
tick(f"da_polys={len(da_polys)}")
rings = []
for poly in da_polys:
    rings.append(shapely.LineString(poly.exterior))
    for hole in poly.interiors:
        rings.append(shapely.LineString(hole))
nv = sum(len(r.coords) for r in rings)
tick(f"rings={len(rings)} total_vertices={nv} total_len={sum(r.length for r in rings)/1000:.1f}km")

b3_lines = [shapely.LineString(np.asarray(r["xy"], dtype=np.float64))
            for r in extra_roads if r["type"] == 21]
b3_tree = STRtree(b3_lines)
tick(f"b3={len(b3_lines)}")

# --- hotspot A: per-ring dwithin + difference on first 50 rings ---
tA = time.time()
for i, ring in enumerate(rings[:50]):
    cand_idx = b3_tree.query(ring, predicate="dwithin", distance=1.0)
    cand = [b3_lines[j] for j in cand_idx]
    if cand:
        lb3 = unary_union(cand)
        gap = ring.difference(lb3.buffer(1.0))
print(f"[hotspotA] 50 rings took {time.time()-tA:.1f}s -> full {len(rings)} est {(time.time()-tA)*len(rings)/50:.0f}s", flush=True)

# --- hotspot B: query_nearest on ring vertices (first 10 rings) ---
tB = time.time()
for ring in rings[:10]:
    pts = shapely.points(np.asarray(ring.coords))
    ii = b3_tree.query_nearest(pts, all_matches=False, return_distance=True)
print(f"[hotspotB] 10 rings nearest took {time.time()-tB:.1f}s -> full est {(time.time()-tB)*len(rings)/10:.0f}s", flush=True)

# --- hotspot C: per-lane local difference on first 100 lanes ---
da_poly_tree = STRtree(da_polys)
tC = time.time()
for lane in lanes[:100]:
    line = shapely.LineString(lane["xy"])
    ci = da_poly_tree.query(line.buffer(50.0))
    local_da = unary_union([da_polys[j] for j in ci])
    out = line.difference(local_da)
    deep = line.difference(local_da.buffer(0.5))
    width = float(lane.get("width", b.FALLBACK_LANE_WIDTH_M))
    surface = line.buffer(width / 2.0)
    so = surface.difference(local_da)
print(f"[hotspotC] 100 lanes took {time.time()-tC:.1f}s -> full {len(lanes)} est {(time.time()-tC)*len(lanes)/100:.0f}s", flush=True)

# --- hotspot D: gap buffer + surf query on ring gaps (first 50) ---
lane_surfaces = []
for lane in lanes:
    line = shapely.LineString(lane["xy"])
    width = float(lane.get("width", b.FALLBACK_LANE_WIDTH_M))
    width = min(max(width, b.MIN_LANE_WIDTH_M), b.MAX_LANE_WIDTH_M)
    lane_surfaces.append(line.buffer(width / 2.0))
tick("lane_surfaces built")
surf_tree = STRtree(lane_surfaces)
tD = time.time()
for i, ring in enumerate(rings[:50]):
    cand_idx = b3_tree.query(ring, predicate="dwithin", distance=1.0)
    cand = [b3_lines[j] for j in cand_idx]
    gap = ring.difference(unary_union(cand).buffer(1.0)) if cand else ring
    if gap.is_empty:
        continue
    gi = surf_tree.query(gap.buffer(5.0))
print(f"[hotspotD] 50 rings gap-buffer+query took {time.time()-tD:.1f}s", flush=True)
print("PROFILE DONE", flush=True)
