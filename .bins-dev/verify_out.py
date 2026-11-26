"""bins-fix independent re-verification of the rebuilt bins. Deliberately does NOT import
t7_rebuild_bins: only mirror_map_bin (file format) + the kernel binding. Read-only on sources.
Usage: verify_out.py <out_dir> <src_dir_or_file> ... <src_dir_or_file>   (source found by file name)"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data_utils.mirror_map_bin as mbin  # noqa: E402
from pufferlib.ocean.drive import binding  # noqa: E402

# verbatim from the lane task, step 3 (b)
PRELOAD_KWARGS = dict(
    use_neighbor_cache=True,
    obs_lane_stride=2,
    obs_boundary_stride=1,
    obs_stride_merge_segments=True,
    obs_range_road_front_m=200.0,
    obs_range_road_behind_m=60.0,
    obs_range_road_side_m=50.0,
)


def is_lane(t):
    return 0 <= t <= 9


out_dir = Path(sys.argv[1])
srcs = {}
for a in sys.argv[2:]:
    p = Path(a)
    if p.is_dir():
        for q in p.glob("*.bin"):
            srcs[q.name] = q
    else:
        srcs[p.name] = p

results = {}
for out in sorted(out_dir.glob("*.bin")):
    src = srcs.get(out.name)
    if src is None:
        print(json.dumps({"bin": out.name, "error": "no source given"}))
        continue
    t0 = time.time()
    s, o = mbin.read_bin(src), mbin.read_bin(out)
    s_lanes = [r for r in s["roads"] if is_lane(r["type"])]
    o_lanes = [r for r in o["roads"] if is_lane(r["type"])]
    lim_equal = sum(1 for a, b in zip(s_lanes, o_lanes) if a["speed_limit"] == b["speed_limit"])
    geom_equal = sum(
        1 for a, b in zip(s_lanes, o_lanes)
        if a["x"] == b["x"] and a["y"] == b["y"] and a["entry_lanes"] == b["entry_lanes"] and a["exit_lanes"] == b["exit_lanes"]
    )
    t1 = time.time()
    value, error = None, None
    try:
        value = binding.map_cache_preload(map_files=[str(out.resolve())], **PRELOAD_KWARGS)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    preload_seconds = round(time.time() - t1, 2)
    try:
        binding.map_cache_release(map_files=[str(out.resolve())], **PRELOAD_KWARGS)
    except BaseException as exc:
        error = error or f"release {type(exc).__name__}: {exc}"
    res = {
        "source": str(src),
        "output": str(out),
        "has_zone_section": o["has_zone_section"],
        "has_phase_section": o["has_phase_section"],
        "has_width_section": o["has_width_section"],
        "drive_lanes_src/out": f"{len(s_lanes)}/{len(o_lanes)}",
        "type2_lanes_src/out": f"{sum(1 for r in s['roads'] if r['type'] == 2)}/{sum(1 for r in o['roads'] if r['type'] == 2)}",
        "speed_limit_equal_in_order": f"{lim_equal}/{len(s_lanes)}",
        "lane_xy_connectivity_equal_in_order": f"{geom_equal}/{len(s_lanes)}",
        "drive_lanes_with_zone_ge0": f"{sum(1 for r in o_lanes if r['speed_zone_idx'] >= 0)}/{len(o_lanes)}",
        "src_zone_section": s["has_zone_section"],
        "src_lanes_with_zone_ge0": f"{sum(1 for r in s_lanes if r['speed_zone_idx'] >= 0)}/{len(s_lanes)}",
        "lane_graph_n_src/out": f"{s['lane_graph']['n']}/{o['lane_graph']['n']}",
        "road_elements_src/out": f"{len(s['roads'])}/{len(o['roads'])}",
        "preload_returned": value,
        "preload_error": error,
        "preload_kwargs": PRELOAD_KWARGS,
        "preload_seconds": preload_seconds,
        "seconds_total": round(time.time() - t0, 2),
    }
    res["passed"] = bool(
        res["has_zone_section"] is True
        and len(s_lanes) == len(o_lanes)
        and res["speed_limit_equal_in_order"] == f"{len(s_lanes)}/{len(s_lanes)}"
        and res["drive_lanes_with_zone_ge0"] == f"{len(o_lanes)}/{len(o_lanes)}"
        and value == 1
        and error is None
    )
    results[out.name] = res
    print(json.dumps({out.name: res}, ensure_ascii=False), flush=True)

path = out_dir / "verify_independent.json"
path.write_text(json.dumps({"gates": "read_bin + binding.map_cache_preload (lane task step 3 a/b), code path independent of scripts/t7_rebuild_bins.py",
                            "all_passed": bool(results) and all(r["passed"] for r in results.values()), "bins": results},
                           indent=1, ensure_ascii=False) + "\n")
print(f"verify_independent.json all_passed={all(r['passed'] for r in results.values())} n={len(results)}")
