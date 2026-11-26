"""Linyi pure-map bins (scripts/t7_build_linyi_bins.py): clustering contract + validation gates.

Three things are pinned, each against a statement of the contract that is independent of the
script's own arithmetic:

  1. cluster_bags -- a COMPLETE and EXCLUSIVE partition (every bag in exactly one cluster) whose
     cluster bbox + margin on each side stays <= max_side_m; deterministic; a bag too large for any
     compliant cluster is rejected instead of silently violating the cap.
  2. lanes_in_aoi / load_group_bags -- must equal the legacy G1 definitions they accelerate: the
     AOI predicate of g1_apollo_map_to_bin.merge_tiles on a hand-encoded protobuf tile, and the
     union bbox of g1_apollo_map_to_bin.aoi_from_bags on a synthetic pose/matched fixture.
  3. validate_bin -- pass path (the repo's CARLA Town01 bin, tiny smoke) and reject paths (missing
     file, kernel cell-cap overflow = the gate that blocked boston, too few drive lanes).

Kernel fixture for the reject path: 70 two-point lanes stacked inside one 5 m grid cell contribute
70 segments there, one over MAX_ENTITIES_PER_CELL (64, drive/constants.h), so the kernel refuses to
build the grid at map_cache_preload time. The builder cannot produce such a bin itself (it thins to
the cap), hence cell_cap=None.

The validator needs the in-repo kernel (.so) like the other drive unit tests.
"""

import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

_SCRIPT = REPO_ROOT / "scripts" / "t7_build_linyi_bins.py"
_spec = importlib.util.spec_from_file_location("t7_build_linyi_bins", _SCRIPT)
t7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t7)

from scripts.g1_apollo_map_to_bin import aoi_from_bags, merge_tiles  # noqa: E402
from scripts.val14_build_city_bins import build_city_bin  # noqa: E402

CARLA_TOWN01 = REPO_ROOT / "pufferlib" / "resources" / "drive" / "binaries" / "carla" / "opendrive__Town01.bin"
MAP = "7235_huolalalinyi-1588"


# --------------------------------------------------------------------------- helpers --
def _box(x, y, dx=0.0, dy=0.0):
    """Bag pose bbox (xmin, ymin, xmax, ymax) -- real bags are 0-20 m boxes."""
    return (float(x), float(y), float(x + dx), float(y + dy))


def _scatter(seed, n, span=4000.0):
    rng = np.random.default_rng(seed)
    return [_box(x, y, 4.0, 3.0) for x, y in rng.uniform(0.0, span, size=(n, 2))]


def _lane(key, x0, y0, x1, y1, speed_limit=11.1):
    return {"key": key, "xy": np.array([[x0, y0], [x1, y1]], dtype=np.float64),
            "speed_limit": speed_limit, "exits": []}


def _write_bin(path, elements, cell_cap=64):
    return build_city_bin(elements, [], path, scenario_id=path.stem, decimate=True, cell_cap=cell_cap)


# ------------------------------------------------------------- protobuf tile writer --
# Minimal wire format, enough for g1_apollo_map.parse_block: Map{4: Lane{1: Id{1: str},
# 2: Curve{1: Point{1: x f64, 2: y f64}}, 6: speed_limit f64}} (the vendor's flattened Curve).
def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _len_field(num, payload):
    return _varint((num << 3) | 2) + _varint(len(payload)) + payload


def _dbl_field(num, x):
    return _varint((num << 3) | 1) + struct.pack("<d", x)


def _point(x, y):
    return _dbl_field(1, x) + _dbl_field(2, y)


def _tile_bytes(lanes):
    tile = bytearray()
    for lane_id, pts, limit in lanes:
        lane = _len_field(1, _len_field(1, lane_id.encode()))
        lane += _len_field(2, b"".join(_len_field(1, _point(x, y)) for x, y in pts))
        tile += _len_field(4, lane + _dbl_field(6, limit))
    return bytes(tile)


# AOI (100, 100, 200, 200); with margin 10 the kept box is [90, 210] x [90, 210].
AOI = (100.0, 100.0, 200.0, 200.0)
TILE_LANES = [
    ("L_in", [(110.0, 110.0), (190.0, 120.0)], 11.1),          # every vertex inside the AOI
    ("L_out", [(300.0, 300.0), (310.0, 300.0)], 11.1),        # fully outside
    ("L_straddle", [(205.0, 150.0), (400.0, 150.0)], 4.2),     # one vertex inside the margin ring
    ("L_touch", [(90.0, 150.0), (80.0, 150.0)], 4.2),          # a vertex exactly on the box edge
    ("L_edge_out", [(89.9, 150.0), (80.0, 150.0)], 11.1),      # just outside the box edge
]


# ------------------------------------------------------------------ load_group_bags --
def _write_pose_fixture(tmp_path):
    poses = [
        {"bag": "b_ok", "xmin": 10.0, "ymin": 20.0, "xmax": 12.0, "ymax": 23.0},
        {"bag": "b_ok2", "xmin": 50.0, "ymin": 60.0, "xmax": 51.0, "ymax": 62.0},
        {"bag": "b_err", "err": "no localization"},
    ]
    rows = [
        ("b_ok", MAP), ("b_err", MAP), ("b_nopose", MAP), ("b_other", "some_other_map"),
        ("b_ok", MAP),  # same bag listed twice: one bag, one cluster
        ("b_ok2", MAP),
    ]
    pose_path, matched_path = tmp_path / "bag_pose.json", tmp_path / "matched.tsv"
    pose_path.write_text(json.dumps(poses))
    matched_path.write_text(
        "bag\tcar\tdate\tduration_s\tmap\n"
        + "".join(f"{bag}\tcar1\t20260101\t20\t{m}\n" for bag, m in rows)
    )
    return pose_path, matched_path


def test_load_group_bags_selects_the_map_group_once_each(tmp_path):
    pose_path, matched_path = _write_pose_fixture(tmp_path)
    bags, counts = t7.load_group_bags(pose_path, matched_path, MAP)
    assert [b["bag"] for b in bags] == ["b_ok", "b_ok2"]
    assert bags[0]["bbox"] == (10.0, 20.0, 12.0, 23.0)
    assert counts == {"matched_rows": 5, "skipped_no_pose": 1, "skipped_pose_err": 1, "duplicate_rows": 1}


def test_bbox_union_matches_the_legacy_aoi_reader(tmp_path):
    pose_path, matched_path = _write_pose_fixture(tmp_path)
    bags, _ = t7.load_group_bags(pose_path, matched_path, MAP)
    legacy = aoi_from_bags(str(pose_path), str(matched_path), MAP, bags=[b["bag"] for b in bags])
    assert t7.bbox_union(b["bbox"] for b in bags) == legacy[:4]
    # The legacy 5th value counts matched ROWS without dedupe (b_ok is listed twice: 3), not
    # bags (2) -- it is the reason load_group_bags exists, so it is not compared with len(bags).
    assert legacy[4] == 3 and len(bags) == 2


# ---------------------------------------------------------------------- cluster_bags --
def test_cluster_bags_keeps_separated_groups_apart_and_outliers_alone():
    group_a = [_box(0, 0, 5, 5), _box(20, 30, 5, 5), _box(60, 10), _box(80, 70, 3, 3)]
    group_b = [_box(5000, 0, 5, 5), _box(5040, 20), _box(5080, 60, 5, 5)]
    group_c = [_box(0, 5000), _box(60, 5060, 4, 4)]
    outlier = [_box(20000, 20000)]
    boxes = group_a + group_b + group_c + outlier
    assert t7.cluster_bags(boxes, margin_m=300.0, max_side_m=1200.0) == [[0, 1, 2, 3], [4, 5, 6], [7, 8], [9]]


@pytest.mark.parametrize("seed", [0, 1, 2, 7, 42])
def test_cluster_bags_is_a_complete_exclusive_partition_within_the_size_cap(seed):
    boxes = _scatter(seed, 300) + [_box(30000, 0), _box(0, 30000)]
    margin, max_side = 300.0, 1200.0
    clusters = t7.cluster_bags(boxes, margin, max_side)
    flat = [i for c in clusters for i in c]
    assert sorted(flat) == list(range(len(boxes)))  # complete: every bag placed
    assert len(flat) == len(set(flat))  # exclusive: no bag twice
    assert all(c for c in clusters)  # no empty cluster
    for members in clusters:
        bbox = t7.bbox_union(boxes[i] for i in members)
        side = (bbox[2] - bbox[0] + 2 * margin, bbox[3] - bbox[1] + 2 * margin)
        assert side[0] <= max_side and side[1] <= max_side, (members, side)


def test_cluster_bags_size_cap_is_inclusive_on_both_axes():
    assert t7.cluster_bags([_box(0, 0), _box(600, 0)], 300.0, 1200.0) == [[0, 1]]  # 600 + 2x300 = 1200
    assert t7.cluster_bags([_box(0, 0), _box(600.5, 0)], 300.0, 1200.0) == [[0], [1]]  # 0.5 m over
    assert t7.cluster_bags([_box(0, 0), _box(0, 600)], 300.0, 1200.0) == [[0, 1]]
    assert t7.cluster_bags([_box(0, 0), _box(0, 600.5)], 300.0, 1200.0) == [[0], [1]]


def test_cluster_bags_merges_only_while_the_whole_cluster_still_fits():
    row = [_box(0, 0), _box(300, 0), _box(600, 0)]  # three collinear bags, 300 m apart
    assert t7.cluster_bags(row, 300.0, 1200.0) == [[0, 1, 2]]  # union 600 m = cap
    assert t7.cluster_bags(row, 0.0, 300.0) == [[0, 1], [2]]  # cap 300 m: the third bag no longer fits


def test_cluster_bags_is_deterministic_and_order_preserving():
    boxes = _scatter(3, 80)
    first = t7.cluster_bags(boxes, 300.0, 1200.0)
    assert first == t7.cluster_bags(boxes, 300.0, 1200.0)
    assert first == [sorted(c) for c in first]
    assert [c[0] for c in first] == sorted(c[0] for c in first)


def test_cluster_bags_empty_input_gives_no_clusters():
    assert t7.cluster_bags([], 300.0, 1200.0) == []


def test_cluster_bags_rejects_inputs_that_cannot_honor_the_cap():
    with pytest.raises(ValueError):
        t7.cluster_bags([_box(0, 0, 601, 0)], 300.0, 1200.0)  # one bag wider than any compliant cluster
    with pytest.raises(ValueError):
        t7.cluster_bags([_box(0, 0)], 600.0, 1200.0)  # margins alone exhaust the side
    with pytest.raises(ValueError):
        t7.cluster_bags([_box(float("nan"), 0)], 300.0, 1200.0)


# --------------------------------------------------------------------- lanes_in_aoi --
def test_lanes_in_aoi_equals_the_legacy_merge_tiles_predicate(tmp_path):
    (tmp_path / "tile0.bin").write_bytes(_tile_bytes(TILE_LANES))
    all_lanes, _ = merge_tiles(tmp_path, 10.0, aoi=None)
    legacy, _ = merge_tiles(tmp_path, 10.0, aoi=AOI)
    assert len(all_lanes) == len(TILE_LANES)
    assert list(legacy.keys()) == ["L_in", "L_straddle", "L_touch"]  # the legacy filter itself
    assert t7.lanes_in_aoi(t7.lane_point_index(all_lanes), AOI, 10.0) == list(legacy.keys())
    assert t7.lanes_in_aoi(t7.lane_point_index(all_lanes), AOI, 0.0) == ["L_in"]  # margin off: AOI only


# ------------------------------------------------------------------ select_clusters --
def _record(cluster, n_bags, drive_lanes):
    return {"cluster": cluster, "n_bags": n_bags, "drive_lanes": drive_lanes, "bags": [f"b{cluster}_{i}" for i in range(n_bags)],
            "bag_bbox": [0.0, 0.0, 100.0, 100.0]}


def test_select_clusters_ranks_abandons_and_defers():
    records = [_record(0, 1, 100), _record(1, 5, 1200), _record(2, 3, 900), _record(3, 5, 1500), _record(4, 2, 799)]
    selected, abandoned, deferred = t7.select_clusters(records, min_lanes=800, max_bins=2)
    assert [r["cluster"] for r in selected] == [3, 1]  # most bags first, then more lanes
    assert [r["rank"] for r in selected] == [1, 2]
    assert [r["cluster"] for r in abandoned] == [0, 4]  # under 800 lanes, input order
    assert all("800" in r["reason"] for r in abandoned)
    assert [r["cluster"] for r in deferred] == [2]  # qualifies, but beyond --max-bins
    assert "max-bins" in deferred[0]["reason"]


# ------------------------------------------------------------------ validation gates --
@pytest.fixture(scope="module")
def micro_bin(tmp_path_factory):
    path = tmp_path_factory.mktemp("micro") / "micro.bin"
    _write_bin(path, [_lane("L1", 0, 10, 20, 10), _lane("L2", 20, 10, 40, 10), {"type": 21, "xy": np.array([[0.0, 12.0], [40.0, 12.0]])}])
    return path


@pytest.fixture(scope="module")
def cap_overflow_bin(tmp_path_factory):
    path = tmp_path_factory.mktemp("cap") / "cap_overflow.bin"
    elements = [_lane(f"L{k:03d}", 0.0, 0.01 * k, 3.0, 0.01 * k) for k in range(70)]
    _write_bin(path, elements, cell_cap=None)
    return path


def test_check_read_bin_pass_and_reject_paths(micro_bin, tmp_path):
    ok = t7.check_read_bin(micro_bin, min_lanes=2)
    assert ok["ok"] and ok["reasons"] == []
    assert ok["drive_lanes"] == 2 and ok["other_roads"] == 1  # the road edge is not a drive lane
    assert ok["speed_limit_covered"] == 2 and ok["speed_limit_coverage"] == 1.0
    assert ok["lane_graph_n"] == 2

    partial = tmp_path / "partial.bin"
    _write_bin(partial, [_lane("A", 0, 0, 100, 0, speed_limit=None), _lane("B", 0, 5, 100, 5)])
    stats = t7.check_read_bin(partial, min_lanes=2)
    assert stats["ok"] and stats["speed_limit_covered"] == 1 and stats["speed_limit_coverage"] == 0.5

    too_small = t7.check_read_bin(micro_bin, min_lanes=800)
    assert not too_small["ok"] and "800" in too_small["reasons"][0]

    missing = t7.check_read_bin(tmp_path / "nope.bin", min_lanes=1)
    assert not missing["ok"] and "FileNotFoundError" in missing["reasons"][0]


def test_check_preload_accepts_a_valid_bin_and_rejects_missing_and_cell_cap_overflow(micro_bin, cap_overflow_bin, tmp_path):
    ok = t7.check_preload(micro_bin)
    assert ok["ok"] and ok["cached"] >= 1  # the kernel's map-cache entry count after the build
    missing = t7.check_preload(tmp_path / "nope.bin")
    assert missing["ok"] is False and "map_cache_preload" in missing["error"]
    overflow = t7.check_preload(cap_overflow_bin)
    assert overflow["ok"] is False and "map_cache_preload" in overflow["error"]


def test_validate_bin_passes_a_trainable_bin_end_to_end():
    result = t7.validate_bin(CARLA_TOWN01, min_lanes=1, num_agents=8, steps=3, seed=0)
    assert result["passed"], result
    assert set(result["checks"]) == {"read_bin", "preload", "smoke"}
    smoke = result["checks"]["smoke"]
    assert smoke["ok"] and smoke["steps_run"] >= 3 and smoke["obs_finite"] and smoke["reward_finite"]
    assert smoke["first_episode"]["n"] >= 1  # the kernel's episode log reached the smoke
    assert 0.0 <= smoke["first_episode"]["spawn_failed"] <= 1.0
    assert smoke["first_episode"]["spawn_reject_offroad"] >= 0.0
    assert set(smoke["env_overrides"]) == {"map_dir", "num_maps", "num_agents", "speed_limit_random_prob"}


def test_validate_in_subprocess_runs_with_cuda_visible_devices_already_set(tmp_path, monkeypatch):
    # The lab42 lane overlay exports CUDA_VISIBLE_DEVICES (empty). The validator child must
    # override that key, not collide with it: dict(**os.environ, CUDA_VISIBLE_DEVICES="") raised
    # TypeError there on the first real run (lab42 log logs/build_max1.log, 2026-11-26 23:13:23).
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    args = argparse.Namespace(min_lanes=1, num_agents=4, smoke_steps=3, smoke_seed=0,
                              validate_timeout_s=600.0)
    result_path = tmp_path / "micro.validate.json"
    result = t7.validate_in_subprocess(CARLA_TOWN01, result_path, args)  # the trainable bin: all 3 gates must run
    assert result["passed"], result
    assert result["validator"]["rc"] == 0 and isinstance(result["validator"]["kernel_errors"], list)
    assert result["checks"]["smoke"]["steps_run"] >= 3
    assert json.loads(result_path.read_text())["validator"]["rc"] == 0  # verdict written on disk
    assert not (CARLA_TOWN01.parent / "opendrive__Town01.validate.json").exists()  # verdict lands in --result


def test_validate_bin_rejects_each_gate(micro_bin, cap_overflow_bin, tmp_path):
    overflow = t7.validate_bin(cap_overflow_bin, min_lanes=1, num_agents=4, steps=3, seed=0)
    assert not overflow["passed"]
    assert overflow["checks"]["read_bin"]["ok"]  # the file itself is well-formed...
    assert not overflow["checks"]["preload"]["ok"]  # ...but the kernel refuses to build its grid
    assert overflow["checks"]["smoke"]["status"] == "skipped"

    too_small = t7.validate_bin(micro_bin, min_lanes=800, num_agents=4, steps=3, seed=0)
    assert not too_small["passed"] and not too_small["checks"]["read_bin"]["ok"]
    assert too_small["checks"]["preload"]["ok"]  # independent gates are all reported

    missing = t7.validate_bin(tmp_path / "nope.bin", min_lanes=1, num_agents=4, steps=3, seed=0)
    assert not missing["passed"]
    assert all(not c["ok"] for c in missing["checks"].values())
