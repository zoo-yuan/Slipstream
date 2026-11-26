"""t7_rebuild_bins: cell-cap thinning + SPDZONE1 zone section (lane bins-fix, 2026-11-26).

scripts/t7_rebuild_bins.py exists because real-map bins could not run the E3 recipe verbatim:
  (1) boston's whole-city bin is rejected by the kernel ("Grid cell 83417 holds 69 road
      entities, exceeding MAX_ENTITIES_PER_CELL 64"), although val14_build_city_bins already
      thinned to cap 64 -- with ABSOLUTE floor(mid / 5 m) cells. The kernel (map_data.h
      get_grid_index) bins relative to the map's own extent, so the build relieved other
      cells. These tests pin the kernel-true count and the fix;
  (2) real-map bins carry no SPDZONE1 section, so speed_limit_random_prob=1.0 is refused at init.

Fixtures are hand-built micro maps whose cell occupancy is arithmetic, not a copy of the
implementation's output. Kernel-level checks (map_cache_preload must reject the unthinned
micro bin and accept the thinned one) run only where the compiled binding is importable.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import data_utils.mirror_map_bin as mbin  # noqa: E402
from pufferlib.ocean.cosim import nuplan_bridge as nb  # noqa: E402

_SCRIPT = REPO_ROOT / "scripts" / "t7_rebuild_bins.py"
_spec = importlib.util.spec_from_file_location("t7_rebuild_bins", _SCRIPT)
rebuild = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rebuild)

LANE = nb.LANE_SURFACE_STREET  # 2
EDGE = nb.ROAD_EDGE_BOUNDARY  # 21 (grid candidate; road lines 10-19 are not)
PRELOAD_KWARGS = dict(
    use_neighbor_cache=True,
    obs_lane_stride=2,
    obs_boundary_stride=1,
    obs_stride_merge_segments=True,
    obs_range_road_front_m=200.0,
    obs_range_road_behind_m=60.0,
    obs_range_road_side_m=50.0,
)


def _edge(road_id, xy):
    """Non-lane grid-candidate polyline (mirror_map_bin schema)."""
    return {
        "id": road_id,
        "type": EDGE,
        "S": len(xy),  # read_bin always yields S; write_bin sizes the vertex arrays from it
        "x": tuple(float(x) for x, _ in xy),
        "y": tuple(float(y) for _, y in xy),
        "z": tuple(0.0 for _ in xy),
        "headings": tuple(0.0 for _ in xy),
    }


def _write(path, roads, lane_graph=None, traffic=(), has_zone_section=False):
    """Write a micro bin the way nuplan_bridge.write_drive_bin writes real map bins."""
    for t in traffic:
        t.setdefault("junction_id", -1)
        t.setdefault("phase_idx", -1)
    data = {
        "agents": [],
        "roads": roads,
        "traffic": list(traffic),
        "objects": [],
        "lane_graph": lane_graph or {"n": 0, "lane_ids": (), "distances": ()},
        "scenario_id": b"t7_micro".ljust(128, b"\0"),
        "dataset_name": b"nuplan".ljust(32, b"\0"),
        "log_length": 0,
        "log_dt": 0.0,
        "objects_of_interest": (),
        "tracks_to_predict": (),
        # the kernel loader and read_bin only accept the width / zone sections behind a phase section
        "has_phase_section": True,
        "has_width_section": True,
        "has_zone_section": has_zone_section,
    }
    mbin.write_bin(data, path)
    return mbin.read_bin(path)


def _f32(values):
    """`values` as a bin stores them: every scalar in a bin is float32."""
    return tuple(float(np.float32(v)) for v in values)


def _lane_signature(roads):
    """Everything a lane carries that thinning must not touch (ids excluded: they shift when an
    earlier element is dropped)."""
    return [
        (
            r["x"], r["y"], r["z"], r["headings"], r["entry_lanes"], r["exit_lanes"], r["speed_limit"],
            r["length"], tuple(np.round(r["cum_lengths"], 5)), r["widths"],
        )
        for r in roads
        if r["type"] == LANE
    ]


# ---------------------------------------------------------------------------------------------
# Fixture 1: one KERNEL cell holds 69 entities while the legacy absolute partition sees <= 64.
# Grid frame: min x = 2.5, min y = 0 -> kernel x-cells [2.5,7.5) [7.5,12.5) [12.5,17.5), 1 row.
# Hot kernel cell (flat index 1) = 32 two-segment edges (64) + 3 one-segment edges (3) + lane
# L0 (2 segments) = 69. Legacy floor(mid/5) cells: x=9.0 midpoints -> cell 1 (34), x>=10.5 -> cell 2
# (36): max 36 <= 64, i.e. the legacy thinning is a no-op and the kernel still rejects the bin.
# ---------------------------------------------------------------------------------------------
def _hot_cell_roads():
    roads = [_edge(0, [(2.5, 0.0), (3.5, 0.0)])]  # bbox anchor: min x / min y, outside the hot cell
    for k in range(32):
        y = 0.2 + 0.1 * k
        roads.append(_edge(len(roads), [(8.5, y), (9.5, y), (12.5, y)]))  # midpoints x = 9.0, 11.0
    for i, y in enumerate((3.6, 3.8, 4.0)):
        x0 = 8.5 + 1.0 * i
        roads.append(_edge(len(roads), [(x0, y), (x0 + 1.0, y)]))  # midpoints x = 9.0, 10.5, 12.0
    l0 = nb._road_entry(len(roads), LANE, [(7.0, 4.6), (10.0, 4.6), (13.0, 4.6)], exit_=[len(roads) + 1], speed_limit=11.18)
    roads.append(l0)  # midpoints x = 8.5, 11.5 -> 2 segments in the hot cell
    roads.append(nb._road_entry(len(roads), LANE, [(13.0, 4.6), (16.0, 4.6)], entry=[len(roads) - 1], speed_limit=-1.0))
    for r in roads:
        if r["type"] == LANE:
            r["widths"] = tuple([3.5] * r["S"])
    return roads


def test_kernel_cell_load_matches_arithmetic_on_hot_cell_fixture():
    load = rebuild.kernel_cell_load(_hot_cell_roads())
    assert load == {0: 1, 1: 69, 2: 1}


def test_legacy_absolute_binning_under_reports_the_kernel_cell():
    """Root cause pinned: val14_build_city_bins.cell_segment_load bins by absolute floor(mid / 5 m)."""
    legacy = importlib.util.spec_from_file_location(
        "val14_build_city_bins", REPO_ROOT / "scripts" / "val14_build_city_bins.py"
    )
    builder = importlib.util.module_from_spec(legacy)
    legacy.loader.exec_module(builder)
    roads = _hot_cell_roads()
    assert max(builder.cell_segment_load([{"type": r["type"], "xy": list(zip(r["x"], r["y"]))} for r in roads]).values()) == 36
    assert max(rebuild.kernel_cell_load(roads).values()) == 69


def test_thin_cells_to_cap_69_entity_cell():
    roads = _hot_cell_roads()
    data = {"roads": roads, "traffic": [], "agents": []}
    n_roads, n_lanes, lanes_before = len(roads), sum(r["type"] == LANE for r in roads), _lane_signature(roads)
    stats = rebuild.thin_cells_to_cap(data)

    assert max(rebuild.kernel_cell_load(data["roads"]).values()) == 64
    assert rebuild.kernel_cell_load(data["roads"]) == {0: 1, 1: 64, 2: 1}
    assert len(data["roads"]) == n_roads and sum(r["type"] == LANE for r in data["roads"]) == n_lanes
    assert _lane_signature(data["roads"]) == lanes_before
    # write_bin sizes x/y/z/headings from S: a thinned edge must carry its new vertex count
    assert all(r["S"] == len(r["x"]) for r in data["roads"])
    assert stats["over_cap_cells_before"] == [{"cell": 1, "entities": 69}]
    assert stats["max_cell_load_after"] == 64
    assert stats["edges_vertex_thinned"] == 5  # 69 - 64: exactly five two-segment edges lose one vertex
    assert stats["vertices_removed"] == 5
    assert stats["entities_dropped_by_type"] == {}
    # Only overloaded cells are touched: the other 27 two-segment edges keep all three vertices.
    untouched = [r for r in data["roads"] if r["type"] == EDGE and len(r["x"]) == 3]
    assert len(untouched) == 27


def test_thinned_hot_cell_bin_passes_kernel_and_unthinned_fails(tmp_path, capfd):
    binding = pytest.importorskip("pufferlib.ocean.drive.binding")
    raw = tmp_path / "hot_unthinned.bin"
    _write(raw, _hot_cell_roads())
    with pytest.raises(RuntimeError):
        binding.map_cache_preload(map_files=[str(raw)], **PRELOAD_KWARGS)
    # rejected by the cell cap, not by a malformed file (the kernel raises RuntimeError for both)
    assert "Grid cell 1 holds 69 road entities, exceeding MAX_ENTITIES_PER_CELL 64" in capfd.readouterr().err

    data = {"roads": _hot_cell_roads(), "traffic": [], "agents": []}
    rebuild.thin_cells_to_cap(data)
    fixed = tmp_path / "hot_thinned.bin"
    _write(fixed, data["roads"])
    # map_cache_preload returns the process-wide count of cached maps, not 1 per call: the full
    # suite preloads other maps first (order-dependent "== 1" failed at test #344, 2026-11-27).
    assert binding.map_cache_preload(map_files=[str(fixed)], **PRELOAD_KWARGS) >= 1
    binding.map_cache_release(map_files=[str(fixed)], **PRELOAD_KWARGS)


# ---------------------------------------------------------------------------------------------
# Fixture 2: the hot cell holds 65 ONE-segment edges (nothing to vertex-thin) -> whole-entity
# fallback. The first edge precedes both lanes, so its drop shifts every later element index:
# entry/exit lanes, the lane graph and the traffic controlled lanes must be remapped.
# ---------------------------------------------------------------------------------------------
def _overflow_singles_roads():
    roads = [_edge(0, [(8.5, 0.5), (9.5, 0.5)])]
    roads.append(nb._road_entry(1, LANE, [(2.5, 4.9), (5.5, 4.9)], exit_=[3], speed_limit=11.18))
    roads.append(_edge(2, [(8.5, 0.7), (9.5, 0.7)]))
    roads.append(nb._road_entry(3, LANE, [(5.5, 4.9), (8.5, 4.9)], entry=[1], speed_limit=-1.0))
    for k in range(63):
        y = 1.0 + 0.05 * k
        roads.append(_edge(len(roads), [(8.5, y), (9.5, y)]))
    for r in roads:
        if r["type"] == LANE:
            r["widths"] = tuple([3.5] * r["S"])
    return roads


def test_thin_cells_to_cap_drops_whole_edge_and_remaps_indices(tmp_path):
    roads = _overflow_singles_roads()
    traffic = [{"id": 0, "type": 2, "stop_line": (0.0,) * 6, "heading": 0.0, "states": (), "controlled_lanes": (1,)}]
    graph = {"n": 2, "lane_ids": (1, 3), "distances": (0.0, 3.0, float("inf"), 0.0)}
    assert max(rebuild.kernel_cell_load(roads).values()) == 65

    data = {"roads": roads, "traffic": traffic, "agents": [{"route": (1, 3)}], "lane_graph": graph}
    stats = rebuild.thin_cells_to_cap(data)
    assert stats["entities_dropped_by_type"] == {str(EDGE): 1}
    assert max(rebuild.kernel_cell_load(data["roads"]).values()) == 64
    assert data["agents"][0]["route"] == (0, 2)

    out = tmp_path / "overflow_thinned.bin"
    back = _write(out, data["roads"], lane_graph=data["lane_graph"], traffic=data["traffic"])
    lanes = [r for r in back["roads"] if r["type"] == LANE]
    assert [r["id"] for r in back["roads"]] == list(range(len(back["roads"])))
    assert len(back["roads"]) == len(roads) - 1 and len(lanes) == 2
    # L0 is now element 0, L1 element 2: the surviving edge sits between them.
    assert lanes[0]["x"] == roads[1]["x"] and lanes[1]["x"] == roads[3]["x"]
    assert back["roads"][1]["type"] == EDGE and back["roads"][1]["y"] == _f32(roads[2]["y"])
    assert lanes[0]["exit_lanes"] == (2,) and lanes[1]["entry_lanes"] == (0,)
    assert back["lane_graph"]["lane_ids"] == (0, 2)
    assert back["lane_graph"]["distances"] == graph["distances"]
    assert back["traffic"][0]["controlled_lanes"] == (0,)
    assert [back["roads"][i]["type"] for i in back["lane_graph"]["lane_ids"]] == [LANE, LANE]


def test_thin_cells_to_cap_refuses_when_lanes_alone_overflow():
    # 65 one-segment lanes, 5 cm apart -> 3.2 m of y, i.e. inside ONE kernel row (GRID_CELL_SIZE 5 m)
    roads = [nb._road_entry(i, LANE, [(8.5, 0.05 * i), (9.5, 0.05 * i)], speed_limit=11.18) for i in range(65)]
    assert max(rebuild.kernel_cell_load(roads).values()) == 65
    with pytest.raises(ValueError, match="lanes alone"):
        rebuild.thin_cells_to_cap({"roads": roads, "traffic": [], "agents": []})


# ---------------------------------------------------------------------------------------------
# Zones: SPDZONE1 section, one zone index per drive lane.
# ---------------------------------------------------------------------------------------------
def _zone_roads():
    a = nb._road_entry(0, LANE, [(0.0, 0.0), (50.0, 0.0)], exit_=[1], speed_limit=11.18)
    b = nb._road_entry(1, LANE, [(50.0, 0.0), (100.0, 0.0)], entry=[0], exit_=[4], speed_limit=11.18)
    c = nb._road_entry(2, LANE, [(0.0, 10.0), (50.0, 10.0)], speed_limit=15.65)
    d = nb._road_entry(3, LANE, [(0.0, 20.0), (50.0, 20.0)], speed_limit=-1.0)  # no posted limit
    e = nb._road_entry(4, LANE, [(100.0, 0.0), (350.0, 0.0)], entry=[1], speed_limit=11.18)  # > 200 m from A
    for r in (a, b, c, d, e):
        r["widths"] = tuple([3.5] * r["S"])  # _write always emits a lane width section
    return [a, b, c, d, e]


def test_assign_speed_zones_groups_same_limit_neighbours_only():
    data = {"roads": _zone_roads()}
    stats = rebuild.assign_speed_zones(data)
    assert [r["speed_zone_idx"] for r in data["roads"]] == [0, 0, 1, 2, 3]
    assert stats["num_zones"] == 4 and stats["lanes_zoned"] == "5/5"


def test_zone_section_round_trips_through_read_bin(tmp_path):
    data = {"roads": _zone_roads()}
    rebuild.assign_speed_zones(data)
    data["has_zone_section"] = True
    out = tmp_path / "zoned.bin"
    _write(out, data["roads"], has_zone_section=True)
    back = mbin.read_bin(out)
    assert back["has_zone_section"] is True
    assert [r["speed_zone_idx"] for r in back["roads"]] == [0, 0, 1, 2, 3]
    assert [r["speed_limit"] for r in back["roads"]] == list(_f32([11.18, 11.18, 15.65, -1.0, 11.18]))


def test_carla_zone_reference_density_town01():
    """Caliber for the real-map zone granularity: CARLA Town01 zones as read from the shipped bin."""
    carla = mbin.read_bin(REPO_ROOT / "pufferlib/resources/drive/binaries/carla/opendrive__Town01.bin")
    assert carla["has_zone_section"] is True
    ref = rebuild.zone_density(carla["roads"])
    assert (ref["num_zones"], ref["lanes_zoned"], ref["lanes_per_zone_mean"]) == (19, "92/164", pytest.approx(92 / 19, abs=1e-6))
