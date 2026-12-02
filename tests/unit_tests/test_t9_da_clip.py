"""test_t9_da_clip.py — DA 裁剪补丁单测（先红后绿，2026-12-01 门2）。

覆盖（提案 v2.1 §2.2/§2.4/§7）：
  纯 numpy（本地必跑）：
    - _split_ring_xy 切段连续性 / 短环 / 尾段合并；
  shapely（本地 importorskip，lab42 全绿为准）：
    - 全覆盖 dedup（b3 贴 DA 边界 → 0 实体）；
    - 未覆盖侧发射（实体几何/type/kind）；
    - 内孔环（非可行驶岛栅栏）；
    - margin 外推方向与距离；
    - 端点外延（接缝闭合，外延 ≤2ε）；
    - 栅栏不内侵 DA（margin≥弦偏差时零内侵）；
    - eps 与门① R 一致性（eps ≤ margin+0.25）。

预登记容差（提案 §2.4，glm 确认轮条件）：
  DA_CLIP_EPS_M=0.5（dedup，≤R）；DA_CLIP_MARGIN_M=0.5（P6 规则触发）；
  门① R = margin+0.25；decimate 弦垂距 ≤0.33 m；内侵容差 0.3 m（margin=0 时）。
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

BUILDER = "val14_build_city_bins"
_spec = importlib.util.spec_from_file_location(BUILDER, Path(__file__).parents[2] / "scripts" / f"{BUILDER}.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

try:
    import shapely  # noqa: F401
    from shapely.geometry import LineString, Point, Polygon, box
    HAS_SHAPELY = True
except ImportError:  # 本地 venv 无 shapely：几何用例在 lab42 全套里跑
    HAS_SHAPELY = False

shapely_required = pytest.mark.skipif(not HAS_SHAPELY, reason="no shapely in this venv; run full suite on lab42")


# ---------------------------------------------------------------- numpy 部分
def test_split_ring_xy_continuity():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    pieces = b._split_ring_xy(xy, seg_len=4.0)
    assert len(pieces) >= 2
    for p in pieces:
        assert len(p) >= 2
    # 连续性：前段尾点 = 后段首点
    for a, c in zip(pieces[:-1], pieces[1:]):
        assert np.allclose(a[-1], c[0])
    # 覆盖完整性：首尾与原环一致
    assert np.allclose(pieces[0][0], xy[0])
    assert np.allclose(pieces[-1][-1], xy[-1])


def test_split_ring_xy_short_ring_single_piece():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    pieces = b._split_ring_xy(xy, seg_len=25.0)
    assert len(pieces) == 1
    assert np.allclose(pieces[0], xy)


def test_split_ring_xy_tail_merge():
    # 周长 12，seg=5 → 两整段 + 尾段 2 → 尾段并入前一段（<3 顶点且 <seg）
    xy = np.array(
        [[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0], [12.0, 0.0], [12.0, 2.0], [12.0, 4.0], [12.0, 6.0],
         [12.0, 8.0], [12.0, 10.0], [10.0, 10.0], [7.0, 10.0], [4.0, 10.0], [1.0, 10.0], [0.0, 10.0], [0.0, 0.0]]
    )
    pieces = b._split_ring_xy(xy, seg_len=5.0)
    assert all(len(p) >= 2 for p in pieces)
    for a, c in zip(pieces[:-1], pieces[1:]):
        assert np.allclose(a[-1], c[0])


# ---------------------------------------------------------------- shapely 部分
def _square(cx=0.0, cy=0.0, half=10.0, hole_half=None):
    poly = box(cx - half, cy - half, cx + half, cy + half)
    if hole_half is not None:
        poly = Polygon(poly.exterior, [box(-hole_half, -hole_half, hole_half, hole_half).exterior])
    return poly


@shapely_required
def test_gap_fully_covered_emits_nothing():
    # margin=0 时 dedup 有意义（b3 贴边=距离 0 ≤ eps）；margin>0 时 offset 环离边界
    # margin，贴边 b3 距 offset 环 margin > eps 不 dedup（发射近平行栅栏，无害重复）
    da = [_square()]
    b3 = [LineString([(x, -10.0), (x, 10.0)]) for x in (-10.0, 10.0)] + \
         [LineString([(-10.0, y), (10.0, y)]) for y in (-10.0, 10.0)]
    ents, stats = b.da_clip_gap_entities(da, b3, margin_m=0.0)
    assert ents == []
    assert stats["gap_len_m"] == pytest.approx(0.0, abs=1e-6)


@shapely_required
def test_gap_emitted_for_uncovered_side():
    da = [_square()]
    # 三面有 b3，右面（x=10）没有
    b3 = [LineString([(x, -10.0), (x, 10.0)]) for x in (-10.0,)] + \
         [LineString([(-10.0, y), (10.0, y)]) for y in (-10.0, 10.0)]
    ents, stats = b.da_clip_gap_entities(da, b3, margin_m=0.0)
    assert len(ents) == 1
    e = ents[0]
    assert e["type"] == 21 and e["kind"] == "da_clip_edge"
    line = LineString(e["xy"])
    # 未覆盖弧长 = 20 m（右面），外延 ≤eps/端
    gap = 20.0
    assert gap <= line.length <= gap + 2 * b.DA_CLIP_EPS_M + 1e-6
    # 栅栏在右面上（margin=0 → x≈10）
    xs = np.asarray(e["xy"])[:, 0]
    assert np.all(xs > 9.0)


@shapely_required
def test_interior_hole_ring_emitted():
    da = [_square(hole_half=2.0)]
    b3 = []  # 完全无 b3：外环 + 孔环都发射
    ents, stats = b.da_clip_gap_entities(da, b3)
    lines = [LineString(e["xy"]) for e in ents]
    # 外环 80 m + 孔环 16 m（margin 后近似）
    total = sum(l.length for l in lines)
    assert 90.0 < total < 100.0 + 8 * b.DA_CLIP_EPS_M
    # 孔环存在：有实体整体在原孔内部（|coord| < 2+margin+eps）
    hole_ents = [e for e in ents if np.abs(np.asarray(e["xy"])).max() < 2 + b.DA_CLIP_MARGIN_M + 2 * b.DA_CLIP_EPS_M + 0.5]
    assert hole_ents, "interior hole ring must be fenced"


@shapely_required
def test_margin_offsets_outward():
    da = [_square()]
    b3 = []
    ents, _ = b.da_clip_gap_entities(da, b3, margin_m=0.5)
    da_union = _square()
    for e in ents:
        for x, y in e["xy"]:
            d = da_union.boundary.distance(Point(x, y))
            assert d == pytest.approx(0.5, abs=0.05), f"fence must sit margin off the DA boundary, got {d}"


@shapely_required
def test_margin_zero_fence_on_boundary_and_intrusion_bound():
    da = [_square()]
    b3 = []
    ents, _ = b.da_clip_gap_entities(da, b3, margin_m=0.0)
    da_union = _square()
    worst = max(
        da_union.intersection(Point(x, y)).distance(Point(x, y)) if da_union.contains(Point(x, y)) else 0.0
        for e in ents for x, y in e["xy"]
    )
    assert worst <= 0.3 + 1e-9, "margin=0 时栅栏内侵 ≤ 预登记容差 0.3 m（弦偏差级）"


@shapely_required
def test_endpoint_extension_bridges_seam():
    # 半面覆盖（margin=0 让 dedup 生效）：b3 覆盖右面上半（y>0），其余为 gap——
    # 栅栏端点须外延进覆盖区（接缝闭合）
    da = [_square()]
    b3 = [LineString([(10.0, 0.0), (10.0, 10.0)])]
    ents, _ = b.da_clip_gap_entities(da, b3, margin_m=0.0)
    assert ents
    # gap run = 环减覆盖弧（可能 1-2 个实体）；合并所有实体的右面点集
    xy = np.vstack([np.asarray(e["xy"]) for e in ents])
    right_pts = xy[xy[:, 0] > 9.5]
    assert len(right_pts) >= 2
    # 接缝点：右面上 y∈[0, 2eps] 的点存在（外延恰至 b3 起点 y=0——capsule 已咬掉
    # gap 侧 eps，外延 eps 后与 b3 端点对接；越过也允许 ≤2eps）
    seam = [p for p in right_pts if 0.0 <= p[1] <= 2 * b.DA_CLIP_EPS_M]
    assert seam, "fence endpoints must extend past the seam into the covered zone"
    # 覆盖弧内部（y∈(2eps+0.5, 9.5)）无栅栏点（角点 y≈10 是 run 端，属合法）
    assert not [p for p in right_pts if 2 * b.DA_CLIP_EPS_M + 0.5 < p[1] < 9.5]
    # gap 侧存在（右面 y<0）
    assert [p for p in right_pts if p[1] < 0]


def test_eps_not_larger_than_continuity_radius():
    # 门① R = margin + 0.25；dedup eps 必须不大于 R（glm#2 一致性）
    assert b.DA_CLIP_EPS_M <= b.DA_CLIP_MARGIN_M + 0.25 + 1e-9


@shapely_required
def test_stats_report_denominators():
    da = [_square()]
    b3 = []
    _, stats = b.da_clip_gap_entities(da, b3)
    for key in ("da_boundary_len_m", "covered_len_m", "gap_len_m", "n_entities", "margin_m", "eps_m"):
        assert key in stats, f"stats must carry {key}（报数带分母纪律）"


@shapely_required
def test_swallowed_notch_gets_pass2_fence():
    # buffer(margin) 会填平窄于 2*margin 的凹口（boston 725 m 泄露的根因）——
    # 原始环上的凹口 rim 距 offset 边界可远超 R，必须由第二遍原位补栅栏。
    da_sq = box(-10.0, -10.0, 10.0, 10.0)
    notch = box(5.0, -0.3, 11.0, 0.3)  # 0.6 m 宽、从 x=10 开进来到 x=5 的凹口
    da = [da_sq.difference(notch)]
    b3 = []
    ents, stats = b.da_clip_gap_entities(da, b3, margin_m=0.5)
    assert stats["pass2_entities"] >= 1, "swallowed notch rim must get a pass-2 fence"
    # 凹口内部（x<9, |y|<0.5）必须有栅栏点
    in_notch = [p for e in ents for p in e["xy"] if p[0] < 9.0 and abs(p[1]) < 0.5]
    assert in_notch, f"pass-2 fence must cover the notch rim, got {stats}"


# ---------------------------------------------------------------- AOI 簇过滤（C3b）
def _mk_gdf(geoms):
    import pandas as pd
    try:
        import geopandas as gpd
        return gpd.GeoDataFrame({"geometry": geoms, "fid": range(len(geoms))})
    except ImportError:
        return pd.DataFrame({"geometry": geoms, "fid": range(len(geoms))})


@shapely_required
def test_aoi_filter_keeps_intersecting_whole():
    layers = {
        "baseline_paths": _mk_gdf([
            LineString([(0, 0), (10, 0)]),          # 框内
            LineString([(-5, 5), (15, 5)]),         # 横穿（保整条）
            LineString([(20, 20), (30, 20)]),       # 框外
        ]),
        "lanes_polygons": _mk_gdf([box(-1, -1, 1, 1)]),
        "lane_connectors": _mk_gdf([]),
        "boundaries": _mk_gdf([LineString([(0, 10), (10, 10)])]),
        "stop_polygons": _mk_gdf([]),
        "crosswalks": _mk_gdf([]),
        "road_segments": _mk_gdf([box(-1, -1, 5, 1), box(100, 100, 101, 101)]),
        "intersections": _mk_gdf([]),
        "generic_drivable_areas": _mk_gdf([]),
        "carpark_areas": _mk_gdf([]),
    }
    out, stats = b.filter_layers_by_aoi(layers, (0.0, 0.0, 10.0, 10.0))
    assert len(out["baseline_paths"]) == 2 and stats["after"]["baseline_paths"] == 2
    # 横穿线保整条（不裁剪）：端点在框外也保留
    xs = [c[0] for c in out["baseline_paths"].geometry.iloc[1].coords]
    assert min(xs) <= -5.0 + 1e-9
    # DA 源层按保留 lane 足迹过滤：近 lane 的留、远离的丢（即使不在 bbox 内也可丢）
    assert len(out["road_segments"]) == 1
    assert stats["after"]["road_segments"] == 1


@shapely_required
def test_aoi_da_layer_outside_bbox_but_near_lane_kept():
    # glm R2 关键例：DA 多边形在 bbox 外但贴着保留 lane 足迹 → 必须保留
    layers = {
        "baseline_paths": _mk_gdf([LineString([(0, 0), (10, 0)])]),
        "lanes_polygons": _mk_gdf([]),
        "lane_connectors": _mk_gdf([]),
        "boundaries": _mk_gdf([]),
        "stop_polygons": _mk_gdf([]),
        "crosswalks": _mk_gdf([]),
        "road_segments": _mk_gdf([box(10.0, -1.0, 14.0, 1.0)]),  # bbox 外（x>10）但贴 lane 端
        "intersections": _mk_gdf([]),
        "generic_drivable_areas": _mk_gdf([]),
        "carpark_areas": _mk_gdf([]),
    }
    out, _ = b.filter_layers_by_aoi(layers, (0.0, 0.0, 10.0, 10.0))
    assert len(out["road_segments"]) == 1, "DA 源层按足迹过滤：贴 lane 的框外多边形必留"


@shapely_required
def test_aoi_stats_denominators():
    layers = {
        "baseline_paths": _mk_gdf([LineString([(0, 0), (1, 1)])]),
        "lanes_polygons": _mk_gdf([]),
        "lane_connectors": _mk_gdf([]),
        "boundaries": _mk_gdf([]),
        "stop_polygons": _mk_gdf([]),
        "crosswalks": _mk_gdf([]),
        "road_segments": _mk_gdf([]),
        "intersections": _mk_gdf([]),
        "generic_drivable_areas": _mk_gdf([]),
        "carpark_areas": _mk_gdf([]),
    }
    _, stats = b.filter_layers_by_aoi(layers, (0.0, 0.0, 10.0, 10.0))
    for k in ("aoi", "before", "after"):
        assert k in stats
    for key in ("baseline_paths", "road_segments"):
        assert key in stats["before"] and key in stats["after"]
