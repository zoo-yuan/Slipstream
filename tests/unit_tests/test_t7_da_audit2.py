"""t7_da_audit2 测试（门 2，先红后绿；提案 .scratch/proposals/da-fidelity-proposal.md v3.1）。

本地可跑部分：ego 角/盒几何、联表聚合（点级+场景级）、坐标平移、L1 真实回放 smoke。
shapely 相关（盒×线、DA 查询）在 lab42 跑（本地 importorskip）。
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import t7_da_audit2 as da  # noqa: E402


def test_ego_corners_geometry():
    # heading 0（+x 朝向）、len 4、wid 2：四角 (±2, ±1)，与中心对称
    corners = da.ego_corners(0.0, 0.0, 0.0, 4.0, 2.0)
    xs, ys = zip(*corners)
    assert set(xs) == {-2.0, 2.0} and set(ys) == {-1.0, 1.0}
    # heading π/2（+y 朝向）：长边转纵轴（浮点容差）
    corners = da.ego_corners(0.0, 0.0, math.pi / 2, 4.0, 2.0)
    xs, ys = zip(*corners)
    assert all(any(abs(v - t) < 1e-9 for t in (-2.0, 2.0)) for v in ys)
    assert all(any(abs(v - t) < 1e-9 for t in (-1.0, 1.0)) for v in xs)


def test_confusion_table_point_level():
    # 3 场景：A 全 off_DA∧on_bin（3 帧）；B 全 off_DA∧off_bin（1 帧）；C 全 on（2 帧）
    scenes = [
        {"tok": "a", "frames": [(1, 0), (1, 0), (1, 0)]},  # (off_da, off_bin)
        {"tok": "b", "frames": [(1, 1)]},
        {"tok": "c", "frames": [(0, 0), (0, 1)]},
    ]
    t = da.confusion_table(scenes)
    assert t["n_frames"] == 6 and t["n_scenes"] == 3
    # 联表返回比例（分母 = 全帧数）
    assert t["point"]["off_da_on_bin"] == pytest.approx(3 / 6)
    assert t["point"]["off_da_off_bin"] == pytest.approx(1 / 6)
    assert t["point"]["on_da_off_bin"] == pytest.approx(1 / 6)
    assert t["point"]["on_da_on_bin"] == pytest.approx(1 / 6)


def test_confusion_table_scene_level_not_dominated_by_long_scenes():
    # 场景级均值：长场景 100 帧仅 1 越界 vs 短场景 10 帧 5 越界 → 场景均值 0.545 不被长场景压扁
    long = {"tok": "long", "frames": [(1, 0)] + [(0, 0)] * 99}
    short = {"tok": "short", "frames": [(1, 0)] * 5 + [(0, 0)] * 5}
    t = da.confusion_table([long, short])
    assert t["scene"]["off_da_on_bin"] == pytest.approx((0.01 + 0.5) / 2)
    assert t["point"]["off_da_on_bin"] == pytest.approx(6 / 110)


def test_coord_translation():
    ox, oy = 664740.4010545629, 3996397.356254396
    assert da.to_map_frame(-210.12603759765625, 1083.787353515625, ox, oy) == \
        pytest.approx((664530.275, 3997481.144), abs=1e-2)


def test_l1_smoke_replay_ego_track():
    path = Path("artifacts/t7-realmaps-local/cache/l1_smoke.replay.zlib")
    if not path.exists():
        pytest.skip("l1 smoke replay not pulled")
    track = da.ego_track(path)
    assert track["frames"] > 10
    poses = track["poses"]
    assert len(poses) == track["frames"]
    x, y, h, ln, wd, z = poses[0]
    assert ln > 0 and wd > 0  # len/wid 列语义（agent_f32 col4/5）
    assert all(math.isfinite(v) for v in (x, y, h, z))


def test_swept_box_approximation_covers_crossing():
    shapely = pytest.importorskip("shapely")
    # prev 盒在路内、cur 盒已整体过线：双盒取并 → 判跨界（单 cur 盒会漏——deepseek F1）
    seg = shapely.LineString([(0, -10), (0, 10)])  # 竖直边界线 x=0
    prev = da.ego_box(-5.0, 0.0, 0.0, 4.0, 2.0)   # 盒中心 x=-5，右缘 x=-3（线内）
    cur = da.ego_box(6.0, 0.0, 0.0, 4.0, 2.0)     # 已整体过线，左缘 x=4
    assert not cur.intersects(seg)
    assert da.swept_intersects_any(prev, cur, [seg]) is True  # prev 触线 → 扫掠判跨界


def test_z_gate_uses_z_buffer_4():
    # constants.h:291 Z_BUFFER=4.0（deepseek F2）：|Δz|<=4 的段参与判定，>4 的不参与
    assert da.Z_BUFFER == 4.0
