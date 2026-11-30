"""t7_density_diag 测试（门 2，先红后绿；谓词 v3 = cosim 模式感知）。

对应提案 .scratch/proposals/interaction-density-proposal.md「谓词（v3）」小节：
val14 cosim 回放对手槽 = sim_valid=1 / active=0 / removed=1（planner.py:499 never simulated
here）；密度谓词不看 active/removed，用「sim_valid 且非 FAR_AWAY 停车槽（|x|,|y|<9e5）且
非 ego」；ego = 唯一 active_agent==1 的行（不假设索引 0）。混 chunk 由形状断言拦截。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import t7_density_diag as dd  # noqa: E402

CAP = 7
AF_COLS, AI_COLS = 13, 10
FAR = 1.0e6


def _frame(ego_idx=0, agents=()):
    """cosim 语义帧。agents: list of (j, x, y, sim_valid) — 对手槽（active=0, removed=1）。"""
    af = np.zeros((CAP, AF_COLS), np.float32)
    ai = np.zeros((CAP, AI_COLS), np.int32)
    for j in range(CAP):
        af[j, 0] = af[j, 1] = FAR  # 默认 FAR_AWAY 停车槽
        ai[j, 2] = 1               # sim_valid
        ai[j, 3] = 0               # active（cosim 伙伴全 0）
        ai[j, 5] = 1               # removed（cosim 全 1，包括 ego）
        ai[j, 1] = 1               # type = VEHICLE（默认；个别用例改）
    af[ego_idx, 0], af[ego_idx, 1] = 0.0, 0.0
    af[ego_idx, 4] = 4.0
    ai[ego_idx, 3] = 1            # 唯一 active = policy agent（ego）
    for j, x, y, sim_valid in agents:
        af[j, 0], af[j, 1], af[j, 4] = x, y, 4.0
        ai[j, 2] = sim_valid
        ai[j, 1] = 1  # type = VEHICLE
    return af, ai


def test_ego_located_by_unique_active_not_index():
    af, ai = _frame(ego_idx=3, agents=[(1, 30.0, 0.0, 1)])
    assert dd.locate_ego(ai[None] if ai.ndim == 3 else ai) == 3
    no = ai.copy(); no[:, 3] = 0
    assert dd.locate_ego(no) is None
    two = ai.copy(); two[5, 3] = 1
    assert dd.locate_ego(two) is None


def test_geometry_and_predicate():
    af, ai = _frame(agents=[
        (1, 29.0, 0.0, 1),   # 29m: inside r=30 and r=50
        (2, 31.0, 0.0, 1),   # 31m: outside r=30, inside r=50
        (4, 45.0, 0.0, 0),   # sim_valid=0 -> not counted
        # slot 5,6 stay FAR_AWAY parked -> not counted even though sim_valid=1
    ])
    ego = (float(af[0, 0]), float(af[0, 1]))
    assert dd.density_at(af, ai, ego, 30.0, exclude_idx=0) == 1
    assert dd.density_at(af, ai, ego, 50.0, exclude_idx=0) == 2
    assert dd.density_at(af, ai, ego, 80.0, exclude_idx=0) == 2


def test_types_filter_is_functional_but_data_side_unreliable():
    # 函数行为：types 参数能过滤（真实回放里 type 位不可信——spawn 默认 VEHICLE，
    # tracked object 真实类型未进回放，见 t7_density_diag.py 的 type_caveat）。
    af, ai = _frame(agents=[(1, 29.0, 0.0, 1), (2, 40.0, 0.0, 1)])
    ai[2, 1] = dd.PEDESTRIAN
    ego = (float(af[0, 0]), float(af[0, 1]))
    assert dd.density_at(af, ai, ego, 50.0, exclude_idx=0, types=(dd.VEHICLE,)) == 1
    assert dd.density_at(af, ai, ego, 50.0, exclude_idx=0, types=None) == 2


def test_mixed_chunk_is_caught():
    af, ai = _frame(agents=[(1, 29.0, 0.0, 1)])
    ego = (float(af[0, 0]), float(af[0, 1]))
    with pytest.raises((AssertionError, ValueError)):
        dd.density_at(ai, af, ego, 50.0, exclude_idx=0)


def test_ego_itself_not_counted():
    af, ai = _frame(ego_idx=0)
    assert dd.density_at(af, ai, (0.0, 0.0), 50.0, exclude_idx=0) == 0


def test_episode_mean_over_frames():
    f1 = _frame(agents=[(1, 29.0, 0.0, 1)])
    f2 = _frame(agents=[(1, 90.0, 0.0, 1)])
    af, ai = np.stack([f1[0], f2[0]]), np.stack([f1[1], f2[1]])
    assert dd.episode_mean_density(af, ai, 50.0) == 0.5


def test_cliffs_delta_hand_computed():
    a, b = [10.0, 11.0, 12.0], [1.0, 2.0, 3.0]
    assert dd.cliffs_delta(a, b) == 1.0
    assert dd.cliffs_delta(a, a) == 0.0


def test_real_replay_smoke():
    path = Path("artifacts/val14-scn-gallery/replays/29cfa239ca925107.replay.zlib")
    if not path.exists():
        pytest.skip("replay asset not present locally")
    stats = dd.replay_stats(path)
    assert stats["ego_ok"] is True
    assert stats["density50_t0"] > 0
    assert stats["frames"] > 10
