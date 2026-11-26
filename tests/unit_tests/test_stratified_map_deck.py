"""训练模式的地图分配：pufferlib.ocean.drive.drive.stratified_map_deck。

内核 binding.shared() 在训练模式给每个 env 独立均匀抽图（有放回）：n 个 env、m 张图时期望只有
m·(1−((m−1)/m)^n) 张在场（E3：8 图 × 16 env → 7.06 张；真实地图池 14 图 × 16 env → 9.7 张）。
洗牌发牌让每个 env 拿到「洗过的牌堆」的第 i % m 张：边缘分布仍均匀，且 n ≥ m 时每张图必在场。
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _load():
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "pufferlib" / "ocean" / "drive" / "drive.py"
    spec = importlib.util.spec_from_file_location("drive_stratified_under_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_map_on_stage_when_envs_ge_maps():
    drive = _load()
    deck = drive.stratified_map_deck(16, 14, (42, 0))
    assert len(deck) == 16
    counts = np.bincount(deck, minlength=14)
    assert (counts >= 1).all(), "每张图必须至少在 1 个 env 上"
    assert counts.max() <= 2, "16 env / 14 图：每张图至多 2 个 env"


def test_no_repeats_when_envs_lt_maps():
    drive = _load()
    deck = drive.stratified_map_deck(8, 14, (42, 0))
    assert len(set(deck)) == 8 and min(deck) >= 0 and max(deck) < 14


def test_deterministic_and_seed_sensitive():
    drive = _load()
    assert drive.stratified_map_deck(16, 14, (42, 0)) == drive.stratified_map_deck(16, 14, (42, 0))
    decks = {tuple(drive.stratified_map_deck(16, 14, (42, k))) for k in range(8)}
    assert len(decks) > 1, "不同 seed 应给出不同的发牌顺序"


def test_single_map_pool_is_all_zero():
    drive = _load()
    assert drive.stratified_map_deck(16, 1, (42, 0)) == [0] * 16


def test_marginals_stay_uniform():
    drive = _load()
    first = np.array([drive.stratified_map_deck(16, 14, (42, k))[0] for k in range(280)])
    counts = np.bincount(first, minlength=14)
    assert (counts >= 5).all(), f"env0 拿到各图的次数应大致均匀，得到 {counts.tolist()}"
