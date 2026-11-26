"""TT-1b flow-matching trajectory teacher (scripts/tt_traj_teacher.py): episode-level split with
no leakage, model output shapes, CFM loss decreasing after training steps, seeded sampling
reproducibility, and hand-computed constant-velocity / zero-displacement baselines and ADE/FDE.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import tt_traj_teacher as ttt


OBS_DIM = 20
H = 6
DT = 0.5


def write_dataset(directory, num_episodes, frames=12, seed=0):
    """A tiny TT-1a-shaped dataset dir: meta.json + one shard per episode."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for episode in range(num_episodes):
        T = frames
        obs = rng.normal(size=(T, OBS_DIM)).astype(np.float32) + episode
        future = np.cumsum(rng.normal(scale=0.1, size=(T, H, 2)), axis=1).astype(np.float32)
        shard = {
            "obs": obs,
            "action_logits": rng.normal(size=(T, 12)).astype(np.float32),
            "action": rng.integers(0, 12, size=T).astype(np.float32),
            "ego_state": np.column_stack([np.zeros(T), np.zeros(T), np.zeros(T),
                                          2.0 * np.ones(T)]).astype(np.float32),
            "future_xy": future,
            "valid": np.ones(T, dtype=bool),
        }
        shard["valid"][-2:] = False  # the last frames have no complete future
        np.savez(directory / f"shard-{episode:04d}.npz", **shard)
    meta = {"schema": "tt_rollout_export_v1", "dt": DT, "H": H, "num_episodes": num_episodes,
            "ckpt": {"sha256": "0" * 64, "path": "synthetic"}, "eval": {"seed": seed},
            "code": {"commit": "deadbeef"}}
    (directory / "meta.json").write_text(json.dumps(meta))
    return directory


def make_model(seed=0):
    torch.manual_seed(seed)
    model = ttt.TrajTeacher(obs_dim=OBS_DIM, horizon=H)
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(64, OBS_DIM)).astype(np.float32)
    x1 = rng.normal(scale=0.3, size=(64, H * 2)).astype(np.float32)
    model.set_normalization(obs.mean(0), obs.std(0), x1.mean(0), x1.std(0))
    return model


# =====================================================================================
# Episode split: no leakage
# =====================================================================================

def test_split_episodes_disjoint_deterministic_and_seed_sensitive():
    ids = [f"ds/shard-{i:04d}.npz" for i in range(12)]
    train, val = ttt.split_episodes(ids, val_fraction=0.25, seed=0)
    assert len(val) == 3 and len(train) == 9
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == sorted(ids)  # every episode is used exactly once
    assert ttt.split_episodes(ids, 0.25, seed=0) == (train, val)  # reproducible
    assert ttt.split_episodes(ids, 0.25, seed=1)[1] != val  # the seed moves the split


def test_split_rounds_to_a_nonempty_validation_set():
    ids = [f"e{i}" for i in range(3)]
    train, val = ttt.split_episodes(ids, val_fraction=0.1, seed=0)
    assert len(val) == 1 and len(train) == 2


def test_episode_split_has_no_frame_leakage(tmp_path):
    directory = write_dataset(tmp_path / "ds", num_episodes=8, frames=12, seed=3)
    dataset = ttt.load_dataset(directory)
    frames = ttt.stack_frames(dataset["episodes"])
    assert frames["obs"].shape == (8 * 10, OBS_DIM)  # only the 10 valid frames per episode
    assert frames["future_xy"].shape == (8 * 10, H, 2)
    assert frames["action"].dtype == np.int64
    train_ids, val_ids = ttt.split_episodes(dataset["episode_ids"], val_fraction=0.25, seed=0)
    train_mask = ttt.episode_mask(frames["episode_id"], train_ids)
    val_mask = ttt.episode_mask(frames["episode_id"], val_ids)
    assert train_mask.sum() == 6 * 10 and val_mask.sum() == 2 * 10
    assert not (train_mask & val_mask).any()
    train_episodes = set(frames["episode_id"][train_mask])
    val_episodes = set(frames["episode_id"][val_mask])
    assert train_episodes.isdisjoint(val_episodes)
    assert train_episodes == set(train_ids) and val_episodes == set(val_ids)


def test_stack_frames_keeps_ego_state_for_baselines(tmp_path):
    directory = write_dataset(tmp_path / "ds", num_episodes=1, frames=12, seed=0)
    frames = ttt.stack_frames(ttt.load_dataset(directory)["episodes"])
    assert frames["ego_state"].shape == (10, 4)
    assert np.allclose(frames["ego_state"][:, 3], 2.0)  # speed column


# =====================================================================================
# Model shapes
# =====================================================================================

def test_model_output_shapes():
    model = make_model()
    obs = torch.zeros(4, OBS_DIM)
    x_t = torch.zeros(4, H * 2)
    t = torch.full((4,), 0.3)
    cond = model.encode(obs)
    assert cond.shape == (4, 256)
    velocity = model.velocity(x_t, t, cond)
    assert velocity.shape == (4, H * 2)
    logits = model.action_head(cond)
    assert logits.shape == (4, 12)
    out_velocity, out_logits = model(obs, x_t, t)
    assert out_velocity.shape == (4, H * 2) and out_logits.shape == (4, 12)


def test_sample_shape_and_metre_units():
    model = make_model()
    obs = torch.zeros(5, OBS_DIM)
    samples = model.sample(obs, n_samples=3, steps=4, generator=torch.Generator().manual_seed(0))
    assert samples.shape == (5, 3, H, 2)
    assert torch.isfinite(samples).all()


def test_normalization_changes_the_conditioning():
    model = make_model()
    obs = torch.zeros(2, OBS_DIM)
    obs_mean = torch.as_tensor(model.obs_mean)
    with torch.no_grad():
        cond_zero = model.encode(obs)
        cond_at_mean = model.encode(obs_mean[None].repeat(2, 1))
    assert not torch.allclose(cond_zero, cond_at_mean)
    assert torch.allclose(model.normalize_obs(obs_mean[None]), torch.zeros(1, OBS_DIM), atol=1e-6)


# =====================================================================================
# CFM training
# =====================================================================================

def test_cfm_loss_decreases_on_a_learnable_target():
    """x1 = W obs (a linear function of the condition): a few Adam steps must lower the loss."""
    torch.manual_seed(0)
    model = make_model()
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(256, OBS_DIM)).astype(np.float32)
    weights = rng.normal(size=(OBS_DIM, H * 2)).astype(np.float32) * 0.1
    x1 = obs @ weights
    model.set_normalization(obs.mean(0), obs.std(0), x1.mean(0), x1.std(0))
    obs_t = torch.as_tensor(obs)
    x1_t = torch.as_tensor(x1)
    action_t = torch.zeros(256, dtype=torch.long)
    generator = torch.Generator().manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def mean_loss(steps):
        total = 0.0
        for _ in range(steps):
            loss, parts = model.loss(obs_t, x1_t, action_t, generator)
            total += float(parts["mse"])
        return total / steps

    with torch.no_grad():
        before = mean_loss(8)
    for _ in range(60):
        optimizer.zero_grad()
        loss, _ = model.loss(obs_t, x1_t, action_t, generator)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = mean_loss(8)
    assert after < 0.8 * before, (before, after)


def test_sample_reproducible_with_seed():
    model = make_model()
    model.eval()
    obs = torch.randn(7, OBS_DIM, generator=torch.Generator().manual_seed(5))
    a = model.sample(obs, n_samples=2, steps=4, generator=torch.Generator().manual_seed(123))
    b = model.sample(obs, n_samples=2, steps=4, generator=torch.Generator().manual_seed(123))
    c = model.sample(obs, n_samples=2, steps=4, generator=torch.Generator().manual_seed(124))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


# =====================================================================================
# Baselines and metrics, hand-computed
# =====================================================================================

def test_constant_velocity_baseline_hand_computed():
    # 2 m/s straight ahead at dt=0.5 -> 1 m per step: k * 1 m on the forward axis, zero lateral.
    ego_state = np.array([[0.0, 0.0, 1.234, 2.0], [5.0, -5.0, -0.7, 0.0]], dtype=np.float32)
    future = ttt.constant_velocity_future(ego_state, DT, H)
    assert future.shape == (2, H, 2)
    assert np.allclose(future[0], [[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]])
    assert np.allclose(future[1], 0.0)  # a stopped car does not move
    assert ttt.constant_velocity_future(ego_state, 0.25, 2)[0].tolist() == [[0.5, 0.0], [1.0, 0.0]]
    assert np.allclose(ttt.zero_future(2, H), 0.0)


def test_horizon_steps_indices():
    assert ttt.horizon_index(DT, 1.0, H) == 2  # round(1/0.5) = 2 steps
    assert ttt.horizon_index(0.3, 1.0, 27) == 3  # round(3.33) -> 3 steps = 0.9 s
    assert ttt.horizon_index(0.3, 2.0, 27) == 7  # 2.1 s
    assert ttt.horizon_index(0.3, 4.0, 27) == 13  # 3.9 s
    assert ttt.horizon_index(0.3, 8.0, 27) == 27  # 8.1 s, the full window
    assert ttt.horizon_index(0.3, 30.0, 27) == 27  # clipped to H


def test_ade_fde_hand_computed():
    gt = np.zeros((3, H, 2), dtype=np.float32)
    pred = np.zeros((3, H, 2), dtype=np.float32)
    ade, fde = ttt.ade_fde(pred, gt, k=4)
    assert np.allclose(ade, 0.0) and np.allclose(fde, 0.0)
    pred[:, 2:] = [3.0, 4.0]  # 5 m off from step 3 on
    ade, fde = ttt.ade_fde(pred, gt, k=4)
    assert np.allclose(ade, (0 + 0 + 5 + 5) / 4)
    assert np.allclose(fde, 5.0)
    assert ttt.ade_fde(pred, gt, k=4)[0].shape == (3,)


def test_best_of_n_selection_rule():
    """Select by the distance to the realized position at 1 s = 2 steps = future_xy index 1."""
    k = ttt.horizon_index(DT, 1.0, H)
    assert k == 2
    gt = np.zeros((1, H, 2), dtype=np.float32)
    samples = np.zeros((1, 3, H, 2), dtype=np.float32)
    samples[0, 0, k - 1] = [5.0, 0.0]
    samples[0, 1, k - 1] = [0.5, 0.0]  # best at 1 s
    samples[0, 2, 0] = [0.0, 0.0]  # exact at 1 step (0.5 s) but 9 m off at 1 s
    samples[0, 2, k - 1] = [9.0, 0.0]
    chosen = ttt.select_best_of_n(samples, gt, k)
    assert chosen["index"].tolist() == [1]
    assert np.allclose(chosen["trajectory"][0], samples[0, 1])
    assert np.allclose(chosen["selection_score"], [0.5])
