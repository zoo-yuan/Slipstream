#!/usr/bin/env python3
"""TT-1b (TerraTransfer++ Phase 2, model side): flow-matching trajectory teacher on TT-1a data.

Source (TerraTransfer++): "A flow-matching trajectory teacher learns these futures and actions
from the same vector state, giving the self-play teacher a planning interface" (raw paper text,
line 300). The data is scripts/tt_rollout_export.py output (one npz shard per episode).

  train   --data DIR [DIR ...] [--val-data DIR ...] --out RUN_DIR
        obs -> MLP encoder -> condition c; conditional flow matching (rectified flow, linear
        interpolation) on the flattened future_xy; auxiliary action head on c. Every --eval-every
        steps the validation set is scored and the best weights are saved as RUN_DIR/best.pt;
        RUN_DIR/train_log.json holds the train loss and validation curves, RUN_DIR/last.pt the
        final weights.
  export  --run-dir RUN_DIR [--out FILE]
        best.pt -> one file with weights + meta (obs / future normalization, H, dt, dataset and
        checkpoint provenance, episode split, code commit). Default RUN_DIR/traj_teacher.pt.

Model: x0 ~ N(0, I) in R^(H*2), x1 = the normalized realized future, t ~ U(0, 1),
x_t = (1-t) x0 + t x1; v(x_t, t, c) is an MLP on [x_t, sin/cos(t), c] regressing x1 - x0 (MSE).
Sampling integrates dx/dt = v with `steps` Euler steps from x0. Targets and observations are
standardized per dimension with TRAIN-frame statistics (172 obs dims are constant in the data,
so std floors at 1).

Split: by episode, never by frame. With --val-data the validation episodes come from other
dataset directories (the rollouts of another eval seed); without it, a seeded permutation of
the episode ids assigns --val-frac of them to validation. Only valid[t] frames are used.

Baselines and metrics live here so the evaluation script and the unit tests share one definition:
constant velocity = straight ahead in the body frame at the unsigned ego speed (meta columns:
agent_f32 col6 is unsigned), zero curvature; ADE@k = mean over steps 1..k of the Euclidean error,
FDE@k = the error at step k, both in metres.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from tt_rollout_export import git_commit  # noqa: E402 (REPO/scripts on sys.path)

SCHEMA = "tt_traj_teacher_v1"
DATASET_SCHEMA = "tt_rollout_export_v1"
SHARD_FIELDS = ("obs", "action_logits", "action", "ego_state", "future_xy", "valid")
NUM_ACTIONS = 12
STD_FLOOR = 1e-6


# =====================================================================================
# Data
# =====================================================================================

def load_dataset(dataset_dir):
    """One TT-1a dataset dir -> {dir, meta, episodes, episode_ids}; one shard = one episode."""
    dataset_dir = Path(dataset_dir).resolve()
    meta_path = dataset_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} is missing: not a tt_rollout_export.py build")
    meta = json.loads(meta_path.read_text())
    if meta.get("schema") != DATASET_SCHEMA:
        raise ValueError(f"{meta_path}: schema {meta.get('schema')!r}, expected {DATASET_SCHEMA!r}")
    H = int(meta["H"])
    episodes = []
    for shard_path in sorted(dataset_dir.glob("shard-*.npz")):
        with np.load(shard_path) as data:
            missing = [key for key in SHARD_FIELDS if key not in data.files]
            if missing:
                raise ValueError(f"{shard_path}: missing fields {missing}")
            episode = {key: data[key] for key in SHARD_FIELDS}
        T = episode["obs"].shape[0]
        expected = {"action_logits": (T, NUM_ACTIONS), "action": (T,), "ego_state": (T, 4),
                    "future_xy": (T, H, 2), "valid": (T,)}
        for key, shape in expected.items():
            if episode[key].shape != shape:
                raise ValueError(f"{shard_path}: {key} has shape {episode[key].shape}, expected {shape}")
        if episode["obs"].ndim != 2:
            raise ValueError(f"{shard_path}: obs must be (T, D), got {episode['obs'].shape}")
        episode["episode_id"] = f"{dataset_dir}::{shard_path.name}"
        episode["shard"] = shard_path.name
        episodes.append(episode)
    if not episodes:
        raise ValueError(f"{dataset_dir}: no shard-*.npz")
    return {"dir": dataset_dir, "meta": meta, "episodes": episodes,
            "episode_ids": [episode["episode_id"] for episode in episodes]}


def load_datasets(dataset_dirs):
    """Several dataset dirs -> one list of datasets; obs dim, H and dt must agree."""
    datasets = [load_dataset(dataset_dir) for dataset_dir in dataset_dirs]
    reference = datasets[0]
    for dataset in datasets[1:]:
        if dataset["episodes"][0]["obs"].shape[1] != reference["episodes"][0]["obs"].shape[1]:
            raise ValueError(f"obs dim differs between {reference['dir']} and {dataset['dir']}")
        for key in ("dt", "H"):
            if not np.isclose(float(dataset["meta"][key]), float(reference["meta"][key])):
                raise ValueError(f"{key} differs between {reference['dir']} and {dataset['dir']}")
    return datasets


def stack_frames(episodes):
    """Valid frames of all episodes, concatenated: per-frame arrays + the episode id per frame."""
    parts = {key: [] for key in SHARD_FIELDS}
    ids = []
    for episode in episodes:
        valid = np.asarray(episode["valid"], dtype=bool)
        if not valid.any():
            continue
        for key in SHARD_FIELDS:
            parts[key].append(episode[key][valid])
        ids.append(np.full(int(valid.sum()), episode["episode_id"]))
    if not ids:
        raise ValueError("no valid frame in the given episodes")
    frames = {
        "obs": np.concatenate(parts["obs"]).astype(np.float32),
        "action_logits": np.concatenate(parts["action_logits"]).astype(np.float32),
        "action": np.concatenate(parts["action"]).astype(np.int64),  # discrete action class
        "ego_state": np.concatenate(parts["ego_state"]).astype(np.float32),
        "future_xy": np.concatenate(parts["future_xy"]).astype(np.float32),
        "episode_id": np.concatenate(ids),
    }
    for key in ("obs", "action_logits", "ego_state", "future_xy"):
        if not np.isfinite(frames[key]).all():
            raise ValueError(f"{key} contains non-finite values")
    return frames


def split_episodes(episode_ids, val_fraction, seed):
    """Seeded episode-level split -> (train_ids, val_ids); every episode lands on one side only."""
    ids = sorted(set(episode_ids))
    if not ids:
        raise ValueError("no episode to split")
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1], got {val_fraction}")
    num_val = int(round(val_fraction * len(ids)))
    if len(ids) > 1:
        num_val = min(max(num_val, 1), len(ids) - 1)  # both sides non-empty
    order = np.random.default_rng(seed).permutation(len(ids))
    val = sorted(ids[index] for index in order[:num_val])
    train = sorted(ids[index] for index in order[num_val:])
    return train, val


def episode_mask(episode_ids, selected_ids):
    """(N,) bool: frames whose episode is in selected_ids."""
    return np.isin(np.asarray(episode_ids).astype(str), np.asarray(sorted(selected_ids), dtype=str))


def column_stats(values):
    """Per-column mean and std over axis 0, std floored at STD_FLOOR (constant columns -> 1)."""
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    return mean, np.where(std < STD_FLOOR, 1.0, std)


def compute_normalization(frames):
    """Standardization from TRAIN frames only: obs (D,) and the flattened future (H*2,)."""
    obs_mean, obs_std = column_stats(frames["obs"])
    fut_mean, fut_std = column_stats(frames["future_xy"].reshape(len(frames["obs"]), -1))
    return {"obs_mean": obs_mean, "obs_std": obs_std, "fut_mean": fut_mean, "fut_std": fut_std}


# =====================================================================================
# Model
# =====================================================================================

class TrajTeacher(nn.Module):
    """obs -> c; conditional rectified-flow velocity v(x_t, t, c) on the normalized future;
    auxiliary action head on c. velocity() takes and returns NORMALIZED future coordinates;
    loss() and sample() do the (de)standardization with the registered buffers."""

    def __init__(self, obs_dim, horizon, cond_dim=256, encoder_hidden=512, time_dim=16,
                 vel_hidden=512, action_weight=0.1):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.horizon = int(horizon)
        self.action_weight = float(action_weight)
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim))
        self.register_buffer("obs_std", torch.ones(self.obs_dim))
        self.register_buffer("fut_mean", torch.zeros(2 * self.horizon))
        self.register_buffer("fut_std", torch.ones(2 * self.horizon))
        self.time_dim = int(time_dim)
        # 1 .. 2^(time_dim-1); a buffer so it follows .to(device), not persisted (config rebuilds it)
        self.register_buffer("frequencies", 2.0 ** torch.arange(self.time_dim, dtype=torch.float32),
                             persistent=False)
        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, encoder_hidden), nn.LayerNorm(encoder_hidden), nn.GELU(),
            nn.Linear(encoder_hidden, cond_dim), nn.LayerNorm(cond_dim), nn.GELU())
        self.velocity_net = nn.Sequential(
            nn.Linear(2 * self.horizon + 2 * self.time_dim + cond_dim, vel_hidden),
            nn.LayerNorm(vel_hidden), nn.GELU(),
            nn.Linear(vel_hidden, vel_hidden), nn.GELU(),
            nn.Linear(vel_hidden, 2 * self.horizon))
        nn.init.zeros_(self.velocity_net[-1].weight)  # v = 0 at init: the identity flow x0 -> x0
        nn.init.zeros_(self.velocity_net[-1].bias)
        self.action_head = nn.Linear(cond_dim, NUM_ACTIONS)

    def config(self):
        return {"obs_dim": self.obs_dim, "horizon": self.horizon,
                "cond_dim": self.encoder[3].out_features, "encoder_hidden": self.encoder[0].out_features,
                "time_dim": self.time_dim, "vel_hidden": self.velocity_net[0].out_features,
                "action_weight": self.action_weight}

    def set_normalization(self, obs_mean, obs_std, fut_mean, fut_std):
        with torch.no_grad():
            self.obs_mean.copy_(torch.as_tensor(np.asarray(obs_mean), dtype=torch.float32))
            self.obs_std.copy_(torch.as_tensor(np.asarray(obs_std), dtype=torch.float32))
            self.fut_mean.copy_(torch.as_tensor(np.asarray(fut_mean), dtype=torch.float32))
            self.fut_std.copy_(torch.as_tensor(np.asarray(fut_std), dtype=torch.float32))

    def normalize_obs(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    def normalize_future(self, future):
        flat = future.reshape(future.shape[0], -1) if future.dim() == 3 else future
        return (flat - self.fut_mean) / self.fut_std

    def denormalize_future(self, flat):
        return flat * self.fut_std + self.fut_mean

    def encode(self, obs):
        return self.encoder(self.normalize_obs(obs.float()))

    def time_embedding(self, t):
        angles = 2.0 * np.pi * t[:, None] * self.frequencies[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def velocity(self, x_t, t, cond):
        """v(x_t, t, c) in normalized future coordinates: (B, H*2), (B,), (B, cond_dim) -> (B, H*2)."""
        return self.velocity_net(torch.cat([x_t, self.time_embedding(t), cond], dim=-1))

    def forward(self, obs, x_t, t):
        cond = self.encode(obs)
        return self.velocity(x_t, t, cond), self.action_head(cond)

    def loss(self, obs, future, action, generator=None, action_weight=None):
        """One CFM step: x0 ~ N(0,I), t ~ U(0,1), x_t = (1-t) x0 + t x1, regress x1 - x0 (MSE),
        plus the auxiliary action cross-entropy. future is in metres (B, H, 2) or (B, H*2)."""
        x1 = self.normalize_future(future)
        batch = x1.shape[0]
        x0 = torch.randn(x1.shape, generator=generator, device=x1.device, dtype=x1.dtype)
        t = torch.rand(batch, generator=generator, device=x1.device, dtype=x1.dtype)
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        velocity, logits = self(obs, x_t, t)
        mse = F.mse_loss(velocity, x1 - x0)
        ce = F.cross_entropy(logits, action)
        weight = self.action_weight if action_weight is None else action_weight
        return mse + weight * ce, {"mse": mse.detach(), "ce": ce.detach(), "loss": (mse + weight * ce).detach()}

    @torch.no_grad()
    def sample(self, obs, n_samples=1, steps=8, generator=None):
        """Euler integration of dx/dt = v(x, t, c) from x0 ~ N(0,I) -> (B, n_samples, H, 2) in metres."""
        batch = obs.shape[0]
        cond = self.encode(obs if n_samples == 1 else obs.repeat_interleave(n_samples, dim=0))
        device = cond.device
        x = torch.randn((batch * n_samples, 2 * self.horizon), generator=generator, device=device)
        delta = 1.0 / steps
        for index in range(steps):
            t = torch.full((batch * n_samples,), index * delta, device=device)
            x = x + delta * self.velocity_net(torch.cat([x, self.time_embedding(t), cond], dim=-1))
        return self.denormalize_future(x).view(batch, n_samples, self.horizon, 2)


@torch.no_grad()
def predict_set(model, obs, n_samples=1, steps=8, generator=None, batch_size=1024):
    """(N, n_samples, H, 2) sampled plans for every frame, in metres."""
    model.eval()
    rows = []
    for start in range(0, len(obs), batch_size):
        rows.append(model.sample(obs[start:start + batch_size], n_samples, steps, generator).cpu())
    return torch.cat(rows).numpy()


@torch.no_grad()
def cfm_mse(model, obs, future, action, generator, batch_size=1024):
    """CFM MSE (normalized units) over a whole frame set."""
    total, count = 0.0, 0
    for start in range(0, len(obs), batch_size):
        _, parts = model.loss(obs[start:start + batch_size], future[start:start + batch_size],
                             action[start:start + batch_size], generator)
        size = min(batch_size, len(obs) - start)
        total += float(parts["mse"]) * size
        count += size
    return total / max(count, 1)


# =====================================================================================
# Baselines and metrics
# =====================================================================================

def constant_velocity_future(ego_state, dt, H):
    """(N, H, 2) straight ahead in the body frame at the current (unsigned) speed, zero curvature:
    step k = (speed * dt * k, 0)."""
    ego_state = np.asarray(ego_state, dtype=np.float64)
    speed = ego_state[:, 3]
    k = np.arange(1, H + 1, dtype=np.float64)
    forward = speed[:, None] * float(dt) * k[None, :]
    return np.stack([forward, np.zeros_like(forward)], axis=-1).astype(np.float32)


def zero_future(num_frames, H):
    """(N, H, 2) zeros: the car does not move."""
    return np.zeros((int(num_frames), int(H), 2), dtype=np.float32)


def horizon_index(dt, seconds, H):
    """Step index k of a horizon: round(seconds / dt), clipped to [1, H] (future_xy[k-1] = t+k)."""
    k = int(round(float(seconds) / float(dt)))
    return max(1, min(k, int(H)))


def ade_fde(pred, gt, k):
    """Per-frame (ADE@k, FDE@k) in metres: ADE = mean error over steps 1..k, FDE = error at step k."""
    pred = np.asarray(pred, dtype=np.float64)[:, :k]
    gt = np.asarray(gt, dtype=np.float64)[:, :k]
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} vs gt {gt.shape} over the first {k} steps")
    dist = np.linalg.norm(pred - gt, axis=-1)
    return dist.mean(axis=1), dist[:, -1]


def select_best_of_n(samples, gt, k_select):
    """Best-of-N reranking rule: keep the sample closest to the REALIZED position at step k_select
    (the t+1 s index). Oracle: it reads the ground truth to select, so it is an upper bound on
    what a learned selector could reach, not a deployable rule."""
    samples = np.asarray(samples, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    score = np.linalg.norm(samples[:, :, k_select - 1] - gt[:, None, k_select - 1], axis=-1)  # (N, S)
    index = score.argmin(axis=1)
    rows = np.arange(len(gt))
    return {"index": index, "trajectory": samples[rows, index], "selection_score": score[rows, index]}


# =====================================================================================
# train
# =====================================================================================

def source_record(dataset):
    meta = dataset["meta"]
    return {"path": str(dataset["dir"]), "num_episodes": len(dataset["episodes"]),
            "num_frames": int(meta["num_frames"]), "valid_frames": int(meta["valid_frames"]),
            "ckpt_sha256": meta["ckpt"]["sha256"], "ckpt_path": meta["ckpt"]["path"],
            "eval_seed": meta["eval"]["seed"], "dataset_code_commit": (meta.get("code") or {}).get("commit")}


def resolve_split(args, datasets):
    """Train/val frame masks + the episode ids of each side (episodes never straddle)."""
    val_datasets = load_datasets(args.val_data) if args.val_data else []
    frames = stack_frames([episode for dataset in datasets + val_datasets for episode in dataset["episodes"]])
    all_ids = [episode_id for dataset in datasets for episode_id in dataset["episode_ids"]]
    if args.val_data:
        val_ids = [episode_id for dataset in val_datasets for episode_id in dataset["episode_ids"]]
        val_set = set(val_ids)
        train_ids = [episode_id for episode_id in all_ids if episode_id not in val_set]
        split_kind = "explicit --val-data directories"
    else:
        train_ids, val_ids = split_episodes(all_ids, args.val_frac, args.split_seed)
        split_kind = "seeded episode permutation of the --data directories"
    train_mask = episode_mask(frames["episode_id"], train_ids)
    val_mask = episode_mask(frames["episode_id"], val_ids)
    if np.any(train_mask & val_mask):
        raise AssertionError("an episode is on both sides of the split")
    seen_train = set(frames["episode_id"][train_mask])
    seen_val = set(frames["episode_id"][val_mask])
    if seen_train & seen_val or not train_mask.any() or not val_mask.any():
        raise AssertionError(f"bad split: train {len(seen_train)} eps / val {len(seen_val)} eps overlap "
                             f"{len(seen_train & seen_val)}")
    split = {"kind": split_kind, "train_episode_ids": sorted(seen_train),
             "val_episode_ids": sorted(seen_val),
             "train_episodes": len(seen_train), "val_episodes": len(seen_val),
             "train_frames": int(train_mask.sum()), "val_frames": int(val_mask.sum()),
             "val_frac": None if args.val_data else args.val_frac,
             "split_seed": None if args.val_data else args.split_seed,
             "train_dirs": [str(Path(d).resolve()) for d in args.data],
             "val_dirs": [str(Path(d).resolve()) for d in args.val_data]}
    return frames, train_mask, val_mask, split


def to_tensors(frames, mask, device):
    return {"obs": torch.as_tensor(frames["obs"][mask]).to(device),
            "future": torch.as_tensor(frames["future_xy"][mask]).to(device),
            "action": torch.as_tensor(frames["action"][mask]).to(device)}


def validation_metrics(model, tensors, dt, H, steps, seed, batch_size, ego_state):
    """Single-sample ADE/FDE over the full window plus the CFM MSE, on fixed noise."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    pred = predict_set(model, tensors["obs"], 1, steps, generator, batch_size)[:, 0]
    ade, fde = ade_fde(pred, tensors["future"].cpu().numpy(), H)
    cv_ade, cv_fde = ade_fde(constant_velocity_future(ego_state, dt, H), tensors["future"].cpu().numpy(), H)
    return {"ade_m": float(ade.mean()), "fde_m": float(fde.mean()),
            "cfm_mse": cfm_mse(model, tensors["obs"], tensors["future"], tensors["action"], generator, batch_size),
            "constant_velocity_ade_m": float(cv_ade.mean()), "constant_velocity_fde_m": float(cv_fde.mean()),
            "action_top1_agreement": float((model.action_head(model.encode(tensors["obs"])).argmax(-1)
                                            == tensors["action"]).float().mean().item())}


def train(args):
    started = time.time()
    out_dir = Path(args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; train does not overwrite an existing run")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    index_rng = np.random.default_rng(args.seed)

    datasets = load_datasets(args.data)
    frames, train_mask, val_mask, split = resolve_split(args, datasets)
    meta = datasets[0]["meta"]
    dt, H = float(meta["dt"]), int(meta["H"])
    obs_dim = frames["obs"].shape[1]
    train = to_tensors(frames, train_mask, device)
    val = to_tensors(frames, val_mask, device)
    normalization = compute_normalization({key: value[train_mask] for key, value in frames.items()})
    model = TrajTeacher(obs_dim, H, cond_dim=args.cond_dim, encoder_hidden=args.encoder_hidden,
                        time_dim=args.time_dim, vel_hidden=args.vel_hidden,
                        action_weight=args.action_weight).to(device)
    model.set_normalization(normalization["obs_mean"], normalization["obs_std"],
                            normalization["fut_mean"], normalization["fut_std"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    noise = torch.Generator(device=device).manual_seed(args.seed)
    n_train = len(train["obs"])
    sources = [source_record(dataset) for dataset in datasets]
    print(json.dumps({"device": str(device), "obs_dim": obs_dim, "H": H, "dt": dt, **{
        key: split[key] for key in ("train_episodes", "val_episodes", "train_frames", "val_frames")}}),
          flush=True)

    log = {"schema": SCHEMA, "split": split, "sources": sources, "args": vars(args), "device": str(device),
           "obs_dim": obs_dim, "H": H, "dt": dt, "train": [], "val": [], "code": git_commit(),
           "normalization": {key: {"shape": list(value.shape)} for key, value in normalization.items()}}
    best = None
    window = []
    stopped_reason = "steps"
    for step in range(1, args.steps + 1):
        index = torch.as_tensor(index_rng.integers(0, n_train, size=args.batch), device=device)
        loss, parts = model.loss(train["obs"][index], train["future"][index], train["action"][index], noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        window.append({key: float(value) for key, value in parts.items()})
        if step % args.log_every == 0 or step == args.steps:
            log["train"].append({"step": step, **{key: float(np.mean([row[key] for row in window]))
                                                    for key in ("loss", "mse", "ce")}})
            window = []
        if step % args.eval_every == 0 or step == args.steps:
            metrics = validation_metrics(model, val, dt, H, args.sample_steps, args.seed + 1,
                                         args.eval_batch_size, frames["ego_state"][val_mask])
            metrics["step"] = step
            metrics["seconds"] = time.time() - started
            log["val"].append(metrics)
            improved = best is None or metrics["ade_m"] < best["ade_m"]
            if improved:
                best = metrics
                torch.save({"schema": SCHEMA, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                            "config": model.config(), "step": step, "val": metrics, "split": split,
                            "sources": sources, "args": vars(args), "code": git_commit(),
                            "H": H, "dt": dt, "obs_dim": obs_dim}, out_dir / "best.pt")
            print(f"step {step} loss {log['train'][-1]['loss']:.4f} | val cfm_mse {metrics['cfm_mse']:.4f} "
                  f"ADE {metrics['ade_m']:.3f} m (CV {metrics['constant_velocity_ade_m']:.3f}) "
                  f"FDE {metrics['fde_m']:.3f} m (CV {metrics['constant_velocity_fde_m']:.3f}) "
                  f"act {metrics['action_top1_agreement']:.3f}{' *' if improved else ''}", flush=True)
            log["best_step"] = None if best is None else best["step"]
            log["wall_seconds"] = time.time() - started
            (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
        if args.time_budget_seconds and time.time() - started > args.time_budget_seconds:
            stopped_reason = "time budget"
            break
    if not log["val"]:  # fewer steps than one eval interval
        metrics = validation_metrics(model, val, dt, H, args.sample_steps, args.seed + 1,
                                     args.eval_batch_size, frames["ego_state"][val_mask])
        metrics["step"] = 0
        log["val"].append(metrics)
        best = metrics
        torch.save({"schema": SCHEMA, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "config": model.config(), "step": 0, "val": metrics, "split": split,
                    "sources": sources, "args": vars(args), "code": git_commit(),
                    "H": H, "dt": dt, "obs_dim": obs_dim}, out_dir / "best.pt")
    torch.save({"schema": SCHEMA, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": model.config(), "step": log["train"][-1]["step"] if log["train"] else 0,
                "split": split}, out_dir / "last.pt")
    log.update({"best_step": best["step"], "best_val": best, "stopped_reason": stopped_reason,
                "steps_run": log["train"][-1]["step"] if log["train"] else 0,
                "wall_seconds": time.time() - started})
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({"best_step": best["step"], "best_val": best, "stopped_reason": stopped_reason,
                      "wall_seconds": log["wall_seconds"]}, indent=1))
    return 0


# =====================================================================================
# export
# =====================================================================================

def export(args):
    run_dir = Path(args.run_dir).resolve()
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.is_file():
        raise SystemExit(f"{ckpt_path} is missing: train first")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    out_path = Path(args.out).resolve() if args.out else run_dir / "traj_teacher.pt"
    model = TrajTeacher(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    meta = {
        "schema": SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "H": int(ckpt["H"]), "dt": float(ckpt["dt"]), "horizon_seconds": ckpt["H"] * ckpt["dt"],
        "obs_dim": int(ckpt["obs_dim"]),
        "config": ckpt["config"],
        "obs_normalization": {"mean": model.obs_mean.tolist(), "std": model.obs_std.tolist()},
        "future_normalization": {"mean": model.fut_mean.tolist(), "std": model.fut_std.tolist(),
                                 "layout": "flattened (H, 2) of future_xy in the body frame at t, metres"},
        "target": "the frozen self-play policy's own realized future (future_xy), never a human trajectory",
        "ckpt": {"file": ckpt_path.name, "step": ckpt["step"], "val": ckpt["val"]},
        "source_datasets": ckpt["sources"],
        "split": ckpt["split"],
        "train_args": ckpt["args"],
        "code": {"trained_at": ckpt.get("code"), "exported_at": git_commit()},
        "sampling": "Euler on dx/dt = v(x, t, c) from x0 ~ N(0, I); normalized coordinates, then x * fut_std + fut_mean",
    }
    torch.save({"schema": SCHEMA, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": ckpt["config"], "meta": meta}, out_path)
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"out": str(out_path), "step": ckpt["step"], "val": ckpt["val"],
                      "H": meta["H"], "dt": meta["dt"]}, indent=1))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="fit the trajectory teacher; writes best.pt / last.pt / train_log.json")
    train_parser.add_argument("--data", nargs="+", action="extend", required=True, help="TT-1a dataset dir(s) for training")
    train_parser.add_argument("--val-data", nargs="+", action="extend", default=[],
                              help="TT-1a dataset dir(s) held out entirely (validation episodes)")
    train_parser.add_argument("--val-frac", type=float, default=0.2,
                              help="without --val-data: fraction of EPISODES held out for validation")
    train_parser.add_argument("--split-seed", type=int, default=0)
    train_parser.add_argument("--out", required=True, help="run dir (must be empty)")
    train_parser.add_argument("--steps", type=int, default=3000, help="optimizer steps")
    train_parser.add_argument("--batch", type=int, default=256)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    train_parser.add_argument("--action-weight", type=float, default=0.1)
    train_parser.add_argument("--cond-dim", type=int, default=256)
    train_parser.add_argument("--encoder-hidden", type=int, default=512)
    train_parser.add_argument("--time-dim", type=int, default=16, help="sin/cos pairs")
    train_parser.add_argument("--vel-hidden", type=int, default=512)
    train_parser.add_argument("--eval-every", type=int, default=250)
    train_parser.add_argument("--log-every", type=int, default=25)
    train_parser.add_argument("--sample-steps", type=int, default=8, help="Euler steps of the validation sampler")
    train_parser.add_argument("--eval-batch-size", type=int, default=1024)
    train_parser.add_argument("--time-budget-seconds", type=float, default=0.0, help="0 = unlimited")
    export_parser = sub.add_parser("export", help="best.pt -> traj_teacher.pt (+ .meta.json)")
    export_parser.add_argument("--run-dir", required=True)
    export_parser.add_argument("--out", default=None, help="default <run-dir>/traj_teacher.pt")
    args = parser.parse_args()
    return train(args) if args.command == "train" else export(args)


if __name__ == "__main__":
    sys.exit(main())
