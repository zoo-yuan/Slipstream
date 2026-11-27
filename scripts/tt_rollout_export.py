#!/usr/bin/env python3
"""TT-1a (TerraTransfer++ Phase 2, data side): frozen self-play rollouts -> per-frame
"state -> the policy's own realized 8 s future" dataset. No logged trajectory is a target.

Source (TerraTransfer++): "The self-play policy is frozen and its rollouts become a trajectory
dataset: for every frame, the target is the policy's own realized 8 s future" (raw paper text,
line 300). Two stages, so the eval is never repeated when only the post-processing changes:

  run   --ckpt CKPT --map-dir DIR --num-scenarios N --scenario-length L --seed S --out DIR
        [--device cpu|cuda] [--scenario-offset K]
        pufferl eval (benchmark ``carla``) with capture_observations + keep_zlib_replays and
        eval.action_selection=mean. Frames are spaced by the CHECKPOINT's config env.dt
        (env.dt + env.scenario_length are passed on the CLI): the carla benchmark's own
        dt=0.0667 is not used. Everything else is the standard eval layering (checkpoint
        config env -> benchmark env -> CLI), so goal_speed_mode follows the checkpoint.
  build --run-dir DIR --ckpt CKPT --out DIR
        replays -> one float32 npz shard per episode + meta.json.

Frame contract: frame t is the env state s_t at which the policy saw obs[t] and emitted
action[t] (drive.py step() captures the env frame before stepping). All arrays cover every
frame of the episode, frames without a complete/valid future included:

  obs            (T, D)      float32  dequantized observation of the ego
  action_logits  (T, 12)     float32  teacher re-forward (policy.forward_eval on obs, fp32)
  action         (T,)        float32  raw_action = the 12-class discrete action
  ego_state      (T, 4)      float32  x, y, heading, speed of the resolved ego agent (see
                _resolve_ego_and_slot; gigaflow replays do not guarantee agent index 0)
  future_xy      (T, H, 2)   float32  positions at t+1..t+H in the body frame at t (forward, left);
                                   zero where t+k >= T (no such frame)
  valid          (T,)        bool     future window t+1..t+H contains no episode truncation, no
                                   teleport/respawn, no collision or removal (see compute_valid)

Ego = agent index 0 only, as specified for this slice. Eval mode is multi-agent (control_vehicles:
every active agent is the same frozen policy), so the other active_count-1 agents are rolled out
and discarded; meta.json records active_count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))  # il_bc_train (teacher construction helpers)

BENCHMARK = "carla"
EVAL_SUBDIR = "carla"  # eval.output_subdir; pufferl writes <out>/<benchmark>/<subdir>/
HORIZON_SECONDS = 8.0
MAX_WORKERS = 8  # this box: concurrency stays at or below 8
REPLAY_STEM_RE = re.compile(r"^(?P<map>.+)__seed_(?P<seed>-?\d+)__episode_(?P<episode>\d+)$")
REPLAY_CHUNKS = ("obs", "obs_scale", "agent_f32", "agent_i32", "metrics_f32", "raw_action", "policy_probs")
OBS_COL_SPEED = 0  # ego feature 0 = own SIGNED speed / obs_norm_speed_mps (agent_f32 col6 is unsigned)
# constants.h AGENT_F32_FIELDS (13): sim_x, sim_y, sim_z, heading, length, width, speed, steering,
# accel_long, accel_lat, jerk_long, jerk_lat, goal_radius
F32_X, F32_Y, F32_H, F32_SPD = 0, 1, 3, 6
# constants.h AGENT_I32_FIELDS (10): id, type, sim_valid, active_agent, stopped, removed, lane_idx,
# active_idx, blindness_active, braking_active. NOTE col2 sim_valid is NOT used as an ego filter:
# a removed agent keeps active_agent=1 (TT-2b audit), so removal is judged by col5 + INVALID position.
I32_ACTIVE, I32_STOPPED, I32_REMOVED, I32_SLOT = 3, 4, 5, 7
# constants.h: metrics_array index 0 = COLLISION_IDX (per-step flag; compute_metrics resets it)
METRICS_COLLISION_IDX = 0
EGO_IDX = 0  # constants.h EGO_IDX
INVALID_POSITION_M = -10000.0  # constants.h INVALID_POSITION
SPEED_GUARD_MPS = 0.05  # same tolerance as speed_attainment.load_episode (float16 capture dominates)
SPEED_GUARD_MODES = ("abort", "report")  # --speed-guard; abort = the TT-1a behaviour
GUARD_FAIL_MODES = ("abort", "skip")  # --guard-fail (structural + teacher-alignment guards); abort = TT-1a
GUARD_NAMES = ("structural", "teacher_alignment")
INVALID_KEYS = ("invalid_truncated", "invalid_teleport_window", "invalid_collision_or_removed_window",
                "invalid_pose_window")


# =====================================================================================
# Pure geometry / validity (unit-tested)
# =====================================================================================

def horizon_steps(dt, horizon_seconds=HORIZON_SECONDS):
    """H = round(8.0 / dt): the policy's 8 s future in simulation steps."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"dt must be finite and positive, got {dt}")
    steps = int(round(horizon_seconds / dt))
    if steps < 1:
        raise ValueError(f"horizon {horizon_seconds}s at dt={dt} is shorter than one step")
    return steps


def teleport_max_step_m(dt, speed_cap_mps, pose_noise_xy_m):
    """Upper bound on |p[t+1] - p[t]| for a physically stepped agent (metres).

    The kernel clamps speed at the cap before integrating (drive.h:6356 classic, :6470 jerk:
    clip(v, MAX_BACKWARD_SPEED, base_max_speed_mps * C_vel)), so a step moves the agent at most
    speed_cap_mps * dt. apply_pose_noise then adds an unbounded normal draw per axis with std
    pose_noise_xy_m; 6*sqrt(2)*sigma bounds that with probability ~2e-9 per step. A larger
    displacement is a teleport/respawn, not motion.
    """
    return float(speed_cap_mps * dt + 6.0 * np.sqrt(2.0) * pose_noise_xy_m)


def to_body_frame(xy, origin, heading):
    """World (x, y) -> the body frame of pose (origin, heading): forward = +x, left = +y.

    Same convention as the kernel's world->local (drive.h:742 local_y = -dx*sin(h) + dy*cos(h)).
    xy: (..., 2); origin and heading broadcast against xy's leading axes.
    """
    delta = np.asarray(xy, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    cos_h = np.cos(np.asarray(heading, dtype=np.float64))
    sin_h = np.sin(np.asarray(heading, dtype=np.float64))
    return np.stack([cos_h * delta[..., 0] + sin_h * delta[..., 1],
                      -sin_h * delta[..., 0] + cos_h * delta[..., 1]], axis=-1)


def future_in_body_frame(xy, heading, H):
    """(T, H, 2): ego position at frames t+1..t+H in the body frame at t.

    Zero-filled where t + k >= T (the episode has no such frame); those frames are invalid.
    """
    xy = np.asarray(xy, dtype=np.float64)
    heading = np.asarray(heading, dtype=np.float64)
    T = xy.shape[0]
    out = np.zeros((T, H, 2), dtype=np.float64)
    for k in range(1, min(H, T - 1) + 1):
        n = T - k  # frames t with t + k <= T - 1
        out[:n, k - 1] = to_body_frame(xy[k:], xy[:n], heading[:n])
    return out


def unphysical_pose(xy):
    """(T,) bool: non-finite or INVALID_POSITION coordinates on a frame."""
    xy = np.asarray(xy, dtype=np.float64)
    return ~np.isfinite(xy).all(axis=1) | (xy <= 0.5 * INVALID_POSITION_M).any(axis=1)


def teleport_steps(xy, max_step_m):
    """(T,) bool: True at frame k >= 1 when the move from k-1 to k exceeds the physical bound
    or either pose is unphysical. Frame 0 is never a teleport (it is the spawn)."""
    xy = np.asarray(xy, dtype=np.float64)
    jump = np.zeros(xy.shape[0], dtype=bool)
    if xy.shape[0] > 1:
        step = np.linalg.norm(xy[1:] - xy[:-1], axis=1)
        jump[1:] = ~(step <= max_step_m)
    return jump


def compute_valid(xy, infraction, H, max_step_m, counts=None):
    """(T,) bool: valid[t] iff frames t+1..t+H all exist and none is a teleport/respawn frame,
    a collision frame, a removed frame, or an unphysical pose.

    infraction: (T,) bool, collision or removal of the ego at that frame. Window semantics: only
    the future window decides, so frames after a teleport become valid again once their window
    no longer contains it. counts (dict, optional) receives the invalid-frame tallies.
    """
    xy = np.asarray(xy, dtype=np.float64)
    T = xy.shape[0]
    teleport = teleport_steps(xy, max_step_m)
    infraction = np.asarray(infraction, dtype=bool)
    bad_pose = unphysical_pose(xy)
    bad = teleport | infraction | bad_pose
    complete = T - H  # frames t with t + H <= T - 1
    valid = np.zeros(T, dtype=bool)
    if complete > 0:
        cum = np.concatenate([[0], np.cumsum(bad)])
        valid[:complete] = (cum[H + 1 : complete + H + 1] - cum[1 : complete + 1]) == 0
    if counts is not None:
        def in_window(flags):
            if complete <= 0:
                return 0
            cum = np.concatenate([[0], np.cumsum(flags)])
            return int(np.count_nonzero(cum[H + 1 : complete + H + 1] - cum[1 : complete + 1]))
        counts.update({
            INVALID_KEYS[0]: int(max(T - max(complete, 0), 0)),
            INVALID_KEYS[1]: in_window(teleport),
            INVALID_KEYS[2]: in_window(infraction),
            INVALID_KEYS[3]: in_window(bad_pose),
        })
    return valid


def pack_episode(obs, action_logits, action, ego_state, infraction, H, max_step_m):
    """Per-episode shard arrays from ego-frame tensors (all of length T) + invalid tallies."""
    obs = np.asarray(obs, dtype=np.float32)
    action_logits = np.asarray(action_logits, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    ego_state = np.asarray(ego_state, dtype=np.float32)
    T = obs.shape[0]
    if action_logits.shape[:1] != (T,) or action.shape != (T,) or ego_state.shape != (T, 4):
        raise ValueError(f"length mismatch: obs {obs.shape}, logits {action_logits.shape}, "
                         f"action {action.shape}, ego {ego_state.shape}")
    counts = {}
    valid = compute_valid(ego_state[:, :2], infraction, H, max_step_m, counts)
    shard = {
        "obs": obs,
        "action_logits": action_logits,
        "action": action,
        "ego_state": ego_state,
        "future_xy": future_in_body_frame(ego_state[:, :2], ego_state[:, 2], H).astype(np.float32),
        "valid": valid,
    }
    return shard, counts


# =====================================================================================
# Replay decoding
# =====================================================================================

def dequantize_obs(obs_delta, obs_scale, slot):
    """(T, D) float32 obs of one slot from the replay codec.

    obs_delta is (slot, dim, frame) int16 holding wrapping frame-to-frame deltas (viz.py
    encode_interactive_replay), so the series must be accumulated (in int64, truncated back to
    int16 for the exact wraparound) before multiplying by the per-dim scale. Reading a frame's
    raw value as the observation is wrong for every frame after the first.
    """
    obs_delta = np.asarray(obs_delta)
    if obs_delta.ndim != 3:
        raise ValueError(f"obs chunk must be (slot, dim, frame), got {obs_delta.shape}")
    quantized = np.cumsum(obs_delta[slot].astype(np.int64), axis=1).astype(np.int16)  # (D, T)
    return (quantized.astype(np.float32) * np.asarray(obs_scale, dtype=np.float32)[:, None]).T


def _decode_col0_all_slots(obs_delta, obs_scale):
    """(active_count, frames) float32: obs col0 (signed speed, obs units) of EVERY slot, decoded once.

    Same wraparound semantics as dequantize_obs, but only dimension 0 across all slots -- the
    ego/slot resolver needs one column of every stream, not one full stream.
    """
    q0 = np.cumsum(np.asarray(obs_delta)[:, 0, :].astype(np.int64), axis=1).astype(np.int16)  # (A, F)
    scale0 = float(np.asarray(obs_scale).reshape(-1)[0])
    return q0.astype(np.float32) * scale0


def _resolve_ego_and_slot(agent_i32, agent_f32, col0, speed_norm, T, active_count):
    """Pick the ego agent and its obs slot for a (possibly multi-agent) gigaflow replay.

    Root cause fixed here (2026-11-27, TT-2b premises 1+2): agent_i32 col7 (active_idx) is NOT a
    reliable obs-slot map on multi-agent gigaflow replays -- vegas probes measured agent 0's true
    slot at 17 while its col7 said 0 (linyi happened to agree), so decoding "slot = col7" read
    ANOTHER agent's obs: the speed guard then failed at 3.5-10 m/s on ~70% of A1 replays, which
    the night audit misread as "obs col0 is not the speed feature". col0 IS the signed speed,
    per slot; only the slot map was wrong (and on some replays agent 0 is a removed agent:
    active=1, sim_valid=0, removed=1, position = INVALID_POSITION).

    Resolution (empirical, col7-independent): a candidate ego is active on every frame, never
    removed, and starts at a valid position; its slot is the one whose decoded |col0| *
    speed_norm matches agent_f32 col6 speed with mean error < SPEED_GUARD_MPS, uniquely. A
    stationary agent matches every zero-speed slot (ambiguous) and is skipped. Agents are tried
    in index order, so single-ego CARLA replays (agent 0) keep their exact TT-1a behaviour.
    Returns (ego_idx, slot, mean_err); raises when no candidate resolves.
    """
    col0_mps = np.abs(col0.astype(np.float64)) * float(speed_norm)  # (A, T)
    ok = (
        np.all(agent_i32[:T, :, I32_ACTIVE] == 1, axis=0)
        & np.all(agent_i32[:T, :, I32_REMOVED] == 0, axis=0)
        & (np.abs(agent_f32[0, :, F32_X] - INVALID_POSITION_M) > 1.0)
    )
    diag = []
    for i in np.nonzero(ok)[0]:
        speed = agent_f32[:T, i, F32_SPD].astype(np.float64)
        err = np.abs(col0_mps - speed[None, :]).mean(axis=1)  # (active_count,)
        slot = int(np.argmin(err))
        hits = int(np.count_nonzero(err < SPEED_GUARD_MPS))
        diag.append({"agent": int(i), "best_slot": slot, "mean_err_mps": round(float(err[slot]), 3),
                     "slots_within_tol": hits})
        if err[slot] < SPEED_GUARD_MPS and hits == 1:
            return int(i), slot, float(err[slot])
    raise ValueError(
        "no ego candidate resolves to a unique obs slot (first candidates: "
        f"{diag[:6]}; every agent fails the col0 speed match or is ambiguous)"
    )


def extract_episode(replay_path, speed_guard="abort"):
    """One replay -> dict of ego-frame arrays plus provenance, with alignment guards.

    speed_guard="report" keeps a replay whose speed check fails (speed_guard_pass False, the max
    error and the frames over are returned); every other guard still aborts. TT-2b night note
    ("obs speed lags agent_f32 by up to ~11 m/s, root cause unidentified") is RESOLVED 2026-11-27:
    the lag was the col7 slot-map bug -- see _resolve_ego_and_slot.

    Guards (each aborts: a silent column/offset drift still yields plausible arrays):
      - obs_layout must be the agent_dim_frame_delta codec this decoder implements;
      - ego and obs slot resolve empirically (_resolve_ego_and_slot): an active, never-removed,
        valid-position agent whose decoded obs col0 matches its agent_f32 speed uniquely. This
        subsumes the old "constant col7 slot + agent 0 active" checks and fixes both observed
        TT-2b abort classes (removed agent 0; col7 pointing at another agent's slot);
      - |abs(obs col0 * speed_norm) - agent_f32 speed| < SPEED_GUARD_MPS on the RESOLVED pair:
        obs[t] and agent_f32[t] describe the same state. obs col0 is the signed speed,
        agent_f32 col6 the unsigned one (they differ in sign while the ego reverses); same
        guard as speed_attainment.load_episode.
    """
    import pufferlib.viz

    match = REPLAY_STEM_RE.match(Path(replay_path).name[: -len(".replay.zlib")])
    if match is None:
        raise ValueError(f"{replay_path}: unexpected replay name")
    header, chunks = pufferlib.viz.read_replay_zlib(str(replay_path), chunk_names=set(REPLAY_CHUNKS))
    if header.get("obs_layout") != "agent_dim_frame_delta":
        raise ValueError(f"{replay_path}: unexpected obs_layout {header.get('obs_layout')!r}")
    agent_f32 = chunks["agent_f32"]  # (T, agent_cap, 13) env-captured, frame t = state s_t
    agent_i32 = chunks["agent_i32"]  # (T, agent_cap, 10)
    metrics_f32 = chunks["metrics_f32"]  # (T, agent_cap, 19)
    T, agent_cap, _ = agent_f32.shape
    active_count, obs_dim, frames_obs = chunks["obs"].shape
    if not (frames_obs == T == chunks["raw_action"].shape[0] == chunks["policy_probs"].shape[0]):
        raise ValueError(f"{replay_path}: chunk frame counts disagree")
    if active_count < 1:
        raise ValueError(f"{replay_path}: active_count {active_count}")

    speed_norm = float(header["scales"]["speed_to_mps"])
    col0 = _decode_col0_all_slots(chunks["obs"], chunks["obs_scale"])
    ego_idx, slot, slot_resolution_err = _resolve_ego_and_slot(
        agent_i32, agent_f32, col0, speed_norm, T, active_count
    )

    obs = dequantize_obs(chunks["obs"], chunks["obs_scale"], slot)
    if obs.shape != (T, obs_dim):
        raise ValueError(f"{replay_path}: decoded obs {obs.shape} != ({T}, {obs_dim})")
    speed = agent_f32[:T, ego_idx, F32_SPD].astype(np.float64)
    if speed_guard not in SPEED_GUARD_MODES:
        raise ValueError(f"speed_guard must be one of {SPEED_GUARD_MODES}, got {speed_guard!r}")
    speed_err = np.abs(np.abs(obs[:, OBS_COL_SPEED].astype(np.float64) * speed_norm) - speed)
    frames_over = int(np.count_nonzero(~(speed_err < SPEED_GUARD_MPS)))
    if frames_over and speed_guard == "abort":
        raise ValueError(f"{replay_path}: obs/agent_f32 speed guard failed (max err {speed_err.max():.4f} m/s)")

    infraction = (metrics_f32[:T, ego_idx, METRICS_COLLISION_IDX] > 0) | (agent_i32[:T, ego_idx, I32_REMOVED] == 1)
    return {
        "obs": obs,
        "action": chunks["raw_action"][:T, slot].astype(np.float32),
        "policy_probs": chunks["policy_probs"][:T, slot].astype(np.float32),
        "ego_state": agent_f32[:T, ego_idx, [F32_X, F32_Y, F32_H, F32_SPD]].astype(np.float32),
        "ego_stopped": agent_i32[:T, ego_idx, I32_STOPPED] == 1,
        "infraction": infraction,
        "provenance": {"replay": Path(replay_path).name, "map": match.group("map"),
                       "seed": int(match.group("seed")), "episode": int(match.group("episode"))},
        "active_count": int(active_count),
        "obs_dim": int(obs_dim),
        "ego_agent_idx": int(ego_idx),
        "ego_obs_slot": int(slot),
        "ego_slot_col7": int(agent_i32[0, ego_idx, I32_SLOT]),  # the pre-fix assumption; may disagree
        "slot_resolution_err_mps": float(slot_resolution_err),
        "speed_guard_max_err_mps": float(speed_err.max()),
        "speed_guard_pass": frames_over == 0,
        "speed_guard_frames_over": frames_over,
    }


# =====================================================================================
# Teacher (the same frozen checkpoint that produced the rollouts)
# =====================================================================================

def checkpoint_config_path(ckpt):
    """Checkpoint's config.yaml: next to the .pt, else one level up (evaluation_utils.resolve_run_dir)."""
    run_dir = Path(ckpt).resolve().parent
    if not (run_dir / "config.yaml").is_file():
        run_dir = run_dir.parent
    path = run_dir / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no config.yaml next to {ckpt} or one level up")
    return path


def checkpoint_env(ckpt):
    import yaml
    return yaml.safe_load(checkpoint_config_path(ckpt).read_text())["env"]


def load_teacher(ckpt, device):
    """pufferlib.ocean.torch.Drive in eval mode on `device`.

    Construction follows scripts/il_bc_train.py load_policy: feature dims come from the
    checkpoint's encoder shapes (_feat_dims_from_sd) on a stub env, so no simulation env is
    built. The checkpoint is a flat state_dict or wraps one (t3_eval_ckpt.ensure_policy_state_dict).
    """
    import torch
    import yaml
    from il_bc_train import _StubEnv, _feat_dims_from_sd  # noqa: E402 (REPO/scripts on sys.path)
    from pufferlib.ocean import torch as ocean_torch

    config = yaml.safe_load(checkpoint_config_path(ckpt).read_text())
    state_dict = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not (isinstance(state_dict, dict) and state_dict and all(torch.is_tensor(v) for v in state_dict.values())):
        for key in ("policy_state_dict", "state_dict", "policy", "model"):
            wrapped = state_dict.get(key) if isinstance(state_dict, dict) else None
            if isinstance(wrapped, dict) and wrapped and all(torch.is_tensor(v) for v in wrapped.values()):
                state_dict = wrapped
                break
        else:
            raise ValueError(f"{ckpt}: not a flat state_dict and no known wrapper key")
    feat = _feat_dims_from_sd(state_dict)
    missing = [name for name, dim in feat.items() if dim is None]
    if missing:
        raise ValueError(f"{ckpt}: cannot read feature dims {missing} from the state_dict")
    policy = ocean_torch.Drive(_StubEnv(config.get("env"), feat), **config["policy"])
    policy.load_state_dict(state_dict)
    return policy.to(device).eval()


def teacher_logits(policy, obs, batch_size=1024):
    """(T, 12) float32 logits of policy.forward_eval on obs, full precision, no autocast."""
    import torch

    device = next(policy.parameters()).device
    rows = []
    with torch.no_grad():
        for start in range(0, len(obs), batch_size):
            batch = torch.as_tensor(np.ascontiguousarray(obs[start : start + batch_size]), device=device)
            out = policy.forward_eval(batch)
            logits = out[0] if isinstance(out, tuple) else out
            rows.append(logits.float().cpu().numpy())
    logits = np.concatenate(rows).astype(np.float32)
    if logits.ndim != 2 or logits.shape[0] != len(obs) or logits.shape[1] != 12:
        raise ValueError(f"teacher logits shape {logits.shape}, expected ({len(obs)}, 12)")
    if not np.isfinite(logits).all():
        raise ValueError("teacher logits contain non-finite values")
    return logits


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def teacher_alignment(probs, replay_probs, raw_action, max_ratio=0.5, baseline_floor=1e-3):
    """Compare the teacher re-forward with what the eval rollout logged for the same frames.

    probs: softmax of the teacher logits on the decoded obs; replay_probs: softmax of the eval-time
    logits. Stored obs are float16-rounded and int16-quantized, so the two never match bit-exactly;
    near-flat action distributions make per-frame maxima meaningless (0.29 legit vs 0.26 shifted on
    Town05). The episode-mean |dp| separates them (0.0009..0.005 aligned vs 0.009..0.033 one frame
    off), so the check is self-calibrating: the aligned pairing must agree at least 1/max_ratio times
    better than the pairing shifted by one frame in either direction. A frame-shifted decode, a
    wrong slot map, a wrong decoder or a different checkpoint all fail it. Skipped when the LOGGED
    policy output barely changes from frame to frame (mean |p_t - p_mean| <= baseline_floor): then a
    shift moves the logits by less than the obs-rounding noise, so none is detectable and none
    matters. Returns the stats; raises ValueError when the alignment check fails.
    """
    probs = np.asarray(probs, dtype=np.float64)
    replay_probs = np.asarray(replay_probs, dtype=np.float64)
    diff = np.abs(probs - replay_probs)
    stats = {
        "teacher_probs_mean_abs_diff": float(diff.mean()),
        "teacher_probs_max_abs_diff": float(diff.max()),
        "teacher_argmax_agreement_with_raw_action": float((probs.argmax(axis=1) == np.asarray(raw_action)).mean()),
        "alignment_checked": False,  # True only when the ratio test below really ran
    }
    frame_variation = float(np.abs(replay_probs - replay_probs.mean(axis=0)).mean())
    if len(replay_probs) > 2:
        shifted = min(float(np.abs(probs[1:] - replay_probs[:-1]).mean()),
                      float(np.abs(probs[:-1] - replay_probs[1:]).mean()))
        stats["replay_probs_frame_variation"] = frame_variation
        stats["teacher_probs_shifted_mean_abs_diff"] = shifted
        if frame_variation > baseline_floor:
            stats["alignment_checked"] = True
        if frame_variation > baseline_floor and stats["teacher_probs_mean_abs_diff"] > max_ratio * shifted:
            raise ValueError(
                f"teacher re-forward is not aligned with the replay's logged policy_probs: mean |dp| "
                f"{stats['teacher_probs_mean_abs_diff']:.4f} > {max_ratio:g} x one-frame-shifted "
                f"{shifted:.4f} (argmax agreement {stats['teacher_argmax_agreement_with_raw_action']:.3f})")
    return stats


def entropy_nats(logits):
    """(...) entropy of softmax(logits) in nats."""
    log_probs = np.log(softmax(logits))
    return -(np.exp(log_probs) * log_probs).sum(axis=-1)


# =====================================================================================
# run
# =====================================================================================

SHARD_SEED_MODULUS = 2**31  # config_schema.MAX_C_SEED + 1: pufferl's eval.scenario_offset seed arithmetic


def _num_maps_overrides(map_dir):
    """env.num_maps must equal the pool size: the carla benchmark pins 8 (benchmark.yaml) and the config
    schema rejects a smaller pool at init ("requests 8 maps but only N are available"; lab42, 2026-11-27
    00:28). A single .bin file -> 1; a directory -> its *.bin count; an unknown path -> no override."""
    pool = Path(map_dir)
    if pool.is_file():
        return ["env.num_maps=1"]
    if pool.is_dir():
        n_bins = sum(1 for p in pool.iterdir() if p.name.endswith(".bin"))
        if n_bins:
            return [f"env.num_maps={n_bins}"]
    return []


def build_eval_command(ckpt, map_dir, num_scenarios, scenario_length, seed, out_dir, device=None,
                       scenario_offset=0):
    """pufferl eval argv: python -m pufferlib.pufferl eval puffer_drive <benchmark> key=value...

    device=None and scenario_offset=0 add no override: the command is the pre-TT-2a one.
    device="cpu" appends train.device=cpu train.compile=false (scripts/g1_eval.py G1_CPU branch).
    """
    ckpt_dt = float(checkpoint_env(ckpt)["dt"])
    cmd = [
        sys.executable, "-m", "pufferlib.pufferl", "eval", "puffer_drive", BENCHMARK,
        f"load_model_path={Path(ckpt).resolve()}",
        f"eval.map_dir={Path(map_dir).resolve()}",
        *_num_maps_overrides(map_dir),
        f"eval.num_scenarios={num_scenarios}",
        "eval.action_selection=mean",
        "eval.capture_observations=true",
        "eval.keep_zlib_replays=true",
        "eval.render_scenarios=true",  # replay capture is only wired through the render path
        f"eval.output_dir_name={Path(out_dir).resolve()}",
        f"eval.output_subdir={EVAL_SUBDIR}",
        f"env.dt={ckpt_dt}",  # frames of the dataset are spaced by the checkpoint's dt
        f"env.scenario_length={scenario_length}",
        f"vec.num_envs={min(MAX_WORKERS, num_scenarios)}",
        f"train.seed={seed}",
        f"vec.seed={seed}",
        "wandb=False",
    ]
    if device is not None:
        cmd.append(f"train.device={device}")
        if device == "cpu":
            cmd.append("train.compile=false")
    if scenario_offset:
        cmd.append(f"eval.scenario_offset={scenario_offset}")
    return cmd


def shard_seed(seed, scenario_offset):
    """The seed pufferl actually runs with (pufferl.py eval: shard_seed = (train.seed + offset))."""
    return (seed + scenario_offset) % SHARD_SEED_MODULUS


def eval_result_dir(run_dir):
    """Directory pufferl eval fills for the benchmark: <run_dir>/<benchmark>/<eval.output_subdir>/."""
    return Path(run_dir) / BENCHMARK / EVAL_SUBDIR


def run(args):
    out_dir = Path(args.out).resolve()
    if (out_dir / BENCHMARK).exists():  # pufferl's os.makedirs() has no exist_ok
        raise SystemExit(f"{out_dir / BENCHMARK} already exists; pufferl eval refuses to overwrite -- choose a new --out")
    cmd = build_eval_command(args.ckpt, args.map_dir, args.num_scenarios, args.scenario_length, args.seed, out_dir,
                             device=args.device, scenario_offset=args.scenario_offset)
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(REPO) + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
    print("eval cmd: PYTHONPATH=" + child_env["PYTHONPATH"] + " " + " ".join(cmd), flush=True)
    started = time.time()
    rc = subprocess.call(cmd, cwd=REPO, env=child_env)
    record = {"command": cmd, "cwd": str(REPO), "rc": rc, "wall_seconds": time.time() - started,
              "scenario_offset": args.scenario_offset,
              "effective_seed": shard_seed(args.seed, args.scenario_offset)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tt_run.json").write_text(json.dumps(record, indent=1))
    print(f"eval rc={rc} wall={record['wall_seconds']:.1f}s", flush=True)
    return rc


# =====================================================================================
# build
# =====================================================================================

def git_commit():
    def git(*argv):
        try:
            return subprocess.check_output(["git", "-C", str(REPO), *argv], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    commit = git("rev-parse", "HEAD")
    return {"commit": commit, "dirty": bool(git("status", "--porcelain", "--untracked-files=no")) if commit else None}


def quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return {f"p{int(q * 100):02d}": float(v)
            for q, v in zip((0.05, 0.25, 0.5, 0.75, 0.95), np.quantile(values, (0.05, 0.25, 0.5, 0.75, 0.95)))}


def build(args):
    import torch
    import yaml

    started = time.time()
    run_dir = Path(args.run_dir).resolve()
    result_dir = eval_result_dir(run_dir)
    resolved_path = result_dir / "resolved_benchmark.yaml"
    if not resolved_path.is_file():
        raise SystemExit(f"{resolved_path} is missing: --run-dir must be the --out of the run subcommand")
    resolved = yaml.safe_load(resolved_path.read_text())
    env_cfg = resolved["args"]["env"]
    ckpt_config_path = checkpoint_config_path(args.ckpt)
    dt = float(checkpoint_env(args.ckpt)["dt"])
    if not np.isclose(float(env_cfg["dt"]), dt):
        raise SystemExit(f"replays were recorded at env.dt={env_cfg['dt']} but the checkpoint config says dt={dt}; "
                         "re-run with tt_rollout_export.py run (it pins env.dt to the checkpoint)")
    H = horizon_steps(dt)
    # cap = base_max_speed_mps * C_vel: C_vel = max_speed_mps / base when reward_randomization is off
    # (drive.h:2781; max_speed_mps null means base, drive.py:222), else up to conditioning_speed_scale.
    base_speed_cap = float(env_cfg["base_max_speed_mps"])
    if env_cfg.get("reward_randomization"):
        speed_cap = base_speed_cap * float(env_cfg["conditioning_speed_scale"])
    else:
        speed_cap = float(env_cfg["max_speed_mps"] or base_speed_cap)
    max_step_m = teleport_max_step_m(dt, speed_cap, float(env_cfg.get("pose_noise_xy_m", 0.0)))
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    replay_dir = result_dir / "replays_zlib"
    replay_paths = sorted(replay_dir.glob("*.replay.zlib"))
    if not replay_paths:
        raise SystemExit(f"no .replay.zlib under {replay_dir}")
    out_dir = Path(args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; build does not overwrite an existing dataset")
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = load_teacher(args.ckpt, device)
    episodes, shards, skipped = [], [], []
    try:
        for index, replay_path in enumerate(replay_paths):
            try:
                episode = extract_episode(replay_path, speed_guard=args.speed_guard)
            except ValueError as error:
                if args.guard_fail == "abort":
                    raise
                skipped.append({"replay": replay_path.name, "guard": "structural", "error": str(error)})
                print(f"[{index + 1}/{len(replay_paths)}] {replay_path.name}: SKIPPED by the structural guard: "
                      f"{error}", flush=True)
                continue
            logits = teacher_logits(policy, episode["obs"])
            # The eval rollout logged softmax(logits) on the float32 obs; the fp32 teacher re-forward
            # on the decoded (float16 + int16) obs must be aligned with it, else the decoder / slot
            # map / policy is misaligned and the dataset would be inconsistent.
            try:
                alignment = teacher_alignment(softmax(logits), episode["policy_probs"], episode["action"],
                                               max_ratio=args.max_align_ratio)
            except ValueError as error:
                if args.guard_fail == "abort":
                    raise SystemExit(f"{replay_path}: {error}") from error
                skipped.append({"replay": replay_path.name, "guard": "teacher_alignment", "error": str(error)})
                print(f"[{index + 1}/{len(replay_paths)}] {replay_path.name}: SKIPPED by the teacher-alignment "
                      f"guard: {error}", flush=True)
                continue
            shard, counts = pack_episode(episode["obs"], logits, episode["action"], episode["ego_state"],
                                         episode["infraction"], H, max_step_m)
            shard_name = f"shard-{index:04d}.npz"
            np.savez(out_dir / shard_name, **shard)
            record = {
                "shard": shard_name, **episode["provenance"], "active_count": episode["active_count"],
                "obs_dim": episode["obs_dim"], "frames": int(len(shard["valid"])),
                "valid_frames": int(shard["valid"].sum()),
                "ego_stopped_at_t_among_valid": int((episode["ego_stopped"] & shard["valid"]).sum()),
                "ego_agent_idx": episode["ego_agent_idx"], "ego_obs_slot": episode["ego_obs_slot"],
                "ego_slot_col7": episode["ego_slot_col7"],
                "slot_resolution_err_mps": episode["slot_resolution_err_mps"],
                "speed_guard_max_err_mps": episode["speed_guard_max_err_mps"],
                "speed_guard_pass": episode["speed_guard_pass"],
                "speed_guard_frames_over": episode["speed_guard_frames_over"],
                **alignment,
                **counts,
            }
            episodes.append(record)
            shards.append(shard)
            print(f"[{index + 1}/{len(replay_paths)}] {episode['provenance']['replay']}: frames={record['frames']} "
                  f"valid={record['valid_frames']} speed_err={record['speed_guard_max_err_mps']:.3f} m/s "
                  f"(over {record['speed_guard_frames_over']}/{record['frames']}) "
                  f"mean|dp|={alignment['teacher_probs_mean_abs_diff']:.4f} "
                  f"(shifted {alignment.get('teacher_probs_shifted_mean_abs_diff', float('nan')):.4f}, "
                  f"{'checked' if alignment['alignment_checked'] else 'skipped: flat'})",
                  flush=True)
    except BaseException:
        for path in out_dir.glob("shard-*.npz"):  # never leave a dataset without its meta.json
            path.unlink()
        raise
    if not shards:
        raise SystemExit(f"every replay failed a guard ({len(skipped)} of {len(replay_paths)}); no dataset")

    valid_mask = np.concatenate([s["valid"] for s in shards])
    num_frames = int(valid_mask.size)
    end_displacement = np.concatenate([np.linalg.norm(s["future_xy"][:, -1, :], axis=1) for s in shards])[valid_mask]
    entropy = np.concatenate([entropy_nats(s["action_logits"]) for s in shards])[valid_mask]
    meta = {
        "schema": "tt_rollout_export_v1",
        "source": "TerraTransfer++ Phase 2: frozen self-play rollouts; target = the policy's own realized 8 s future",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dt": dt, "H": H, "horizon_seconds": H * dt, "horizon_nominal_seconds": HORIZON_SECONDS,
        "num_episodes": len(shards), "num_frames": num_frames,
        "valid_frames": int(valid_mask.sum()),
        "valid_fraction": float(valid_mask.mean()) if num_frames else None,
        "ego": "one resolved ego per episode (multi-agent gigaflow replays: the first agent whose "
               "obs col0 matches its speed uniquely -- agent 0 when it qualifies, else the next agent; "
               "agent_i32 col7 is not a reliable slot map, see _resolve_ego_and_slot). The other "
               "active agents are rolled out and discarded; meta.json records active_count.",
        "active_agents_per_episode": sorted({e["active_count"] for e in episodes}),
        "ckpt": {"path": str(Path(args.ckpt).resolve()), "config": str(ckpt_config_path),
                 "sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest()},
        "map_dir": env_cfg.get("map_dir"),
        "code": git_commit(),
        "eval": {"benchmark": resolved["benchmark"]["name"], "benchmark_config": resolved["benchmark_config"],
                 "seed": resolved["args"]["train"]["seed"],
                 "action_selection": resolved["args"]["eval"]["action_selection"],
                 "scenario_length": env_cfg["scenario_length"],
                 "eval_num_agents": resolved["args"]["eval"]["num_agents"],
                 "simulation_mode": env_cfg["simulation_mode"], "control_mode": env_cfg["control_mode"],
                 "goal_speed_mode": env_cfg.get("goal_speed_mode"), "hazard_enable": env_cfg.get("hazard_enable"),
                 "cosim_partner_slots": env_cfg.get("cosim_partner_slots"), "run_dir": str(run_dir)},
        "teleport_max_step_m": max_step_m, "speed_cap_mps": speed_cap,
        "pose_noise_xy_m": float(env_cfg.get("pose_noise_xy_m", 0.0)),
        "teleport_rule": "speed_cap_mps * dt + 6*sqrt(2)*pose_noise_xy_m; the kernel clamps speed before "
                         "integrating (drive.h clip(v, MAX_BACKWARD_SPEED, base_max_speed_mps * C_vel))",
        "fields": {name: {"shape": list(arr.shape), "dtype": str(arr.dtype)} for name, arr in shards[0].items()},
        "columns": {
            "agent_f32 (constants.h AGENT_F32_FIELDS)": {"0": "sim_x", "1": "sim_y", "3": "sim_heading",
                                                        "6": "sim_speed (unsigned m/s)"},
            "agent_i32 (constants.h AGENT_I32_FIELDS)": {"3": "active_agent (guard: ego active on every frame)",
                                                        "4": "stopped (diagnostic only)",
                                                        "5": "removed (invalidates)",
                                                        "7": "active_idx = obs slot of the agent"},
            "metrics_f32 (constants.h index)": {"0": "COLLISION_IDX, per-step flag (invalidates)"},
        },
        "valid_rule": "frames t+1..t+H all inside the episode and none is a teleport/respawn frame (step "
                      "displacement > teleport_max_step_m or unphysical pose), a COLLISION_IDX frame, or a "
                      "removed frame; window semantics (each frame is judged by its own future only)",
        "action_note": "eval.action_selection=mean steps the env with the 12-class distribution mean; field "
                       "action is raw_action = the argmax class; the executed control is recovered from "
                       "action_logits",
        "teacher_alignment": {
            "rule": "episode-mean |softmax(teacher logits) - replay policy_probs| must be <= max_align_ratio x the "
                    "same mean one frame off in either direction (self-calibrating); per-frame maxima do not "
                    "separate aligned from shifted",
            "max_align_ratio": args.max_align_ratio,
            "mean_abs_diff_max_over_episodes": max(e["teacher_probs_mean_abs_diff"] for e in episodes),
            "max_abs_diff_max_over_episodes": max(e["teacher_probs_max_abs_diff"] for e in episodes),
            "argmax_agreement_with_raw_action_min_over_episodes": min(
                e["teacher_argmax_agreement_with_raw_action"] for e in episodes),
            "episodes_checked": int(sum(e["alignment_checked"] for e in episodes)),
            "episodes_skipped_flat_policy_output": int(sum(not e["alignment_checked"] for e in episodes)),
        },
        "teacher_alignment_checked_rule": "an episode counts as checked only when its logged policy_probs "
                                           "vary frame to frame by more than baseline_floor (1e-3); below "
                                           "that the ratio test cannot see a frame shift and is skipped",
        "teacher_device": str(device),
        "speed_guard": args.speed_guard,
        "guard_fail": args.guard_fail,
        "num_replays_on_disk": len(replay_paths),
        "guards_skipped": {
            "rule": "--guard-fail skip: a replay that fails the structural (layout / frame counts / ego obs slot / "
                    "ego active) or the teacher-alignment guard is dropped and listed here; neither guard is relaxed",
            "replays": len(skipped),
            "by_guard": {name: int(sum(item["guard"] == name for item in skipped)) for name in GUARD_NAMES},
            "items": skipped,
        },
        "speed_guard_summary": {
            "mode": args.speed_guard, "tolerance_mps": SPEED_GUARD_MPS,
            "rule": "max over frames of ||obs col0 * speed_to_mps| - agent_f32 col6 speed| per episode; abort mode "
                    "never yields a dataset with an episode over the tolerance",
            "episodes_over": int(sum(not e["speed_guard_pass"] for e in episodes)),
            "episodes_total": len(episodes),
            "frames_over": int(sum(e["speed_guard_frames_over"] for e in episodes)),
            "frames_total": num_frames,
            "episode_max_err_mps": quantiles([e["speed_guard_max_err_mps"] for e in episodes]),
        },
        "invalid_frames": {key: int(sum(e[key] for e in episodes)) for key in INVALID_KEYS},
        "ego_stopped_at_t_among_valid": int(sum(e["ego_stopped_at_t_among_valid"] for e in episodes)),
        "stats_over_valid_frames": {
            "denominator": int(valid_mask.sum()),
            "end_displacement_m": quantiles(end_displacement),
            "action_entropy_nats": quantiles(entropy),
        },
        "episodes": episodes,
        "build_wall_seconds": time.time() - started,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({key: meta[key] for key in ("num_episodes", "num_replays_on_disk", "valid_frames", "valid_fraction",
                                                  "speed_guard", "speed_guard_summary",
                                                  "guard_fail", "guards_skipped",
                                                  "teacher_alignment", "invalid_frames", "ego_stopped_at_t_among_valid",
                                                  "stats_over_valid_frames", "build_wall_seconds")}, indent=1))
    return 0


def nonnegative_int(text):
    """argparse type of --scenario-offset (config_schema NONNEGATIVE_INT_CONSTRAINT)."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def build_parser():
    """CLI of both subcommands (separate from main() so the command assembly is unit-testable)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="pufferl eval -> .replay.zlib files")
    run_parser.add_argument("--ckpt", required=True)
    run_parser.add_argument("--map-dir", required=True, help="map directory or a single .bin")
    run_parser.add_argument("--num-scenarios", type=int, required=True)
    run_parser.add_argument("--scenario-length", type=int, required=True, help="steps per episode at the ckpt dt")
    run_parser.add_argument("--seed", type=int, required=True)
    run_parser.add_argument("--out", required=True, help="output dir (must not already hold a carla/ subdir)")
    run_parser.add_argument("--device", default=None, choices=("cpu", "cuda"),
                            help="train.device override for pufferl eval. Omitted: no override (pufferl's own "
                                 "config layering decides; the previous behaviour). cpu: train.device=cpu "
                                 "train.compile=false (scripts/g1_eval.py G1_CPU branch). cuda: train.device=cuda "
                                 "(compile untouched).")
    run_parser.add_argument("--scenario-offset", type=nonnegative_int, default=0,
                            help="K >= 0, passed through as eval.scenario_offset=K (0 or omitted: not passed). K is "
                                 "the first GLOBAL scenario index this process evaluates: with --num-scenarios M it "
                                 "covers scenarios [K, K+M) (its workers take contiguous sub-windows), so "
                                 "--scenario-offset i*M over i = 0..N-1 with the same M covers [0, N*M) once. "
                                 "In eval mode the map is taken by that counter modulo the map count (binding.c "
                                 "eval: map_id = (counter + i) %% num_maps), not drawn at random as in training. "
                                 "NOTE pufferl also swaps the seed when K != 0: train.seed = vec.seed = "
                                 "(--seed + K) %% 2**31 (pufferl.py eval shard_seed), so shards share the CLI "
                                 "seed but not their scenario draws. A replay-mode map dir is refused when "
                                 "K + M exceeds its number of .bin maps.")
    build_parser = sub.add_parser("build", help="replays -> npz shards + meta.json")
    build_parser.add_argument("--run-dir", required=True,
                              help="--out of the run subcommand (holds resolved_benchmark.yaml)")
    build_parser.add_argument("--ckpt", required=True)
    build_parser.add_argument("--out", required=True, help="dataset dir (must be empty)")
    build_parser.add_argument("--device", default="auto", help="auto | cuda | cpu (teacher re-forward)")
    build_parser.add_argument("--max-align-ratio", type=float, default=0.5,
                              help="abort when teacher/replay agreement is worse than this ratio of the one-frame-"
                                   "shifted agreement (see teacher_alignment)")
    build_parser.add_argument("--speed-guard", default="abort", choices=SPEED_GUARD_MODES,
                              help="abort (default: the TT-1a behaviour) stops the build when a replay's obs col0 speed "
                                   "disagrees with agent_f32 col6 by >= SPEED_GUARD_MPS on any frame; report keeps the "
                                   "replay and records its max error / frames over (meta speed_guard_summary). The "
                                   "structural and teacher-alignment guards are not affected.")
    build_parser.add_argument("--guard-fail", default="abort", choices=GUARD_FAIL_MODES,
                              help="abort (default: the TT-1a behaviour) stops the build when a replay fails the structural "
                                   "or the teacher-alignment guard; skip drops that replay and lists it under meta "
                                   "guards_skipped. The guards themselves are not relaxed.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(run(args) if args.command == "run" else build(args))


if __name__ == "__main__":
    main()
