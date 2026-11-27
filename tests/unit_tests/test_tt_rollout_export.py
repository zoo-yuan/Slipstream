"""TT-1a rollout export (scripts/tt_rollout_export.py): body-frame transform on a hand-computed
trajectory, teleport detection, truncation length, shard shapes/dtypes, and the replay decode
path (frame-delta obs codec + ego obs-slot map + alignment guards) on a synthetic .replay.zlib.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import tt_rollout_export as ttx

from pufferlib import viz


FRAMES = 8
OBS_DIM = 16
SPEED_NORM = 60.0


# =====================================================================================
# Body frame (forward = +x, left = +y), hand-computed
# =====================================================================================

def test_to_body_frame_hand_computed():
    # Ego at (100, -50) facing +y (heading pi/2): ahead is +y world, left is -x world.
    xy = np.array([[100.0, -48.5],   # 1.5 m straight ahead
                   [98.6, -50.0],    # 1.4 m to the left (west)
                   [101.0, -49.0]])  # 1 m ahead and 1 m to the right (east)
    local = ttx.to_body_frame(xy, origin=(100.0, -50.0), heading=np.pi / 2)
    # fx = cos(h) dx + sin(h) dy = dy ; fy = -sin(h) dx + cos(h) dy = -dx
    assert np.allclose(local, [[1.5, 0.0], [0.0, 1.4], [1.0, -1.0]], atol=1e-12)

    # Ego at (3, 4), heading 0.6 rad: 2 m ahead and 0.5 m left in world terms
    c, s = np.cos(0.6), np.sin(0.6)
    point = np.array([3.0, 4.0]) + 2.0 * np.array([c, s]) + 0.5 * np.array([-s, c])
    fx = c * (2 * c - 0.5 * s) + s * (2 * s + 0.5 * c)   # = 2c^2 - .5cs + 2s^2 + .5sc = 2
    fy = -s * (2 * c - 0.5 * s) + c * (2 * s + 0.5 * c)  # = -2sc + .5s^2 + 2sc + .5c^2 = 0.5
    assert np.allclose(fx, 2.0) and np.allclose(fy, 0.5)
    assert np.allclose(ttx.to_body_frame(point[None], origin=(3.0, 4.0), heading=0.6), [[2.0, 0.5]], atol=1e-12)


def test_future_in_body_frame_hand_computed():
    H = 3
    # Straight east at 2 m/frame from (0, 0), heading 0: future k = ((k+1)*2, 0).
    xy = np.column_stack([2.0 * np.arange(6), np.zeros(6)])
    future = ttx.future_in_body_frame(xy, np.zeros(6), H)
    assert future.shape == (6, H, 2)
    assert np.allclose(future[0], [[2, 0], [4, 0], [6, 0]])
    assert np.allclose(future[1], [[2, 0], [4, 0], [6, 0]])  # relative to the frame's own pose
    assert np.allclose(future[4], [[2, 0], [0, 0], [0, 0]])  # frames 6+ do not exist -> zero
    assert np.allclose(future[5], 0.0)
    # Same straight motion with a heading of pi/2 (the car faces north but moves east = its right).
    assert np.allclose(ttx.future_in_body_frame(xy, np.full(6, np.pi / 2), H)[0], [[0, -2], [0, -4], [0, -6]])
    # Heading is used per frame: heading pi/2 only at t=0, 0 afterwards.
    heading = np.zeros(6)
    heading[0] = np.pi / 2
    mixed = ttx.future_in_body_frame(xy, heading, H)
    assert np.allclose(mixed[0], [[0, -2], [0, -4], [0, -6]]) and np.allclose(mixed[1], [[2, 0], [4, 0], [6, 0]])


# =====================================================================================
# valid: teleport and truncation
# =====================================================================================

def _straight_xy(frames, step=1.0):
    return np.column_stack([step * np.arange(frames), np.zeros(frames)])


def test_teleport_invalidates_exactly_the_windows_crossing_the_jump():
    T, H, max_step = 12, 3, 2.0  # 1 m/frame straight motion, then one 200 m jump into frame 5
    xy = _straight_xy(T)
    xy[5:, 0] += 200.0
    jumps = ttx.teleport_steps(xy, max_step)
    assert jumps.tolist() == [False] * 5 + [True] + [False] * 6

    counts = {}
    valid = ttx.compute_valid(xy, np.zeros(T, dtype=bool), H, max_step, counts)
    # Frames 0..8 own a complete window (t + 3 <= 11); the jump at frame 5 sits in the windows of
    # t = 2, 3, 4. Frames 5..8 look only past the jump, so they are valid again (window semantics).
    assert valid.tolist() == [True, True, False, False, False, True, True, True, True, False, False, False]
    assert counts[ttx.INVALID_KEYS[1]] == 3 and counts[ttx.INVALID_KEYS[0]] == 3
    # A displacement exactly at the physical bound is still motion.
    assert not ttx.teleport_steps(_straight_xy(T, step=max_step), max_step).any()


def test_collision_or_removal_frame_invalidates_the_windows_crossing_it():
    T, H, max_step = 12, 3, 2.0
    infraction = np.zeros(T, dtype=bool)
    infraction[6] = True  # ego collision (or removal) detected at frame 6
    counts = {}
    valid = ttx.compute_valid(_straight_xy(T), infraction, H, max_step, counts)
    assert valid.tolist() == [True, True, True, False, False, False, True, True, True, False, False, False]
    assert counts[ttx.INVALID_KEYS[2]] == 3 and counts[ttx.INVALID_KEYS[1]] == 0


def test_truncated_tail_has_exactly_T_minus_H_complete_futures():
    T, H, max_step = 10, 3, 2.0
    valid = ttx.compute_valid(_straight_xy(T), np.zeros(T, dtype=bool), H, max_step)
    assert valid.tolist() == [True] * 7 + [False] * 3  # t + H <= T - 1  <=>  t <= 6
    assert valid.sum() == T - H
    assert not ttx.compute_valid(_straight_xy(T), np.zeros(T, dtype=bool), T, max_step).any()  # H == T
    assert not ttx.compute_valid(_straight_xy(2), np.zeros(2, dtype=bool), H, max_step).any()  # T < H


def test_horizon_and_teleport_bound_numbers():
    assert ttx.horizon_steps(0.3) == 27      # 27 * 0.3 s = 8.1 s (E3 ckpt dt)
    assert ttx.horizon_steps(0.0667) == 120  # 120 * 0.0667 s = 8.004 s
    assert ttx.teleport_max_step_m(0.3, 20.0, 0.0) == pytest.approx(6.0)
    assert ttx.teleport_max_step_m(0.3, 20.0, 0.025) == pytest.approx(6.0 + 6 * np.sqrt(2.0) * 0.025)
    with pytest.raises(ValueError):
        ttx.horizon_steps(0.0)


def test_eval_command_matches_what_build_reads(tmp_path):
    ckpt_dir = tmp_path / "models"
    ckpt_dir.mkdir()
    (tmp_path / "config.yaml").write_text("env:\n  dt: 0.3\n")
    ckpt = ckpt_dir / "model.pt"
    ckpt.write_bytes(b"never loaded: build_eval_command only resolves the path")
    out = tmp_path / "out"
    cmd = ttx.build_eval_command(str(ckpt), "/maps/dir", 8, 300, 7, str(out))
    overrides = dict(item.split("=", 1) for item in cmd if "=" in item)
    assert cmd[1:6] == ["-m", "pufferlib.pufferl", "eval", "puffer_drive", "carla"]
    assert overrides["load_model_path"] == str(ckpt)
    assert overrides["eval.map_dir"] == "/maps/dir"
    assert overrides["env.dt"] == "0.3"  # the checkpoint's dt, not the benchmark's 0.0667
    assert overrides["env.scenario_length"] == "300" and overrides["eval.num_scenarios"] == "8"
    assert overrides["eval.action_selection"] == "mean"
    assert overrides["eval.capture_observations"] == "true"
    assert overrides["eval.keep_zlib_replays"] == "true"
    assert overrides["eval.render_scenarios"] == "true"
    assert overrides["train.seed"] == "7" and overrides["vec.seed"] == "7"
    assert overrides["eval.output_dir_name"] == str(out)
    assert overrides["eval.output_subdir"] == "carla" and overrides["wandb"] == "False"
    # build reads exactly where this command tells pufferl to write
    assert ttx.eval_result_dir(out) == out / "carla" / overrides["eval.output_subdir"]
    assert ttx.eval_result_dir(out) / "replays_zlib" == out / "carla" / "carla" / "replays_zlib"
    # worker count = min(8, num_scenarios): this box stays at or below 8 concurrent env workers
    for num_scenarios, expected in ((8, 8), (3, 3), (64, 8)):
        cmd = ttx.build_eval_command(str(ckpt), "/maps/dir", num_scenarios, 300, 7, str(out))
        assert f"vec.num_envs={expected}" in cmd


def _run_overrides(argv):
    """Parse a `run` command line the way main() does and return the key=value eval overrides
    (parser + command assembly only: nothing is executed, the checkpoint is never loaded)."""
    args = ttx.build_parser().parse_args(["run", *argv])
    cmd = ttx.build_eval_command(args.ckpt, args.map_dir, args.num_scenarios, args.scenario_length,
                                 args.seed, args.out, device=args.device, scenario_offset=args.scenario_offset)
    return [item for item in cmd if "=" in item]


def test_run_cli_device_and_scenario_offset_default_add_nothing(tmp_path):
    (tmp_path / "config.yaml").write_text("env:\n  dt: 0.3\n")
    ckpt = tmp_path / "models" / "model.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"never loaded: build_eval_command only resolves the path")
    common = ["--ckpt", str(ckpt), "--map-dir", "/maps/dir", "--num-scenarios", "256",
              "--scenario-length", "300", "--seed", "7"]
    added = ("train.device=", "train.compile=", "eval.scenario_offset=")
    # omitted, and an explicit 0: no TT-2a override reaches pufferl (the pre-TT-2a command)
    for extra in ([], ["--scenario-offset", "0"]):
        items = _run_overrides([*common, "--out", str(tmp_path / "o"), *extra])
        assert not [item for item in items if item.startswith(added)]
    # the rest of the command is untouched
    expected = {"train.seed": "7", "vec.seed": "7", "env.dt": "0.3", "eval.num_scenarios": "256",
                "eval.action_selection": "mean"}
    parsed = dict(item.split("=", 1) for item in items)
    assert {key: parsed[key] for key in expected} == expected


def test_run_cli_device_cpu_pins_cpu_and_no_compile(tmp_path):
    (tmp_path / "config.yaml").write_text("env:\n  dt: 0.3\n")
    ckpt = tmp_path / "models" / "model.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"never loaded")
    items = _run_overrides(["--ckpt", str(ckpt), "--map-dir", "/maps/dir", "--num-scenarios", "256",
                            "--scenario-length", "300", "--seed", "7", "--out", str(tmp_path / "o"),
                            "--device", "cpu"])
    # scripts/g1_eval.py G1_CPU branch: CPU also drops torch.compile
    assert "train.device=cpu" in items and "train.compile=false" in items
    assert not [item for item in items if item.startswith("eval.scenario_offset=")]
    items = _run_overrides(["--ckpt", str(ckpt), "--map-dir", "/maps/dir", "--num-scenarios", "256",
                            "--scenario-length", "300", "--seed", "7", "--out", str(tmp_path / "o"),
                            "--device", "cuda"])
    assert "train.device=cuda" in items and "train.compile=false" not in items


def test_run_cli_scenario_offset_is_passed_through(tmp_path):
    (tmp_path / "config.yaml").write_text("env:\n  dt: 0.3\n")
    ckpt = tmp_path / "models" / "model.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"never loaded")
    # 3 shards x 256 scenarios: window i is [i*256, (i+1)*256), one seed on the command line.
    # Shard 0 has K = 0, which is not passed; shards 1, 2 carry eval.scenario_offset = i*256.
    for shard in range(3):
        items = _run_overrides(["--ckpt", str(ckpt), "--map-dir", "/maps/dir", "--num-scenarios", "256",
                                "--scenario-length", "300", "--seed", "7", "--out", str(tmp_path / f"o{shard}"),
                                "--scenario-offset", str(shard * 256)])
        offsets = [item for item in items if item.startswith("eval.scenario_offset=")]
        assert offsets == ([] if shard == 0 else [f"eval.scenario_offset={shard * 256}"])
        assert "train.seed=7" in items  # the CLI seed; pufferl derives its own shard seed
    # ... = (CLI seed + K) mod 2**31, the value pufferl runs with and run() records as effective_seed
    assert [ttx.shard_seed(7, shard * 256) for shard in range(3)] == [7, 263, 519]
    assert ttx.shard_seed(2**31 - 1, 1) == 0


@pytest.mark.parametrize("argv", [
    ["--scenario-offset", "-1"],  # config_schema: NONNEGATIVE_INT_CONSTRAINT
    ["--scenario-offset", "abc"],
    ["--device", "gpu"],
])
def test_run_cli_rejects_bad_offset_and_device(argv):
    ckpt = Path("never-read.pt")
    with pytest.raises(SystemExit):
        ttx.build_parser().parse_args(["run", "--ckpt", str(ckpt), "--map-dir", "/maps/dir",
                                       "--num-scenarios", "1", "--scenario-length", "300", "--seed", "0",
                                       "--out", "never-created", *argv])


def test_teacher_alignment_check_separates_frames():
    rng = np.random.default_rng(1)
    T = 400
    # eval-time logits, and the teacher's version: small per-class noise (float16/int16 obs rounding)
    eval_logits = rng.normal(size=(T, 12))
    teacher_logits = eval_logits + rng.normal(scale=0.15, size=(T, 12))
    replay_probs, raw_action = ttx.softmax(eval_logits), ttx.softmax(eval_logits).argmax(axis=1)

    stats = ttx.teacher_alignment(ttx.softmax(teacher_logits), replay_probs, raw_action)
    assert stats["teacher_probs_mean_abs_diff"] < 0.01
    assert stats["teacher_probs_shifted_mean_abs_diff"] > 4 * stats["teacher_probs_mean_abs_diff"]
    # a decode shifted by one frame, a wrong teacher, or another agent's stream (wrong slot) must all abort
    with pytest.raises(ValueError, match="not aligned"):
        ttx.teacher_alignment(ttx.softmax(teacher_logits[1:]), replay_probs[:-1], raw_action[:-1])
    with pytest.raises(ValueError, match="not aligned"):
        ttx.teacher_alignment(ttx.softmax(rng.normal(size=(T, 12))), replay_probs, raw_action)
    with pytest.raises(ValueError, match="not aligned"):
        ttx.teacher_alignment(np.roll(replay_probs, 1, axis=1), replay_probs, raw_action)
    # logged output does not change from frame to frame (standstill): a shift is below the obs-rounding
    # noise, so the check is skipped even though teacher == shifted agreement
    flat = np.tile(rng.dirichlet(np.ones(12)), (T, 1))
    still = ttx.teacher_alignment(ttx.softmax(np.log(flat) + rng.normal(scale=0.15, size=(T, 12))), flat,
                                  flat.argmax(axis=1))
    assert still["replay_probs_frame_variation"] < 1e-12
    assert still["teacher_probs_shifted_mean_abs_diff"] == pytest.approx(still["teacher_probs_mean_abs_diff"], rel=0.1)


# =====================================================================================
# Shard
# =====================================================================================

def test_pack_episode_shard_shapes_and_dtypes(tmp_path):
    T, D, H, max_step = FRAMES, OBS_DIM, 3, 6.0
    rng = np.random.default_rng(0)
    xy = np.column_stack([1.0 * np.arange(T), 0.5 * np.arange(T)])  # ~1.12 m/frame
    obs = rng.normal(size=(T, D)).astype(np.float32)
    logits = rng.normal(size=(T, 12)).astype(np.float32)
    action = rng.integers(0, 12, size=T).astype(np.float32)
    ego_state = np.column_stack([xy, np.full(T, 0.4), np.full(T, 7.0)]).astype(np.float32)

    shard, counts = ttx.pack_episode(obs, logits, action, ego_state, np.zeros(T, dtype=bool), H, max_step)
    assert shard["obs"].shape == (T, D) and shard["obs"].dtype == np.float32
    assert shard["action_logits"].shape == (T, 12) and shard["action_logits"].dtype == np.float32
    assert shard["action"].shape == (T,) and shard["action"].dtype == np.float32
    assert shard["ego_state"].shape == (T, 4) and shard["ego_state"].dtype == np.float32
    assert shard["future_xy"].shape == (T, H, 2) and shard["future_xy"].dtype == np.float32
    assert shard["valid"].shape == (T,) and shard["valid"].dtype == np.bool_
    assert shard["valid"].sum() == T - H and counts[ttx.INVALID_KEYS[0]] == H
    assert set(shard) == {"obs", "action_logits", "action", "ego_state", "future_xy", "valid"}
    # future_xy: later positions in each frame's own body frame. World offset after k steps is
    # (k, 0.5 k) (heading 0.4 everywhere): fx = k cos(.4) + 0.5 k sin(.4), fy = -k sin(.4) + 0.5 k cos(.4)
    c, s = np.cos(0.4), np.sin(0.4)
    expected = np.array([[k * (c + 0.5 * s), k * (0.5 * c - s)] for k in (1, 2, 3)])
    assert np.allclose(shard["future_xy"][0], expected, atol=1e-5)
    assert np.allclose(shard["future_xy"][3], expected, atol=1e-5)  # same for every frame with a full window

    path = tmp_path / "shard-0000.npz"
    np.savez(path, **shard)
    with np.load(path) as loaded:
        assert set(loaded.files) == set(shard)
        for name in shard:
            assert loaded[name].dtype == shard[name].dtype and np.array_equal(loaded[name], shard[name])


# =====================================================================================
# Replay decode path: codec + ego slot map + guards (synthetic .replay.zlib through the real encoder)
# =====================================================================================

_ENV = {"num_goals": 1, "goal_radius": 2.0, "reward_conditioning": False, "obs_slots_partners_n": 1,
        "obs_slots_lane_n": 1, "obs_slots_boundary_n": 1, "obs_slots_traffic_controls_n": 1}


def _ego_slot_replay(directory, ego_slot=1, state_speed=None, state_speed_all=None,
                      glitch=None, col7_lie=False, remove_agent0=False):
    """Two active agents; agent index 0 (the ego) sits in obs slot `ego_slot`, agent 1 in the other.
    obs col0 of the ego = (5 + 0.5 t) / 60; state_speed overrides agent 0's agent_f32 col6 (its obs
    no longer matches -> agent 0 unresolvable); state_speed_all overrides both (nobody resolvable);
    glitch = (frame, delta) adds a one-frame m/s glitch to agent 0's state speed (mean-resolution
    still lands on the ego, the per-frame guard trips); col7_lie stamps agent 0's col7 with the
    OTHER slot (the gigaflow stale-map bug); remove_agent0 marks agent 0 removed (active flag kept,
    INVALID position -- the pitt probe shape)."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    other_slot = 1 - ego_slot
    agent_f32 = np.zeros((FRAMES, 2, 13), np.float32)
    agent_i32 = np.zeros((FRAMES, 2, 10), np.int32)
    obs = np.zeros((FRAMES, 2, OBS_DIM), np.float32)
    raw_action = np.full((FRAMES, 2), -1.0, np.float32)
    policy_probs = np.zeros((FRAMES, 2, 12), np.float32)
    for t in range(FRAMES):
        for agent_idx, slot in ((0, ego_slot), (1, other_slot)):
            speed = [5.0 + 0.5 * t, 11.0][agent_idx]
            obs[t, slot, 0] = speed / SPEED_NORM
            for col in range(1, OBS_DIM):  # distinct per slot and per frame: deltas are not values
                obs[t, slot, col] = np.sin(0.3 * t + col + 5.0 * slot) * (col / OBS_DIM)
            agent_f32[t, agent_idx, 0] = 100.0 + 2.0 * t + 10.0 * agent_idx
            agent_f32[t, agent_idx, 1] = -50.0 + 1.0 * t
            agent_f32[t, agent_idx, 3] = 0.25
            if state_speed_all is not None:
                agent_f32[t, agent_idx, 6] = state_speed_all
            elif state_speed is not None and agent_idx == 0:
                agent_f32[t, agent_idx, 6] = state_speed
            else:
                agent_f32[t, agent_idx, 6] = speed
            agent_i32[t, agent_idx, 0] = agent_idx
            agent_i32[t, agent_idx, 3] = 1
            agent_i32[t, agent_idx, 7] = slot
            raw_action[t, slot] = 3.0 + slot
            policy_probs[t, slot] = 1.0 / 12.0
    if glitch is not None:
        frame, delta = glitch
        agent_f32[frame, 0, 6] += delta  # obs stream untouched: a state-side glitch
    if remove_agent0:  # the pitt shape: active flag KEPT, removed + INVALID position
        agent_i32[:, 0, 5] = 1
        agent_f32[:, 0, 0] = ttx.INVALID_POSITION_M
    if col7_lie:  # the gigaflow shape: agent 0's stream lives in ego_slot, col7 says the other
        agent_i32[:, 0, 7] = other_slot
    metrics_f32 = np.zeros((FRAMES, 2, 19), np.float32)
    metrics_f32[FRAMES - 1, 0, ttx.METRICS_COLLISION_IDX] = 1.0  # ego collides on the last frame
    replay = {
        "env": _ENV,
        "agent_f32": agent_f32, "agent_i32": agent_i32, "metrics_f32": metrics_f32,
        "puffer_f32": np.zeros((FRAMES, 2, 15), np.float32),
        "traffic_i16": np.zeros((FRAMES, 1, 3), np.int16),
        "raw_action": raw_action, "clipped_action": raw_action.copy(),
        "value": np.zeros((FRAMES, 2), np.float32), "entropy": np.zeros((FRAMES, 2), np.float32),
        "policy_probs": policy_probs, "obs": obs,
    }
    scenario = {"map_name": "syntheticmap.bin", "num_total_agents": 2, "active_agent_indices": [0, 1]}
    path = Path(directory) / "syntheticmap__seed_7__episode_000003.replay.zlib"
    viz.save_interactive_replay_zlib(scenario, replay, str(path))
    return path, obs, agent_f32


def test_extract_episode_undoes_frame_deltas_and_follows_the_ego_slot(tmp_path):
    path, obs, agent_f32 = _ego_slot_replay(tmp_path, ego_slot=1)  # the ego is NOT obs slot 0
    episode = ttx.extract_episode(path)

    assert episode["provenance"] == {"replay": path.name, "map": "syntheticmap", "seed": 7, "episode": 3}
    assert episode["active_count"] == 2 and episode["obs_dim"] == OBS_DIM
    # codec: (slot, dim, frame) wrapping int16 frame deltas * per-dim scale
    _, chunks = viz.read_replay_zlib(str(path), chunk_names={"obs"})
    assert chunks["obs"].shape == (2, OBS_DIM, FRAMES) and chunks["obs"].dtype == np.int16
    assert np.abs(episode["obs"] - obs[:, 1, :]).max() < 2e-3  # slot 1 = the ego's stream
    assert np.abs(episode["obs"] - obs[:, 0, :]).max() > 0.1  # slot 0 is the other agent
    # reading a stored frame value as the observation is wrong after frame 0 (the deltas are not values)
    assert np.abs(chunks["obs"][1, 5, :].T - chunks["obs"][1, 5, 0]).max() > 100
    assert episode["speed_guard_max_err_mps"] < ttx.SPEED_GUARD_MPS
    assert np.allclose(episode["ego_state"][:, :2], agent_f32[:, 0, :2])
    assert np.allclose(episode["ego_state"][:, 2], 0.25) and np.allclose(episode["ego_state"][:, 3], 5.0 + 0.5 * np.arange(FRAMES))
    assert np.allclose(episode["action"], 4.0)  # raw_action of slot 1
    assert episode["infraction"].tolist() == [False] * (FRAMES - 1) + [True]

    # the same files with the ego in slot 0: the exporter follows the slot map, not a fixed row
    other_dir = tmp_path / "slot0"
    other_dir.mkdir()
    path0, obs0, _ = _ego_slot_replay(other_dir, ego_slot=0)
    episode0 = ttx.extract_episode(path0)
    assert np.abs(episode0["obs"] - obs0[:, 0, :]).max() < 2e-3 and np.allclose(episode0["action"], 3.0)


def test_extract_episode_accepts_reverse_motion_signed_obs_speed(tmp_path):
    # obs col0 is the SIGNED speed, agent_f32 col6 the unsigned one: a reversing ego must pass the guard.
    path, obs, _ = _ego_slot_replay(tmp_path)
    obs[:, 1, 0] = -obs[:, 1, 0]  # the ego (slot 1) backs up
    viz.save_interactive_replay_zlib({}, {"env": _ENV, **viz.read_replay_zlib(str(path))[1], "obs": obs}, str(path))
    episode = ttx.extract_episode(path)
    assert episode["speed_guard_max_err_mps"] < ttx.SPEED_GUARD_MPS
    assert np.all(episode["obs"][:, 0] < 0) and np.all(episode["ego_state"][:, 3] > 0)


def test_extract_episode_skips_a_misaligned_agent_and_takes_the_next_aligned_one(tmp_path):
    # agent 0's state speed says 30 while its obs stream says 5+0.5t: with the resolver agent 0 is
    # simply not a resolvable ego and the next aligned agent (agent 1: speed 11 = slot 0's col0)
    # becomes the ego. The old code aborted; aborting now requires EVERY agent misaligned.
    path, obs, agent_f32 = _ego_slot_replay(tmp_path, state_speed=30.0)
    episode = ttx.extract_episode(path)
    assert episode["ego_agent_idx"] == 1 and episode["ego_obs_slot"] == 0
    assert np.allclose(episode["ego_state"][:, 3], 11.0)
    assert np.allclose(episode["action"], 3.0)  # raw_action of slot 0
    assert episode["speed_guard_pass"] is True


def test_extract_episode_aborts_when_no_agent_resolves(tmp_path):
    path, _, _ = _ego_slot_replay(tmp_path / "all", state_speed_all=30.0)
    with pytest.raises(ValueError, match="no ego candidate"):
        ttx.extract_episode(path)


def test_extract_episode_resolves_the_slot_when_col7_points_elsewhere(tmp_path):
    # The TT-2b root cause (2026-11-27): on multi-agent gigaflow replays agent_i32 col7 is not the
    # obs-slot map (vegas probes: agent 0's true slot 17, col7 0). Agent 0's stream is in slot 1
    # while col7 says 0: the resolver must decode slot 1 and record the stale col7 for the audit.
    path, obs, _ = _ego_slot_replay(tmp_path, ego_slot=1, col7_lie=True)
    episode = ttx.extract_episode(path)
    assert episode["ego_agent_idx"] == 0 and episode["ego_obs_slot"] == 1
    assert episode["ego_slot_col7"] == 0  # the stale map value, kept in provenance
    assert np.abs(episode["obs"] - obs[:, 1, :]).max() < 2e-3  # the ego's stream, not the other's
    assert np.allclose(episode["action"], 4.0)  # slot 1's action stream
    assert episode["speed_guard_pass"] is True


def test_extract_episode_takes_the_next_agent_when_the_first_is_removed(tmp_path):
    # The other TT-2b abort class: agent 0 removed (active flag kept, removed=1, INVALID position).
    path, obs, agent_f32 = _ego_slot_replay(tmp_path, remove_agent0=True)
    episode = ttx.extract_episode(path)
    assert episode["ego_agent_idx"] == 1 and episode["ego_obs_slot"] == 0
    assert np.allclose(episode["ego_state"][:, :2], agent_f32[:, 1, :2])
    assert np.allclose(episode["action"], 3.0)
    assert episode["speed_guard_pass"] is True


def test_extract_episode_report_mode_keeps_the_replay_and_tallies_the_speed_guard(tmp_path):
    # A one-frame 0.3 m/s state glitch: the resolver's mean match still lands on the ego
    # (0.3/8 < SPEED_GUARD_MPS), but the per-frame guard trips exactly once -> report tallies,
    # abort raises. The clean replay stays fully green.
    over, _, _ = _ego_slot_replay(tmp_path / "over", glitch=(3, 0.3))
    episode = ttx.extract_episode(over, speed_guard="report")
    assert episode["speed_guard_pass"] is False and len(episode["obs"]) == FRAMES
    assert episode["speed_guard_frames_over"] == 1
    assert episode["speed_guard_max_err_mps"] == pytest.approx(0.3, abs=0.02)
    with pytest.raises(ValueError, match="speed guard"):
        ttx.extract_episode(over)
    clean, _, _ = _ego_slot_replay(tmp_path / "clean")
    episode = ttx.extract_episode(clean, speed_guard="report")
    assert episode["speed_guard_pass"] is True and episode["speed_guard_frames_over"] == 0
    with pytest.raises(ValueError, match="speed_guard must be one of"):
        ttx.extract_episode(clean, speed_guard="ignore")


def test_teacher_alignment_flags_whether_the_ratio_test_ran():
    rng = np.random.default_rng(0)
    moving = rng.dirichlet(np.ones(12), size=64)  # logged policy output that changes frame to frame
    flat = np.tile(moving[0], (64, 1))  # does not: a frame shift is invisible, so the test is skipped
    stats = ttx.teacher_alignment(moving, moving, moving.argmax(axis=1))
    assert stats["alignment_checked"] is True
    skipped = ttx.teacher_alignment(np.roll(moving, 1, axis=0), flat, moving.argmax(axis=1))
    assert skipped["alignment_checked"] is False  # skipped is not a pass: build counts it separately


class _FlatPolicy(torch.nn.Module):
    """Stand-in teacher for build: forward_eval -> zero logits (a flat 12-class distribution)."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward_eval(self, obs):
        return torch.zeros((len(obs), 12), device=obs.device)


def _build_args(tmp_path, monkeypatch, speed_guard):
    """build argv on a run dir holding one clean and one one-frame-glitch replay (dt 2 s -> H 4).
    The glitch (state-side +0.3 m/s on one frame) keeps the resolver on the ego by mean error but
    trips the per-frame speed guard exactly once -- the report/abort modes' separation under the
    ego-resolver contract (the old all-frames state_speed=30 variant now just resolves agent 1)."""
    run_dir = tmp_path / "run"
    replay_dir = run_dir / "carla" / "carla" / "replays_zlib"
    replay_dir.mkdir(parents=True)
    clean, _, _ = _ego_slot_replay(tmp_path / "clean")
    over, _, _ = _ego_slot_replay(tmp_path / "over", glitch=(3, 0.3))
    clean.rename(replay_dir / clean.name)  # seed 7, episode 3
    over.rename(replay_dir / "syntheticmap__seed_8__episode_000004.replay.zlib")  # sorts after it
    env = {"dt": 2.0, "base_max_speed_mps": 20.0, "max_speed_mps": None, "reward_randomization": False,
           "pose_noise_xy_m": 0.0, "scenario_length": FRAMES, "map_dir": "syntheticmap.bin",
           "simulation_mode": "synthetic", "control_mode": "synthetic"}
    resolved = {"benchmark": {"name": "carla"}, "benchmark_config": {}, "args": {
        "env": env, "train": {"seed": 0}, "eval": {"action_selection": "mean", "num_agents": 1}}}
    (run_dir / "carla" / "carla" / "resolved_benchmark.yaml").write_text(yaml.safe_dump(resolved))
    ckpt = run_dir / "models" / "model.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"not-a-real-checkpoint")
    (ckpt.parent / "config.yaml").write_text(yaml.safe_dump({"env": {"dt": 2.0}}))
    monkeypatch.setattr(ttx, "load_teacher", lambda ckpt_arg, device: _FlatPolicy())
    return ttx.build_parser().parse_args([
        "build", "--run-dir", str(run_dir), "--ckpt", str(ckpt), "--out", str(run_dir / "ds"),
        "--device", "cpu", "--speed-guard", speed_guard])


def test_build_default_aborts_on_a_speed_guard_failure_and_leaves_no_dataset(tmp_path, monkeypatch):
    args = _build_args(tmp_path, monkeypatch, "abort")
    assert ttx.build_parser().parse_args(
        ["build", "--run-dir", "r", "--ckpt", "c", "--out", "o"]).speed_guard == "abort"  # the default
    with pytest.raises(ValueError, match="speed guard"):  # the TT-1a failure mode is untouched
        ttx.build(args)
    assert not (Path(args.out) / "meta.json").exists()
    assert not list(Path(args.out).glob("shard-*.npz"))  # the clean first replay is not kept either


def test_build_report_mode_records_the_speed_guard_in_meta(tmp_path, monkeypatch):
    args = _build_args(tmp_path, monkeypatch, "report")
    assert ttx.build(args) == 0
    meta = json.loads((Path(args.out) / "meta.json").read_text())
    assert meta["speed_guard"] == "report" and meta["num_episodes"] == 2
    clean, over = meta["episodes"]  # sorted by replay name
    assert clean["speed_guard_pass"] is True and clean["speed_guard_frames_over"] == 0
    assert over["speed_guard_pass"] is False and over["speed_guard_frames_over"] == 1
    assert over["speed_guard_max_err_mps"] == pytest.approx(0.3, abs=0.02)
    assert meta["speed_guard_summary"]["episodes_over"] == 1
    assert meta["speed_guard_summary"]["episodes_total"] == 2
    assert meta["speed_guard_summary"]["frames_over"] == 1
    assert meta["speed_guard_summary"]["frames_total"] == 2 * FRAMES
    # the flat logged policy_probs of the fixture: the alignment ratio test cannot run, so nothing is
    # silently counted as checked
    assert meta["teacher_alignment"]["episodes_checked"] == 0
    assert meta["teacher_alignment"]["episodes_skipped_flat_policy_output"] == 2
    with pytest.raises(SystemExit):
        ttx.build_parser().parse_args(["build", "--run-dir", "r", "--ckpt", "c", "--out", "o",
                                       "--speed-guard", "ignore"])


def test_build_guard_fail_skip_drops_and_lists_replays_the_other_guards_reject(tmp_path, monkeypatch):
    args = _build_args(tmp_path, monkeypatch, "report")
    replay_dir = Path(args.run_dir) / "carla" / "carla" / "replays_zlib"
    # a replay whose logged policy output changes frame to frame: the flat stand-in teacher cannot align
    varying, obs_varying, _ = _ego_slot_replay(tmp_path / "varying")
    chunks = viz.read_replay_zlib(str(varying))[1]
    chunks["policy_probs"] = chunks["policy_probs"].copy()  # decoded chunks are read-only buffers
    chunks["policy_probs"][:, 1, :] = np.random.default_rng(1).dirichlet(np.ones(12), size=FRAMES)
    # the encoder takes float observations, not the decoded int16 delta chunk
    viz.save_interactive_replay_zlib({}, {"env": _ENV, **chunks, "obs": obs_varying}, str(varying))
    varying = varying.rename(replay_dir / "syntheticmap__seed_9__episode_000005.replay.zlib")
    # the A1 rollouts' case, now FIXED: agent 0's col7 = -1 (stale/absent slot map) no longer aborts --
    # the resolver finds the true stream and meta records the stale col7 for the audit trail
    noslot, obs_noslot, _ = _ego_slot_replay(tmp_path / "noslot")
    chunks = viz.read_replay_zlib(str(noslot))[1]
    chunks["agent_i32"] = chunks["agent_i32"].copy()
    chunks["agent_i32"][:, 0, ttx.I32_SLOT] = -1
    viz.save_interactive_replay_zlib({}, {"env": _ENV, **chunks, "obs": obs_noslot}, str(noslot))
    noslot = noslot.rename(replay_dir / "syntheticmap__seed_10__episode_000006.replay.zlib")  # sorts first
    # a replay no agent of which resolves (all states misaligned): the structural skip case
    nores, _, _ = _ego_slot_replay(tmp_path / "nores", state_speed_all=30.0)
    nores = nores.rename(replay_dir / "syntheticmap__seed_11__episode_000007.replay.zlib")  # sorts before seed_7

    with pytest.raises(ValueError, match="no ego candidate"):  # the default --guard-fail abort still stops the build
        ttx.build(args)
    assert not (Path(args.out) / "meta.json").exists()
    args = ttx.build_parser().parse_args(
        ["build", "--run-dir", args.run_dir, "--ckpt", args.ckpt, "--out", args.out, "--device", "cpu",
         "--speed-guard", "report", "--guard-fail", "skip"])
    assert ttx.build(args) == 0
    meta = json.loads((Path(args.out) / "meta.json").read_text())
    assert meta["guard_fail"] == "skip" and meta["num_replays_on_disk"] == 5
    assert meta["num_episodes"] == 3  # clean, glitch (report mode), noslot (the fixed A1 case)
    assert meta["speed_guard_summary"]["episodes_over"] == 1
    assert meta["guards_skipped"]["replays"] == 2
    assert meta["guards_skipped"]["by_guard"] == {"structural": 1, "teacher_alignment": 1}
    assert {(item["replay"], item["guard"]) for item in meta["guards_skipped"]["items"]} == {
        (varying.name, "teacher_alignment"), (nores.name, "structural")}
    noslot_ep = [e for e in meta["episodes"] if e["replay"] == noslot.name][0]
    assert noslot_ep["ego_slot_col7"] == -1 and noslot_ep["speed_guard_pass"] is True
    with pytest.raises(SystemExit):
        ttx.build_parser().parse_args(["build", "--run-dir", "r", "--ckpt", "c", "--out", "o",
                                       "--guard-fail", "ignore"])


def test_extract_episode_requires_one_agents_stream_to_resolve(tmp_path):
    path, obs, _ = _ego_slot_replay(tmp_path)
    header, chunks = viz.read_replay_zlib(str(path))
    assert header["obs_layout"] == "agent_dim_frame_delta" and header["active_count"] == 2
    # Swap the two obs streams mid-episode: the frame-delta codec is per slot, so neither slot
    # holds one agent's stream afterwards; the col0-speed resolver fails for both agents.
    swapped = obs.copy()
    swapped[4:] = swapped[4:, ::-1]
    viz.save_interactive_replay_zlib({}, {"env": _ENV, **chunks, "obs": swapped}, str(path))
    with pytest.raises(ValueError, match="no ego candidate"):
        ttx.extract_episode(path)


def test_run_cli_num_maps_matches_the_pool(tmp_path):
    # The carla benchmark pins env.num_maps=8 (pufferlib/config/evaluation/benchmark.yaml); a 4-map pool was
    # rejected at init on lab42 (TT-2a first launch, 2026-11-27 00:28): "requests 8 maps but only 4 are available".
    (tmp_path / "config.yaml").write_text("env:\n  dt: 0.3\n")
    ckpt = tmp_path / "models" / "model.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"never loaded: build_eval_command only resolves the path")
    pool = tmp_path / "pool"
    pool.mkdir()
    for i in range(4):
        (pool / f"m{i}.bin").write_bytes(b"")
    base = ["--ckpt", str(ckpt), "--num-scenarios", "8", "--scenario-length", "300", "--seed", "7"]
    items = _run_overrides([*base, "--map-dir", str(pool), "--out", str(tmp_path / "o1")])
    assert "env.num_maps=4" in items
    items = _run_overrides([*base, "--map-dir", str(pool / "m0.bin"), "--out", str(tmp_path / "o2")])
    assert "env.num_maps=1" in items
    items = _run_overrides([*base, "--map-dir", str(tmp_path / "does-not-exist"), "--out", str(tmp_path / "o3")])
    assert not [item for item in items if item.startswith("env.num_maps=")]
