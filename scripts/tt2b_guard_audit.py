#!/usr/bin/env python3
"""TT-2b guard audit (read-only diagnostic): which TT-1a build guards would drop which replays.

scripts/tt_rollout_export.py build aborts on the first replay that fails a guard. On the TT-2a A1
rollouts (real maps) the first abort was the obs/agent_f32 SPEED guard, not the teacher-alignment
one. This script runs every check of extract_episode / build on every replay of --run-dir and
tabulates the outcome per replay instead of aborting; it writes one json (--out) and no dataset.

Per replay, in the order of the build:
  structural   obs_layout, chunk frame counts, ego slot constant + in range, ego active on every frame
  speed        max over frames of ||obs col0 * speed_to_mps| - agent_f32 speed| (build: abort at
               >= SPEED_GUARD_MPS) and the number of frames over it
  alignment    teacher re-forward on the decoded obs vs the logged policy_probs
               (teacher_alignment, max_align_ratio): the build aborts when it raises
The decode itself (dequantize_obs, slot map) is the build's own code, imported, not copied.

  audit --run-dir DIR --ckpt CKPT --out FILE [--device cpu] [--max-align-ratio 0.5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from tt_rollout_export import (OBS_COL_SPEED, REPLAY_CHUNKS, REPLAY_STEM_RE, SPEED_GUARD_MPS,  # noqa: E402
                               EGO_IDX, I32_ACTIVE, I32_SLOT, dequantize_obs, eval_result_dir,
                               load_teacher, softmax, teacher_alignment, teacher_logits)


def decode_replay(replay_path):
    """extract_episode without its speed guard: the same structural guards, the speed error returned."""
    import pufferlib.viz

    match = REPLAY_STEM_RE.match(Path(replay_path).name[: -len(".replay.zlib")])
    if match is None:
        raise ValueError(f"{replay_path}: unexpected replay name")
    header, chunks = pufferlib.viz.read_replay_zlib(str(replay_path), chunk_names=set(REPLAY_CHUNKS))
    if header.get("obs_layout") != "agent_dim_frame_delta":
        raise ValueError(f"{replay_path}: unexpected obs_layout {header.get('obs_layout')!r}")
    agent_f32 = chunks["agent_f32"]
    agent_i32 = chunks["agent_i32"]
    T, agent_cap, _ = agent_f32.shape
    active_count, obs_dim, frames_obs = chunks["obs"].shape
    if not (frames_obs == T == chunks["raw_action"].shape[0] == chunks["policy_probs"].shape[0]):
        raise ValueError(f"{replay_path}: chunk frame counts disagree")
    if EGO_IDX >= agent_cap or active_count < 1:
        raise ValueError(f"{replay_path}: agent_cap {agent_cap}, active_count {active_count}")
    slots = np.unique(agent_i32[:T, EGO_IDX, I32_SLOT])
    if slots.size != 1 or not (0 <= int(slots[0]) < active_count):
        raise ValueError(f"{replay_path}: ego obs slot (agent_i32 col {I32_SLOT}) is {slots.tolist()}, "
                         f"expected one constant slot in [0, {active_count})")
    slot = int(slots[0])
    if not np.all(agent_i32[:T, EGO_IDX, I32_ACTIVE] == 1):
        raise ValueError(f"{replay_path}: ego (agent index {EGO_IDX}) is not active on every frame")
    obs = dequantize_obs(chunks["obs"], chunks["obs_scale"], slot)
    if obs.shape != (T, obs_dim):
        raise ValueError(f"{replay_path}: decoded obs {obs.shape} != ({T}, {obs_dim})")
    speed_norm = float(header["scales"]["speed_to_mps"])
    speed = agent_f32[:T, EGO_IDX, 6].astype(np.float64)
    speed_err = np.abs(np.abs(obs[:, OBS_COL_SPEED].astype(np.float64) * speed_norm) - speed)
    return {"obs": obs, "action": chunks["raw_action"][:T, slot].astype(np.float32),
            "policy_probs": chunks["policy_probs"][:T, slot].astype(np.float32),
            "speed_err": speed_err, "frames": T, "replay": Path(replay_path).name}


def audit(args):
    started = time.time()
    replay_dir = eval_result_dir(args.run_dir) / "replays_zlib"
    replay_paths = sorted(replay_dir.glob("*.replay.zlib"))
    if not replay_paths:
        raise SystemExit(f"no .replay.zlib under {replay_dir}")
    device = args.device if args.device != "auto" else "cpu"
    policy = load_teacher(args.ckpt, device)
    rows = []
    for index, replay_path in enumerate(replay_paths):
        row = {"replay": replay_path.name}
        try:
            episode = decode_replay(replay_path)
        except ValueError as error:
            row["structural_error"] = str(error)
            rows.append(row)
            continue
        row["frames"] = int(episode["frames"])
        row["speed_err_max_mps"] = float(episode["speed_err"].max())
        row["speed_guard_frames_over"] = int((episode["speed_err"] >= SPEED_GUARD_MPS).sum())
        row["speed_guard_pass"] = row["speed_guard_frames_over"] == 0
        logits = teacher_logits(policy, episode["obs"])
        try:
            row.update(teacher_alignment(softmax(logits), episode["policy_probs"], episode["action"],
                                         max_ratio=args.max_align_ratio))
            row["alignment_pass"] = True
        except ValueError as error:
            row["alignment_pass"] = False
            row["alignment_error"] = str(error)
        rows.append(row)
        print(f"[{index + 1}/{len(replay_paths)}] {replay_path.name}: speed_err_max "
              f"{row['speed_err_max_mps']:.3f} (over {row['speed_guard_frames_over']}/{row['frames']}) "
              f"mean|dp| {row.get('teacher_probs_mean_abs_diff', float('nan')):.4f} "
              f"shifted {row.get('teacher_probs_shifted_mean_abs_diff', float('nan')):.4f} "
              f"align {'ok' if row['alignment_pass'] else 'FAIL'}", flush=True)

    structural = [row for row in rows if "structural_error" in row]
    decoded = [row for row in rows if "structural_error" not in row]
    speed_fail = [row for row in decoded if not row["speed_guard_pass"]]
    aligned = [row for row in decoded if row["alignment_pass"]]
    speed_fail_aligned = [row for row in speed_fail if row["alignment_pass"]]
    speed_pass = [row for row in decoded if row["speed_guard_pass"]]

    def summary(subset, name):
        if not subset:
            return {name: {"replays": 0}}
        return {name: {
            "replays": len(subset),
            "frames": int(sum(row["frames"] for row in subset)),
            "frames_over_speed_guard": int(sum(row["speed_guard_frames_over"] for row in subset)),
            "speed_err_max_mps_max": float(max(row["speed_err_max_mps"] for row in subset)),
            "speed_err_max_mps_median": float(np.median([row["speed_err_max_mps"] for row in subset])),
            "alignment_pass_replays": int(sum(row["alignment_pass"] for row in subset)),
            "teacher_probs_mean_abs_diff_max": float(max(row["teacher_probs_mean_abs_diff"] for row in subset)),
            "teacher_argmax_agreement_with_raw_action_min": float(
                min(row["teacher_argmax_agreement_with_raw_action"] for row in subset)),
        }}

    result = {
        "schema": "tt2b_guard_audit_v1",
        "run_dir": str(Path(args.run_dir).resolve()), "ckpt": str(Path(args.ckpt).resolve()),
        "speed_guard_mps": SPEED_GUARD_MPS, "max_align_ratio": args.max_align_ratio, "device": device,
        "replays": len(rows), "structural_fail_replays": len(structural), "decoded_replays": len(decoded),
        **summary(decoded, "decoded"),
        **summary(speed_pass, "speed_guard_pass"),
        **summary(speed_fail, "speed_guard_fail"),
        **summary(speed_fail_aligned, "speed_guard_fail_alignment_pass"),
        **summary([row for row in decoded if not row["alignment_pass"]], "alignment_fail"),
        "build_reachable_replays": len([row for row in decoded if row["speed_guard_pass"] and row["alignment_pass"]]),
        "wall_seconds": time.time() - started,
        "episodes": rows,
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print(json.dumps({key: value for key, value in result.items() if key != "episodes"}, indent=1))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    audit_parser = sub.add_parser("audit", help="tabulate the build guards over every replay; writes json only")
    audit_parser.add_argument("--run-dir", required=True, help="--out of tt_rollout_export.py run")
    audit_parser.add_argument("--ckpt", required=True)
    audit_parser.add_argument("--out", required=True)
    audit_parser.add_argument("--device", default="cpu")
    audit_parser.add_argument("--max-align-ratio", type=float, default=0.5)
    args = parser.parse_args()
    return audit(args)


if __name__ == "__main__":
    sys.exit(main())
