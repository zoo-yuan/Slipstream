#!/usr/bin/env python3
"""TT-1b open-loop evaluation of the exported trajectory teacher (scripts/tt_traj_teacher.py export).

On every valid frame of the VALIDATION episodes recorded in the teacher's meta (episode-level
split, never trained on), condition on obs and sample the flow:

  single_sample  one plan per frame (Euler, --steps)
  best_of_16     --samples plans per frame; keep the one closest to the REALIZED position 1 s
                 ahead (k = round(1 s / dt)). Oracle reranking: the rule reads the ground truth to
                 select, so it upper-bounds what a learned selector could reach.
  constant_velocity  straight ahead in the body frame at the current unsigned speed, zero curvature
  zero_displacement  the car does not move

Reported per horizon (1/2/4/8 s nominal; the step index k = round(seconds / dt) is printed with
the actual k * dt): ADE@k = mean Euclidean error over steps 1..k, FDE@k = error at step k, metres,
averaged over frames. Plus the action top-1 agreement (auxiliary head argmax vs the teacher's
re-forward argmax and vs the dataset's raw action) and the per-episode teacher-vs-CV count.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from tt_traj_teacher import (TrajTeacher, ade_fde, constant_velocity_future, episode_mask,  # noqa: E402
                            git_commit, horizon_index, load_datasets, predict_set,
                            select_best_of_n, stack_frames, zero_future)

METHODS = ("single_sample", "best_of_n", "constant_velocity", "zero_displacement")


def evaluate(args):
    started = time.time()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    bundle = torch.load(args.teacher, map_location="cpu", weights_only=False)
    meta, config = bundle["meta"], bundle["config"]
    H, dt = int(meta["H"]), float(meta["dt"])
    model = TrajTeacher(**config)
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()

    split = meta["split"]
    dataset_dirs = split.get("val_dirs") or split["train_dirs"]
    datasets = load_datasets([Path(path) for path in dataset_dirs])
    frames = stack_frames([episode for dataset in datasets for episode in dataset["episodes"]])
    mask = episode_mask(frames["episode_id"], split["val_episode_ids"])
    if int(mask.sum()) != int(split["val_frames"]):
        raise SystemExit(f"validation frames on disk {int(mask.sum())} != recorded split "
                         f"{split['val_frames']}: the dataset changed after training")
    if not mask.any():
        raise SystemExit("no validation frame: train with --val-data or --val-frac")
    obs = torch.as_tensor(frames["obs"][mask]).to(device)
    ground_truth = frames["future_xy"][mask]
    ego_state = frames["ego_state"][mask]
    episode_ids = frames["episode_id"][mask]
    num_frames = len(ground_truth)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    single = predict_set(model, obs, 1, args.steps, generator, args.batch_size)[:, 0]
    samples = predict_set(model, obs, args.samples, args.steps, generator, args.batch_size)
    k_select = horizon_index(dt, args.select_seconds, H)
    best = select_best_of_n(samples, ground_truth, k_select)
    baselines = {"single_sample": single, "best_of_n": best["trajectory"],
                 "constant_velocity": constant_velocity_future(ego_state, dt, H),
                 "zero_displacement": zero_future(num_frames, H)}

    horizons = []
    for seconds in args.horizons:
        k = horizon_index(dt, seconds, H)
        row = {"seconds_nominal": float(seconds), "k": k, "seconds_actual": k * dt}
        for name in METHODS:
            ade, fde = ade_fde(baselines[name], ground_truth, k)
            row[name] = {"ade_m": float(ade.mean()), "fde_m": float(fde.mean())}
        row["single_beats_constant_velocity"] = (
            row["single_sample"]["ade_m"] < row["constant_velocity"]["ade_m"]
            and row["single_sample"]["fde_m"] < row["constant_velocity"]["fde_m"])
        horizons.append(row)

    # Per-episode comparison at the longest horizon: is the margin carried by every episode?
    full = horizon_index(dt, max(args.horizons), H)
    per_episode = []
    for episode_id in sorted(set(episode_ids.tolist())):
        sel = episode_ids == episode_id
        entry = {"episode_id": episode_id, "frames": int(sel.sum())}
        for name in ("single_sample", "constant_velocity"):
            ade, fde = ade_fde(baselines[name][sel], ground_truth[sel], full)
            entry[name] = {"ade_m": float(ade.mean()), "fde_m": float(fde.mean())}
        entry["single_better_ade"] = entry["single_sample"]["ade_m"] < entry["constant_velocity"]["ade_m"]
        entry["single_better_fde"] = entry["single_sample"]["fde_m"] < entry["constant_velocity"]["fde_m"]
        per_episode.append(entry)

    with torch.no_grad():
        aux_argmax = model.action_head(model.encode(obs)).argmax(-1).cpu().numpy()
    teacher_argmax = frames["action_logits"][mask].argmax(axis=1)
    raw_action = frames["action"][mask]
    speed = ego_state[:, 3].astype(np.float64)
    action = {
        "aux_top1_vs_teacher_reforward_argmax": float((aux_argmax == teacher_argmax).mean()),
        "aux_top1_vs_raw_action": float((aux_argmax == raw_action).mean()),
        "teacher_reforward_argmax_vs_raw_action": float((teacher_argmax == raw_action).mean()),
    }
    result = {
        "schema": "tt_eval_open_loop_v1",
        "teacher": str(Path(args.teacher).resolve()),
        "teacher_ckpt": meta["ckpt"], "source_datasets": meta["source_datasets"],
        "split_kind": split["kind"], "code": git_commit(),
        "denominators": {
            "frames": num_frames, "episodes": len(per_episode),
            "val_episode_ids": split["val_episode_ids"],
            "dt": dt, "H": H, "horizon_seconds": H * dt,
            "stopped_frames_speed_lt_0.1_mps": int((speed < 0.1).sum()),
            "speed_mps": {q: float(v) for q, v in zip(("min", "p25", "p50", "p75", "max"),
                                                       np.quantile(speed, (0, .25, .5, .75, 1)))},
            "gt_end_displacement_m_p50": float(np.median(np.linalg.norm(ground_truth[:, -1], axis=-1))),
        },
        "sampling": {"euler_steps": args.steps, "samples_for_best_of_n": args.samples, "seed": args.seed,
                     "device": str(device)},
        "best_of_n_selection": {
            "rule": "per frame, keep the sample closest to the realized position at the 1 s index "
                    "(k = round(1 s / dt)); ORACLE, uses ground truth to select",
            "k_select": k_select, "seconds_actual": k_select * dt,
            "mean_selection_score_m": float(best["selection_score"].mean()),
        },
        "action_top1_agreement": action,
        "horizons": horizons,
        "per_episode": per_episode,
        "episodes_single_better_than_constant_velocity": {
            "ade": int(sum(e["single_better_ade"] for e in per_episode)),
            "fde": int(sum(e["single_better_fde"] for e in per_episode)),
            "of": len(per_episode),
        },
        "single_sample_beats_constant_velocity_every_horizon": all(
            row["single_beats_constant_velocity"] for row in horizons),
        "wall_seconds": time.time() - started,
    }
    out_path = Path(args.out).resolve() if args.out else Path(args.teacher).with_suffix(".eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))

    print(f"teacher {result['teacher']} step {meta['ckpt']['step']} | {num_frames} frames / "
          f"{len(per_episode)} validation episodes | dt {dt} H {H}")
    print("| horizon (nominal / actual) | single ADE | single FDE | best-of-%d ADE | best-of-%d FDE | "
          "const-vel ADE | const-vel FDE | zero ADE | zero FDE | single < CV |"
          % (args.samples, args.samples))
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in horizons:
        s, b, c, z = (row[name] for name in METHODS)
        print(f"| {row['seconds_nominal']:g} s / {row['seconds_actual']:.2f} s (k={row['k']}) "
              f"| {s['ade_m']:.3f} | {s['fde_m']:.3f} | {b['ade_m']:.3f} | {b['fde_m']:.3f} "
              f"| {c['ade_m']:.3f} | {c['fde_m']:.3f} | {z['ade_m']:.3f} | {z['fde_m']:.3f} "
              f"| {'yes' if row['single_beats_constant_velocity'] else 'NO'} |")
    print(json.dumps({"action_top1_agreement": action,
                      "episodes_single_better_than_constant_velocity": result[
                          "episodes_single_better_than_constant_velocity"],
                      "beats_cv_every_horizon": result["single_sample_beats_constant_velocity_every_horizon"],
                      "out": str(out_path)}, indent=1))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", required=True, help="traj_teacher.pt written by tt_traj_teacher.py export")
    parser.add_argument("--out", default=None, help="json path (default <teacher>.eval.json)")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=16, help="Euler steps per sample")
    parser.add_argument("--select-seconds", type=float, default=1.0, help="best-of-N selection horizon")
    parser.add_argument("--horizons", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = parser.parse_args()
    return evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
