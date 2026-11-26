"""Offline BC trainer for G1 IL finetune v2 (single arm, full net, LR 1e-5).

Data: G1 eval replays (obs chunk, teacher-forced, same distribution as G1 eval)
      + labels from scripts/il_labeler.py applied to the bin's ego log_trajectory.
Loss: soft cross-entropy against the 12-class jerk grid.
Out:   artifacts/g1/il_bc/{labels/<bag>.npz, ckpt/model_bc_*.pt, train_log.csv}

Usage (lab42):
  PYTHONPATH=$PWD .venv/bin/python scripts/il_bc_train.py \
    --bins artifacts/g1/scenarios --replays artifacts/g1/eval/E3 \
    --ckpt <abs E3 ckpt> --out artifacts/g1/il_bc --steps 400
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from il_labeler import label_trajectory  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


class _StubEnv:
    """Drive reads dimension/flag attrs. Feature dims are recovered FROM the
    checkpoint state_dict (encoder first-layer shapes), so this works for any
    checkpoint without reconstructing the real env."""
    def __init__(self, env_cfg=None, feat=None):
        from pufferlib.ocean.drive import binding
        c = env_cfg or {}
        # E3 checkpoint measured dims (encoder.0.weight shapes, 2026-11-20)
        f = {"ego": 11, "partner": 11, "lane": 10, "boundary": 6, "traffic": 7, "goal": 3, "reward_coefs": 25}  # after_onehot: 7-2+4+5=14; context: 25+3=28 (both measured from ckpt)
        f.update(feat or {})
        self.dynamics_model_flag = binding.DYNAMICS_MODEL_JERK
        self.dynamics_model = "jerk"
        self.ego_features = f.get("ego", 11)
        self.partner_features = f.get("partner", 21)
        self.lane_features = f.get("lane", 10)
        self.boundary_features = f.get("boundary", 6)
        self.traffic_control_features = f.get("traffic", 14)
        self.goal_dim = f.get("goal", 3)
        self.num_reward_coefs = f.get("reward_coefs", 18)
        self.obs_slots_partners_n = c.get("obs_slots_partners_n") or 20
        self.obs_slots_lane_kept = c.get("obs_slots_lane_n", 70)
        self.obs_slots_boundary_kept = c.get("obs_slots_boundary_n", 50)
        self.obs_slots_traffic_controls_n = c.get("obs_slots_traffic_controls_n", 4)
        class _AS:
            def __init__(self): self.shape = (12,)
        self.single_action_space = _AS()


def _feat_dims_from_sd(sd):
    """encoder first-layer weight shapes -> per-slot feature dims."""
    def probe(*keys):
        for k in keys:
            if k in sd: return int(sd[k].shape[1])
        return None
    # traffic probe reads the AFTER-onehot dim; DriveBackbone re-derives
    # after_onehot = (features - 2) + NUM_TYPES(4) + NUM_STATES(5) -> invert it.
    t_after = probe("actor_backbone.traffic_control_encoder.0.weight", "critic_backbone.traffic_control_encoder.0.weight")
    return {
        "partner": probe("actor_backbone.partner_encoder.0.weight", "critic_backbone.partner_encoder.0.weight"),
        "lane": probe("actor_backbone.lane_encoder.0.weight", "critic_backbone.lane_encoder.0.weight"),
        "boundary": probe("actor_backbone.boundary_encoder.0.weight", "critic_backbone.boundary_encoder.0.weight"),
        "traffic": (t_after - 7) if t_after is not None else None,
    }


def load_policy(ckpt: str):
    import yaml
    from pufferlib.ocean import torch as ocean_torch
    run_dir = Path(ckpt).parent
    if not (run_dir / "config.yaml").is_file():
        run_dir = run_dir.parent
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    sd = torch.load(ckpt, map_location="cuda", weights_only=False)
    if isinstance(sd, dict) and not all(torch.is_tensor(v) for v in sd.values()):
        for k in ("policy_state_dict", "state_dict", "policy"):
            if isinstance(sd.get(k), dict):
                sd = sd[k]; break
    feat = _feat_dims_from_sd(sd)
    policy = ocean_torch.Drive(_StubEnv(cfg.get("env"), feat), **cfg["policy"])
    policy.load_state_dict(sd)
    policy = policy.to('cuda').eval()
    return policy


def build_dataset(bins_dir: Path, replays_dir: Path, out_dir: Path, dt: float = 0.1):
    """For each bag with both a bin and an E3 replay zlib: labels npz + obs npy."""
    import data_utils.mirror_map_bin as mbin
    from pufferlib.viz import read_replay_zlib

    lab_dir = out_dir / "labels"; lab_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    pairs = []
    import numpy as _np
    def _load(npz_path):
        d = _np.load(npz_path)
        return {"obs": d["obs"], "labels": d["labels"]}
    for z in sorted(replays_dir.glob("**/*.replay.zlib")):
        bag = z.stem.split("__")[0]  # e.g. apollo__white-rhino-2979....bag
        cand = list(bins_dir.glob(bag + "*.bin"))
        if not cand:
            continue
        binp = cand[0]
        npz = lab_dir / (bag + ".npz")
        if not npz.exists():
            d = mbin.read_bin(binp)
            ego = d["agents"][0]
            T = ego["T"]
            raw = np.frombuffer(ego["raw"], dtype=np.float32).reshape(10, T) \
                if isinstance(ego.get("raw"), (bytes, bytearray)) else None
            if raw is None:  # cols layout fallback via mbin read (x y z h vx vy len wid hgt)
                cols = ego["cols"]
                raw = np.stack([cols[k] for k in ("x", "y", "z", "h", "vx", "vy", "len", "wid", "hgt")])
            # NOTE y/h signs: bins store post-transform world coords used by eval.
            traj = {"x": raw[0].astype(np.float64), "y": raw[1].astype(np.float64),
                    "h": raw[3].astype(np.float64)}
            labels = label_trajectory(traj, dt=dt)
            H, ch = read_replay_zlib(str(z))
            raw = np.asarray(ch["obs"], dtype=np.float32)  # (slot, D, T) int16-quantized
            scale = np.asarray(ch["obs_scale"], dtype=np.float32)  # (D,)
            obs = (raw[0] * scale[:, None]).T  # dequantize -> (T, D) float
            Tm = min(len(labels), obs.shape[0])
            np.savez_compressed(npz, labels=labels[:Tm].astype(np.float32),
                                obs=obs[:Tm])
        pairs.append(_load(npz))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", required=True)
    ap.add_argument("--replays", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--gate-every", type=int, default=200, help="save ckpt every N steps for the CARLA gate")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    pairs = build_dataset(Path(args.bins), Path(args.replays), out)
    if not pairs:
        print("no bag pairs found", file=sys.stderr); sys.exit(2)
    X = np.concatenate([p["obs"] for p in pairs], axis=0)
    Y = np.concatenate([p["labels"] for p in pairs], axis=0)
    stats = {"n_frames": int(len(X)), "obs_dim": int(X.shape[1]),
             "bags": [str(p) for p in pairs],
             "label_argmax_hist": np.bincount(Y.argmax(1), minlength=12).tolist()}
    (out / "labeler_stats.json").write_text(json.dumps(stats, indent=1))
    print("[data]", stats["n_frames"], "frames from", len(pairs), "bags; argmax hist:", stats["label_argmax_hist"])

    policy = load_policy(args.ckpt)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    Xt = torch.from_numpy(X).cuda(); Yt = torch.from_numpy(Y).cuda()
    N = len(Xt); rng = np.random.default_rng(42)
    log_rows = []
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, N, size=min(args.batch, N))
        xb, yb = Xt[idx], Yt[idx]
        fwd = policy.forward_eval(xb)
        logits = fwd[0] if isinstance(fwd, tuple) else fwd  # (B, 12) logits or probs
        loss = -(yb * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 20 == 0 or step == 1:
            acc = (logits.argmax(-1) == yb.argmax(-1)).float().mean().item()
            print(f"[bc] step {step} loss {loss.item():.4f} argmax-acc {acc:.3f}", flush=True)
            log_rows.append({"step": step, "loss": loss.item(), "acc": acc})
        if step % args.gate_every == 0 or step == args.steps:
            torch.save(policy.state_dict(), out / "ckpt" / f"model_bc_{step}.pt")
    with open(out / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "loss", "acc"]); w.writeheader(); w.writerows(log_rows)
    print("[done] ckpts:", sorted(p.name for p in (out / "ckpt").glob("*.pt")))


if __name__ == "__main__":
    main()
