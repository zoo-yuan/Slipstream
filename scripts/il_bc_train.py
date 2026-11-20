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


def load_policy(ckpt: str):
    from pufferlib.ocean.evaluation_utils import evaluation_utils as eu
    models = eu.load_checkpoint_architecture(ckpt, device="cuda")
    policy = models["policy"] if isinstance(models, dict) else models[0]
    policy.eval()
    return policy


def build_dataset(bins_dir: Path, replays_dir: Path, out_dir: Path, dt: float = 0.1):
    """For each bag with both a bin and an E3 replay zlib: labels npz + obs npy."""
    import data_utils.mirror_map_bin as mbin
    from pufferlib.viz import read_replay_zlib

    lab_dir = out_dir / "labels"; lab_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    pairs = []
    for z in sorted(replays_dir.glob("**/*.replay.zlib")):
        bag = z.stem.split("__")[0]
        binp = bins_dir / (bag + ".bin")
        if not binp.exists():
            continue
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
            obs = np.asarray(ch["obs"], dtype=np.float32)  # (1, D, T)
            obs = obs[0].T  # (T, D)
            Tm = min(len(labels), obs.shape[0])
            np.savez_compressed(npz, labels=labels[:Tm].astype(np.float32),
                                obs=obs[:Tm])
        pairs.append(npz)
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
             "bags": [p.stem for p in pairs],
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
        logits = policy(xb)  # (B, 12) via PolicyModule forward on obs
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
