#!/usr/bin/env python3
"""probe_obs_layout.py — TT-2b 前提探针（2026-11-27）：A1 真实地图回放里 obs 列的真实语义。

问题：tt_rollout_export.extract_episode 假设 obs col0 = ego 带符号速度 / speed_norm，
speed 守卫在 ~70% A1 回放失败（err p50 3.5-4.8 / p90≈10 m/s）。本脚本对每个回放：
  1. 打印 header 全键 + scales + 各 chunk shape；
  2. 检查 agent 索引 0 的状态（slot/active/removed）；
  3. 枚举「全程 active + 槽位恒定」的候选 ego；
  4. 对候选 ego 解码 obs，把每一列与 agent_f32 的字段（speed/heading/x/y）做匹配，
     找出哪一列才是速度（|col*norm − speed| 最小），并打印前几列的数值范围。
用法（lab42，cwd=Slipstream 主检出或 tt lane）：
  .venv/bin/python probe_obs_layout.py 'glob/pattern.replay.zlib' [n=3]
"""
import glob
import sys

import numpy as np

import pufferlib.viz
from tt_rollout_export import dequantize_obs  # 同一解码器，保证口径一致

I32_ACTIVE, I32_REMOVED, I32_SLOT = 3, 5, 7
F32_X, F32_Y, F32_H, F32_SPD = 0, 1, 3, 6


def main() -> None:
    pat = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    zs = sorted(glob.glob(pat))[:n]
    print(f"probing {len(zs)} replays")
    for z in zs:
        h, ch = pufferlib.viz.read_replay_zlib(
            z, chunk_names={"obs", "obs_scale", "agent_f32", "agent_i32"}
        )
        print("=" * 100)
        print(z.rsplit("/", 1)[-1])
        print("header keys:", sorted(h.keys()))
        for k in sorted(h.keys()):
            if k not in ("scales",):
                v = h[k]
                if isinstance(v, (int, float, str, bool)) or v is None:
                    print(f"  {k} = {v!r}")
        print("scales:", h.get("scales"))
        ai, af = ch["agent_i32"], ch["agent_f32"]
        T, cap, _ = af.shape
        A, D, F = ch["obs"].shape
        print(f"T={T} agent_cap={cap} active_count={A} obs_dim={D} frames={F}")
        print("agent0: slots=", np.unique(ai[:, 0, I32_SLOT]).tolist(),
              "active=", np.unique(ai[:, 0, I32_ACTIVE]).tolist(),
              "removed=", np.unique(ai[:, 0, I32_REMOVED]).tolist())
        cands = []
        for i in range(cap):
            s = np.unique(ai[:, i, I32_SLOT])
            if s.size == 1 and 0 <= s[0] < A and np.all(ai[:, i, I32_ACTIVE] == 1):
                cands.append((i, int(s[0])))
        print(f"candidate egos (active all frames + const slot): n={len(cands)} first={cands[:6]}")
        if not cands:
            continue
        i, slot = cands[0]
        obs = dequantize_obs(ch["obs"], ch["obs_scale"], slot)  # (T, D)
        speed = af[:T, i, F32_SPD].astype(np.float64)
        norm = float(h["scales"]["speed_to_mps"])
        print(f"probe ego agent_idx={i} slot={slot}: speed mean={speed.mean():.2f} max={speed.max():.2f} mps")
        scored = sorted(
            ((k, float(np.abs(np.abs(obs[:, k].astype(np.float64)) - speed).mean())) for k in range(D)),
            key=lambda kv: kv[1],
        )[:3]
        print(f"cols with |col| ≈ speed(mps): {[(k, round(v, 3)) for k, v in scored]}")
        scored2 = sorted(
            ((k, float(np.abs(np.abs(obs[:, k].astype(np.float64) * norm) - speed).mean())) for k in range(D)),
            key=lambda kv: kv[1],
        )[:3]
        print(f"cols with |col*{norm}| ≈ speed: {[(k, round(v, 3)) for k, v in scored2]}")
        # 交叉探针：col0*60 对「所有 agent 的速度」的匹配（判槽位映射 vs 列语义）
        c0 = obs[:, 0].astype(np.float64) * norm
        js = sorted(
            ((j, float(np.abs(c0 - af[:T, j, F32_SPD].astype(np.float64)).mean()))
             for j in range(cap) if np.any(ai[:T, j, I32_ACTIVE] == 1)),
            key=lambda kv: kv[1],
        )[:4]
        print(f"col0*{norm} vs 各 agent 速度 best: {[(j, round(v, 3)) for j, v in js]}（probe ego = agent {i}）")
        # 反向：agent i 的速度对每个 slot 的 col0
        si = sorted(
            ((s, float(np.abs(np.abs(dequantize_obs(ch["obs"], ch["obs_scale"], s)[:, 0].astype(np.float64) * norm) - speed).mean()))
             for s in range(min(A, 48))),
            key=lambda kv: kv[1],
        )[:4]
        print(f"agent {i} 速度 vs 各 slot col0*{norm} best: {[(s, round(v, 3)) for s, v in si]}")
        # col0 与 agent_f32 各字段的差相关（找 col0 到底是什么）
        c0 = obs[:, 0].astype(np.float64)
        print("col0 vs agent_f32 fields (mean |col0*60 - f|, corr):")
        for name, col in (("x", af[:T, i, F32_X]), ("y", af[:T, i, F32_Y]),
                          ("heading", af[:T, i, F32_H]), ("speed", af[:T, i, F32_SPD])):
            col = col.astype(np.float64)
            err = float(np.abs(c0 * norm - col).mean())
            corr = float(np.corrcoef(c0, col)[0, 1]) if np.std(c0) > 1e-9 and np.std(col) > 1e-9 else float("nan")
            print(f"  vs {name:8s}: mean|col0*60-f|={err:8.3f} corr={corr:+.3f}")
        for k in range(min(8, D)):
            print(f"  col{k}: min={obs[:, k].min():8.3f} max={obs[:, k].max():8.3f} mean={obs[:, k].mean():8.3f} std={obs[:, k].std():.3f}")


if __name__ == "__main__":
    main()
