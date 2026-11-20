"""G1 IL labeler: bin log_trajectory poses -> per-frame soft action labels.

Physics: 10 Hz poses (x, y, heading). We recover longitudinal / lateral jerk by
Savitzky-Golay smoothing (window 11, poly 3) then finite differences. The
resulting continuous jerk is mapped onto the PufferDrive jerk action grid
(constants.h): JERK_LONG {-15,-4,0,4} x JERK_LAT {-4,0,4}, k = long_idx*3+lat_idx
(torch.py:373), with soft weights split linearly between the two nearest grid
points per axis (product of the axis weights).

Pure numpy; no torch, no env. Testable standalone (tests/unit_tests/test_il_labeler.py).
"""
from __future__ import annotations

import numpy as np

JERK_LONG = np.array([-15.0, -4.0, 0.0, 4.0], dtype=np.float64)
JERK_LAT = np.array([-4.0, 0.0, 4.0], dtype=np.float64)
NUM_ACTIONS = len(JERK_LONG) * len(JERK_LAT)  # 12

_SG_WINDOW = 11
_SG_POLY = 3


def _sg_smooth(v: np.ndarray, dt: float) -> np.ndarray:
    """Savitzky-Golay smoothing without scipy: fit local polynomial by lstsq.

    Edge frames use a shrunk window so output length == input length.
    """
    n = len(v)
    half = _SG_WINDOW // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = v[lo:hi]
        m = len(seg)
        if m < _SG_POLY + 1:
            out[i] = seg.mean()
            continue
        # sample times relative to i
        ts = (np.arange(lo, hi) - i) * dt
        A = np.vstack([ts**p for p in range(_SG_POLY + 1)]).T
        coef, *_ = np.linalg.lstsq(A, seg, rcond=None)
        out[i] = coef[0]  # value at t=0 == frame i
    return out


def _axis_weights(value: float, grid: np.ndarray) -> np.ndarray:
    """Linear interpolation weights of `value` over the two nearest grid points."""
    k = int(np.clip(np.searchsorted(grid, value), 1, len(grid) - 1))
    lo, hi = grid[k - 1], grid[k]
    if hi == lo:
        w = np.zeros(len(grid)); w[k - 1] = 1.0; return w
    frac = (value - lo) / (hi - lo)
    frac = float(np.clip(frac, 0.0, 1.0))
    w = np.zeros(len(grid))
    w[k - 1] = 1.0 - frac
    w[k] = frac
    return w


def pose_to_jerk(traj: dict, dt: float = 0.1):
    """traj keys x,y,h (arrays, same length) -> (jerk_long, jerk_lat) arrays.

    Longitudinal: project velocity onto heading (speed), differentiate twice more
    (speed is already the first derivative of position, so jerk is its second
    derivative). Same for lateral.
    """
    x = _sg_smooth(np.asarray(traj["x"], dtype=np.float64), dt)
    y = _sg_smooth(np.asarray(traj["y"], dtype=np.float64), dt)
    h = np.unwrap(np.asarray(traj["h"], dtype=np.float64))
    h = _sg_smooth(h, dt)
    vx, vy = np.gradient(x, dt), np.gradient(y, dt)
    v_long = vx * np.cos(h) + vy * np.sin(h)
    v_lat = -vx * np.sin(h) + vy * np.cos(h)
    jerk_long = np.gradient(np.gradient(v_long, dt), dt)
    jerk_lat = np.gradient(np.gradient(v_lat, dt), dt)
    return jerk_long, jerk_lat


def jerk_to_soft_label(jerk_long: float, jerk_lat: float) -> np.ndarray:
    """Two nearest grid points per axis -> outer product soft label (12,)."""
    wl = _axis_weights(float(jerk_long), JERK_LONG)
    wt = _axis_weights(float(jerk_lat), JERK_LAT)
    return np.outer(wl, wt).reshape(-1)  # k = long_idx*3 + lat_idx


def label_trajectory(traj: dict, dt: float = 0.1) -> np.ndarray:
    """-> (T, 12) row-stochastic soft labels."""
    jl, jt = pose_to_jerk(traj, dt=dt)
    T = len(jl)
    out = np.empty((T, NUM_ACTIONS), dtype=np.float64)
    for i in range(T):
        out[i] = jerk_to_soft_label(jl[i], jt[i])
    return out


if __name__ == "__main__":  # pragma: no cover - manual smoke
    rng = np.random.default_rng(0)
    T = 200
    t = np.arange(T) * 0.1
    traj = {"x": 5.0 * t + 0.5 * 4.0 * t**3 / 6, "y": np.zeros(T), "h": np.zeros(T)}
    lab = label_trajectory(traj)
    print("label sums ok:", np.allclose(lab.sum(1), 1.0))
    print("argmax histogram:", np.bincount(lab.argmax(1), minlength=12))
