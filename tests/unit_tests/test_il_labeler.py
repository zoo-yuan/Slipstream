"""Unit tests for the G1 IL labeler (red -> green).

Synthetic trajectories with known jerk -> labeler must recover it (soft labels).
"""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from il_labeler import (
    JERK_LONG, JERK_LAT, pose_to_jerk, jerk_to_soft_label, label_trajectory,
    NUM_ACTIONS,
)


def _traj(jerk_long, jerk_lat, T=200, dt=0.1, x0=0.0, y0=0.0, h0=0.0, v0=5.0):
    """Integrate a constant-jerk trajectory in ego frame (approx: heading fixed)."""
    t = np.arange(T) * dt
    a = 0.0 + jerk_long * t
    v = v0 + 0.0 * t + 0.5 * jerk_long * t**2
    x = x0 + v0 * t + (0.0 * t**2) / 2 + (jerk_long * t**3) / 6
    y = y0 + (jerk_lat * t**3) / 6  # crude lateral
    h = np.full(T, h0)
    return {"x": x, "y": y, "h": h}


class TestPoseToJerk:
    def test_constant_zero_jerk_recovers_zero(self):
        tr = _traj(0.0, 0.0)
        jl, jt = pose_to_jerk(tr, dt=0.1)
        inner = slice(6, -6)  # avoid edge effects of the smoother
        assert abs(jl[inner].mean()) < 0.5, jl[inner].mean()

    def test_positive_long_jerk_sign(self):
        tr = _traj(4.0, 0.0)
        jl, jt = pose_to_jerk(tr, dt=0.1)
        inner = slice(6, -6)
        assert jl[inner].mean() > 2.0, jl[inner].mean()

    def test_negative_long_jerk_sign(self):
        tr = _traj(-15.0, 0.0)
        jl, _ = pose_to_jerk(tr, dt=0.1)
        assert jl[6:-6].mean() < -10.0, jl[6:-6].mean()


class TestSoftLabel:
    def test_exact_grid_point_is_one_hot(self):
        lab = jerk_to_soft_label(-4.0, 0.0)
        assert lab.shape == (NUM_ACTIONS,)
        k = 1 * 3 + 1  # long_idx=1 (-4), lat_idx=1 (0)
        assert lab[k] == pytest.approx(1.0, abs=1e-6)
        assert abs(lab.sum() - 1.0) < 1e-6

    def test_midpoint_splits_between_neighbours(self):
        lab = jerk_to_soft_label(-2.0, 0.0)  # midway between -4 and 0
        k_lo, k_hi = 1 * 3 + 1, 2 * 3 + 1
        assert lab[k_lo] == pytest.approx(0.5, abs=1e-6)
        assert lab[k_hi] == pytest.approx(0.5, abs=1e-6)

    def test_clamps_outside_grid(self):
        lab = jerk_to_soft_label(-99.0, 0.0)
        k = 0 * 3 + 1
        assert lab[k] > 0.9
        assert abs(lab.sum() - 1.0) < 1e-6


class TestLabelTrajectory:
    def test_end_to_end_shapes(self):
        tr = _traj(0.0, 0.0, T=200)
        labels = label_trajectory(tr, dt=0.1)
        assert labels.shape[0] == 200
        assert labels.shape[1] == NUM_ACTIONS
        assert np.allclose(labels.sum(axis=1), 1.0, atol=1e-5)

    def test_grid_constants_match_kernel(self):
        assert list(JERK_LONG) == [-15.0, -4.0, 0.0, 4.0]
        assert list(JERK_LAT) == [-4.0, 0.0, 4.0]
        assert NUM_ACTIONS == 12
