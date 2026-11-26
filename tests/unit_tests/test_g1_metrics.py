"""tests for scripts/g1_metrics.py (G1 PDM post-processing) on synthetic fixtures -- no lab42, no pufferlib.

Expected numbers are hand-computed from the devkit formulas quoted in the test, not read back from the code.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import g1_metrics as g  # noqa: E402

DT = 0.1
SPEED_LIMIT = 10.0
CAP = 2  # ego + one background slot


def straight_route(length=1000.0, step=5.0):
    x = np.arange(0.0, length, step)
    return np.stack([x, np.zeros_like(x)], axis=1)


def make_bin(route_xy, log_xy, speed_limit=SPEED_LIMIT):
    """Minimal bin dict: one lane whose centreline is the route; agent 0 = the safe driver."""
    return {
        "agents": [{"cols": {"x": log_xy[:, 0].astype(np.float32), "y": log_xy[:, 1].astype(np.float32),
                             "valid": np.ones(len(log_xy), dtype=np.int32)}, "route": [0]}],
        "roads": [{"id": 0, "type": 1, "x": route_xy[:, 0].astype(np.float32), "y": route_xy[:, 1].astype(np.float32),
                   "speed_limit": speed_limit}],
    }


def make_replay(ego_xy, ego_speed, ego_heading=None, accel_long=None, accel_lat=None, offroad=None,
                removed_frames=(), invalid_pos_frames=(), lane_idx=0):
    """Replay tuple (header, chunks) with agent_f32 (T, CAP, 13), agent_i32 (T, CAP, 10), metrics_f32 (T, CAP, 19)."""
    t_frames = len(ego_xy)
    a32 = np.zeros((t_frames, CAP, 13), dtype=np.float32)
    i32 = np.zeros((t_frames, CAP, 10), dtype=np.int32)
    m32 = np.zeros((t_frames, CAP, 19), dtype=np.float32)
    a32[:, :, g.F32_LEN] = 4.5
    a32[:, :, g.F32_WID] = 2.0
    a32[:, 0, g.F32_X] = ego_xy[:, 0]
    a32[:, 0, g.F32_Y] = ego_xy[:, 1]
    a32[:, 0, g.F32_SPD] = ego_speed
    a32[:, 0, g.F32_H] = 0.0 if ego_heading is None else ego_heading
    a32[:, 0, g.F32_ACC_LONG] = 0.0 if accel_long is None else accel_long
    a32[:, 0, g.F32_ACC_LAT] = 0.0 if accel_lat is None else accel_lat
    i32[:, :, g.I32_SIM_VALID] = 1  # fixture bug fixed (parent 00:02): was written into a32 (the z column)
    i32[:, 0, g.I32_LANE] = lane_idx
    for frame in removed_frames:
        i32[frame, 0, g.I32_REMOVED] = 1
    for frame in invalid_pos_frames:
        a32[frame, 0, g.F32_X] = g.INVALID_POSITION
        a32[frame, 0, g.F32_Y] = g.INVALID_POSITION
    if offroad is not None:
        m32[:, 0, g.M_OFFROAD] = offroad
    return ({"dt": DT}, {"agent_f32": a32, "agent_i32": i32, "metrics_f32": m32})


@pytest.fixture(scope="module")
def thresholds():
    return g.load_thresholds()


# (a) progress: teleport out and back adds nothing; devkit ratio = along-route progress / expert progress
def test_progress_ignores_teleport(thresholds):
    route = straight_route()
    t_idx = np.arange(101)
    log_xy = np.stack([t_idx * 1.0, np.zeros(101)], axis=1)  # expert 0 -> 100 m
    ego_xy = np.stack([t_idx * 0.8, np.zeros(101)], axis=1)  # ego 0 -> 80 m
    ego_xy[50:52, 1] = 200.0  # 200 m sideways teleport for two frames, then back on the route
    ego_xy[70:72, 0] += 200.0  # 200 m forward teleport along the route for two frames, then back
    old_ratio = g.arc_len(ego_xy) / g.arc_len(log_xy)  # scripts/g1_eval.py evaluate_replay (v1-v7) arithmetic
    assert old_ratio > 4.0  # the fixture reproduces the broken v7 reading
    ratio = g.progress_along_expert_route(ego_xy, route, log_xy, score_progress_threshold=2.0)
    assert ratio <= 1.0
    assert ratio == pytest.approx(80.0 / 100.0)


# (b) stationary log window: 1.8 m of safe-driver arc -> invalid, not in the driving-metric denominator
def test_stationary_window_is_invalid(thresholds):
    route = straight_route()
    t_idx = np.arange(101)
    log_xy = np.stack([np.linspace(0.0, 1.8, 101), np.zeros(101)], axis=1)
    ego_xy = np.stack([t_idx * 0.8, np.zeros(101)], axis=1)
    verdict = g.classify_validity(make_bin(route, log_xy), make_replay(ego_xy, np.full(101, 0.8)), thresholds)
    assert verdict["valid"] is False
    assert verdict["reason"] == "stationary_log"
    assert verdict["log_arc_m"] == pytest.approx(1.8, abs=1e-3)
    rows = [g.score_from_data(make_bin(route, log_xy), make_replay(ego_xy, np.full(101, 0.8)), thresholds, DT, "stationary")]
    agg = g.aggregate(rows)
    assert agg["n_valid"] == 0 and agg["n_total"] == 1
    assert agg["invalid_reasons"] == {"stationary_log": 1}
    assert agg["table"]["ego_progress_along_expert_route"]["n_nonnull"] == 0


# (c) ego removed / INVALID from frame 1 on, or a degenerate route -> degenerate_route
@pytest.mark.parametrize("case", ["removed", "invalid_pos", "short_route"])
def test_degenerate_route_is_invalid(thresholds, case):
    route = straight_route()
    t_idx = np.arange(101)
    log_xy = np.stack([t_idx * 1.0, np.zeros(101)], axis=1)
    ego_xy = np.stack([t_idx * 0.8, np.zeros(101)], axis=1)
    kwargs = {}
    if case == "removed":
        kwargs["removed_frames"] = range(1, 101)
    elif case == "invalid_pos":
        kwargs["invalid_pos_frames"] = range(1, 101)
    else:
        route = straight_route(length=5.0, step=1.0)  # points 0..4 m: arc 4 m < 5 m
    verdict = g.classify_validity(make_bin(route, log_xy), make_replay(ego_xy, np.full(101, 0.8), **kwargs), thresholds)
    assert verdict["valid"] is False
    assert verdict["reason"] == "degenerate_route"
    if case == "removed":
        assert verdict["first_removed_frame"] == 1
    if case == "short_route":
        assert verdict["route_arc_m"] == pytest.approx(4.0)


def test_removed_flag_at_frame_zero_only_is_still_valid(thresholds):
    # c_set_agent_states forces removed=0 at frame 0 and validity reads the post-run replay (route doc G.6):
    # a frame-0 flag alone is the documented reason frame 0 is excluded from the test.
    route = straight_route()
    t_idx = np.arange(101)
    log_xy = np.stack([t_idx * 1.0, np.zeros(101)], axis=1)
    ego_xy = np.stack([t_idx * 0.8, np.zeros(101)], axis=1)
    replay = make_replay(ego_xy, np.full(101, 0.8), removed_frames=[0])
    assert g.classify_validity(make_bin(route, log_xy), replay, thresholds)["valid"] is True


# (d) comfort: a step in longitudinal acceleration breaks the lon-jerk bound; the frames are located at the steps
def test_comfort_jerk_violation_is_located(thresholds):
    n = 120
    accel = np.full(n, -3.4)
    accel[40:80] = 1.6  # a 5.0 m/s^2 step up at frame 40 and back down at frame 80
    assert np.all((accel > thresholds["comfort"]["lon_acceleration"]["min"])
                  & (accel < thresholds["comfort"]["lon_acceleration"]["max"]))  # raw acceleration stays in bound
    result = g.ego_is_comfortable(accel, np.zeros(n), np.zeros(n), DT, thresholds)
    assert result["score"] == 0.0
    failed = sorted(name for name, check in result["checks"].items() if not check["within"])
    assert failed == ["lon_jerk"]
    frames = result["checks"]["lon_jerk"]["violating_frames"]
    assert frames, "the jerk violation must be reported with its frames"
    # the two acceleration steps sit at frames 40 and 80; the 15-sample SG derivative of the 8-sample smoothed
    # acceleration spreads each step over at most 10 frames either side
    near_steps = [f for f in frames if abs(f - 40) <= 10 or abs(f - 80) <= 10]
    assert frames == near_steps
    assert result["checks"]["lon_jerk"]["worst_value"] > thresholds["comfort"]["lon_jerk"]["max"]


def test_comfort_constant_acceleration_is_comfortable(thresholds):
    n = 120
    result = g.ego_is_comfortable(np.full(n, 1.0), np.full(n, 0.5), np.zeros(n), DT, thresholds)
    assert result["score"] == 1.0
    assert all(check["violating_frames"] == [] for check in result["checks"].values())


def test_comfort_is_strictly_inside_bound(thresholds):
    # within_bound_metric_base.py:67-69 uses strict < ; 2.40 m/s^2 is exactly max_lon_accel and so violates
    result = g.ego_is_comfortable(np.full(120, thresholds["comfort"]["lon_acceleration"]["max"]), np.zeros(120), np.zeros(120), DT, thresholds)
    assert result["checks"]["lon_acceleration"]["within"] is False


# (e) speed limit: 1 - sum(depth)*dt / (2.23 * duration) once any frame exceeds the limit
def test_speed_limit_compliance_score():
    n = 101  # 100 intervals of 0.1 s = 10 s
    speed = np.full(n, SPEED_LIMIT)
    speed[40:60] = SPEED_LIMIT + 5.0  # 5 m/s over for 20 frames = 2 s
    result = g.speed_limit_compliance(speed, np.zeros(n, dtype=int), {0: SPEED_LIMIT}, 2.23)
    assert result["score"] == pytest.approx(1.0 - (5.0 * 20) / (2.23 * 100))  # 0.5516
    assert result["frames_over"] == 20
    assert result["max_overspeed_mps"] == pytest.approx(5.0)
    at_limit = g.speed_limit_compliance(np.full(n, SPEED_LIMIT), np.zeros(n, dtype=int), {0: SPEED_LIMIT}, 2.23)
    assert at_limit["score"] == 1.0
    # the yaml's max_violation_threshold 1.0 is never read by the devkit metric: 0.5 m/s over already scores below 1
    small = g.speed_limit_compliance(np.full(n, SPEED_LIMIT + 0.5), np.zeros(n, dtype=int), {0: SPEED_LIMIT}, 2.23)
    # the devkit sums one depth per SAMPLE (101) but divides by the (n - 1) * dt duration (speed_limit_compliance.py:181-189)
    assert small["score"] == pytest.approx(1.0 - (0.5 * 101) / (2.23 * 100))  # 0.7735
    # no lane / no limit data: not a violation (speed_limit_compliance.py:54-55, :133-140)
    no_lane = g.speed_limit_compliance(np.full(n, 30.0), np.full(n, -1), {0: SPEED_LIMIT}, 2.23)
    assert no_lane["score"] == 1.0 and no_lane["frames_with_limit"] == 0


# (f) driving direction: 3-level on the most negative progress over a 1 s window
def test_driving_direction_compliance_levels(thresholds):
    route = straight_route()
    t_idx = np.arange(31).astype(float)
    kw = dict(time_horizon=1.0, compliance_threshold=2.0, violation_threshold=6.0)
    forward = g.driving_direction_compliance(np.stack([100.0 + t_idx, np.zeros(31)], axis=1), route, DT, **kw)
    assert forward == {"score": 1.0, "min_progress_m": 0.0}
    # devkit window progress[ind - n_horizon : ind + 1] (driving_direction_compliance.py:97-100) holds n_horizon + 1
    # = 11 per-frame deltas at 10 Hz, so a 0.35 m/frame reverse reads 3.85 m
    slow_back = np.stack([100.0 - t_idx * 0.35, np.zeros(31)], axis=1)  # 0.35 m/frame backwards
    assert g.driving_direction_compliance(slow_back, route, DT, **kw) == {"score": 0.5, "min_progress_m": pytest.approx(3.85)}
    back = np.stack([100.0 - t_idx * 0.9, np.zeros(31)], axis=1)  # 0.9 m/frame backwards
    assert g.driving_direction_compliance(back, route, DT, **kw) == {"score": 0.0, "min_progress_m": pytest.approx(9.9)}
    assert g.driving_direction_compliance(slow_back, route, DT, time_horizon=1.0, compliance_threshold=2.0, violation_threshold=6.0)["score"] < 1.0


def test_drivable_area_compliance_is_binary():
    assert g.drivable_area_compliance(np.zeros(50)) == 1.0
    offroad = np.zeros(50)
    offroad[17] = 1.0
    assert g.drivable_area_compliance(offroad) == 0.0


def test_ego_is_making_progress_threshold():
    assert g.ego_is_making_progress(0.2, 0.2) == 1.0
    assert g.ego_is_making_progress(0.19, 0.2) == 0.0


# (g) three scenarios, one invalid: denominator 2 and hand-computable means
def test_aggregate_three_scenarios_one_invalid(thresholds):
    route = straight_route()
    t_idx = np.arange(101)
    log_moving = np.stack([t_idx * 1.0, np.zeros(101)], axis=1)
    log_still = np.stack([np.linspace(0.0, 1.8, 101), np.zeros(101)], axis=1)
    replay_a = make_replay(np.stack([t_idx * 0.8, np.zeros(101)], axis=1), np.full(101, 0.8))
    replay_b = make_replay(np.stack([np.zeros(101), np.zeros(101)], axis=1), np.zeros(101))
    replay_c = make_replay(np.stack([t_idx * 0.5, np.zeros(101)], axis=1), np.full(101, 0.5))
    rows = [
        g.score_from_data(make_bin(route, log_moving), replay_a, thresholds, DT, "a"),
        g.score_from_data(make_bin(route, log_moving), replay_b, thresholds, DT, "b"),
        g.score_from_data(make_bin(route, log_still), replay_c, thresholds, DT, "c"),
    ]
    assert [r["valid"] for r in rows] == [True, True, False]
    assert rows[2]["reason"] == "stationary_log"
    # hand values: a: ego 80 m / expert 100 m = 0.8; b: ego 0 m -> max(0, 2) / max(100, 2) = 0.02
    assert rows[0]["ego_progress_along_expert_route"] == pytest.approx(0.8)
    assert rows[1]["ego_progress_along_expert_route"] == pytest.approx(0.02)
    assert (rows[0]["ego_is_making_progress"], rows[1]["ego_is_making_progress"]) == (1.0, 0.0)
    agg = g.aggregate(rows)
    assert agg["n_total"] == 3 and agg["n_valid"] == 2
    assert agg["invalid_reasons"] == {"stationary_log": 1}
    table = agg["table"]
    assert table["ego_progress_along_expert_route"]["mean"] == pytest.approx((0.8 + 0.02) / 2)  # 0.41
    assert table["ego_is_making_progress"]["mean"] == pytest.approx(0.5)
    assert table["ego_is_making_progress"]["n_nonnull"] == 2
    for name in g.TABLE_COLUMNS:
        assert table[name]["mean_devkit_null_as_zero"] == pytest.approx(
            sum(r[name] for r in rows[:2] if r.get(name) is not None) / 2)
    # both valid scenarios keep the limit and stay on the road
    assert table["speed_limit_compliance"]["mean"] == 1.0
    assert table["drivable_area_compliance"]["mean"] == 1.0


def test_collision_metrics_are_none_without_g1_collision(thresholds):
    # without scripts/g1_collision.py the two delegated metrics are None with a reason (never approximated);
    # if the module exists this test is skipped by the caller side (the lane that writes it owns that test)
    if (SCRIPTS / "g1_collision.py").exists():
        pytest.skip("scripts/g1_collision.py exists: delegated metrics are exercised by its own tests")
    route = straight_route()
    t_idx = np.arange(101)
    log_xy = np.stack([t_idx * 1.0, np.zeros(101)], axis=1)
    row = g.score_from_data(make_bin(route, log_xy), make_replay(np.stack([t_idx * 0.8, np.zeros(101)], axis=1), np.full(101, 0.8)), thresholds, DT, "a")
    assert row["no_ego_at_fault_collisions"] is None
    assert row["time_to_collision_within_bound"] is None
    assert row["score"] is None
    assert any("g1_collision" in note for note in row["notes"])


# (h) score: None if any one of the eight metrics is None
def test_score_is_none_when_a_metric_is_missing():
    full = {name: 1.0 for name in g.SCENARIO_METRICS}
    assert g.scenario_score(full) == pytest.approx(1.0)
    for name in g.SCENARIO_METRICS:
        row = dict(full, **{name: None})
        assert g.scenario_score(row) is None, name


def test_score_matches_hand_arithmetic_and_val14_pdm():
    # progress x5, TTC x5, speed x4, comfort x2 (sum 16); multiplicative metrics all 1 here
    row = dict(no_ego_at_fault_collisions=1.0, drivable_area_compliance=1.0, ego_is_making_progress=1.0,
               driving_direction_compliance=1.0, ego_progress_along_expert_route=0.8,
               time_to_collision_within_bound=1.0, speed_limit_compliance=1.0 - 100.0 / 223.0, ego_is_comfortable=0.0)
    expected = (5 * 0.8 + 5 * 1.0 + 4 * (1.0 - 100.0 / 223.0) + 2 * 0.0) / 16.0
    assert g.scenario_score(row) == pytest.approx(expected)  # 0.7004
    multiplied = dict(row, driving_direction_compliance=0.5, no_ego_at_fault_collisions=0.5)
    assert g.scenario_score(multiplied) == pytest.approx(0.25 * expected)
    val14_path = SCRIPTS / "val14_pdm.py"
    if not val14_path.exists():
        pytest.skip("scripts/val14_pdm.py not present")
    spec = importlib.util.spec_from_file_location("val14_pdm", val14_path)
    val14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val14)
    assert g.scenario_score(row) == pytest.approx(val14.scenario_score(row))
    assert g.scenario_score(multiplied) == pytest.approx(val14.scenario_score(multiplied))


def test_threshold_table_cites_a_source_per_value():
    table = g.load_thresholds()
    flat = g.threshold_sources(table)
    by_name = {item["name"]: item for item in flat}
    assert by_name["comfort.lon_acceleration.min"]["value"] == -4.05
    assert "ego_lon_acceleration_statistics.yaml:7" in by_name["comfort.lon_acceleration.min"]["source"]
    assert by_name["comfort.lat_acceleration.max"]["value"] == 4.89
    assert by_name["comfort.lon_jerk.max"]["value"] == 4.13
    assert by_name["comfort.mag_jerk.max"]["value"] == 8.37
    assert by_name["comfort.yaw_rate.max"]["value"] == 0.95
    assert by_name["comfort.yaw_acceleration.max"]["value"] == 1.93
    assert by_name["speed_limit_compliance.max_overspeed_value_threshold"]["value"] == 2.23
    assert by_name["driving_direction_compliance.driving_direction_compliance_threshold"]["value"] == 2.0
    assert by_name["driving_direction_compliance.driving_direction_violation_threshold"]["value"] == 6.0
    assert by_name["ego_is_making_progress.min_progress_threshold"]["value"] == 0.2
    assert by_name["ego_progress_along_expert_route.score_progress_threshold"]["value"] == 2.0
    assert by_name["drivable_area_compliance.max_violation_threshold"]["value"] == 0.3
    assert by_name["time_to_collision_within_bound.least_min_ttc"]["value"] == 0.95
    for item in flat:
        assert item["source"], item["name"]


def test_savgol_matches_scipy():
    pytest.importorskip("scipy")
    from scipy.signal import savgol_filter

    rng = np.random.default_rng(0)
    for n in (200, 60, 16, 9, 5, 3):
        signal = np.cumsum(rng.normal(size=n)) * 0.3
        for window, poly, deriv in ((8, 2, 0), (15, 2, 1), (5, 2, 1), (5, 3, 2)):
            if n < poly + 1:
                continue
            ours = g.savgol(signal, window, poly, deriv, DT)
            theirs = savgol_filter(signal, min(window, n), poly, deriv=deriv, delta=DT)
            assert np.max(np.abs(ours - theirs)) < 1e-9, (n, window, poly, deriv)


# ---- integration rulings (parent, 2026-11-26 23:58): late removal = route completed early, not degenerate ----
def test_late_removal_is_route_completed_early_not_degenerate(thresholds):
    # Real case: bag 3016 -- a healthy 40.5 m route, the ego is retired at replay frame 121 because the kernel
    # retires a replay ego once it reaches the end of its logged route (drive.h:1385-1390). That is
    # "route completed early", it must stay in the denominator; frames after the retirement are not scored.
    t_idx = np.arange(200)
    log_xy = np.stack([t_idx * 0.5, np.zeros(200)], axis=1)          # expert: 0 -> 99.5 m over the window
    ego_xy = np.stack([np.minimum(t_idx, 120) * 0.82, np.zeros(200)], axis=1)  # ego reaches ~98 m by frame 120, then retired
    accel = np.zeros(200)
    accel[150:] = 9.0                                                 # a violation AFTER retirement must be ignored
    replay = make_replay(ego_xy, np.full(200, 8.2), accel_long=accel, removed_frames=range(121, 200),
                         invalid_pos_frames=range(121, 200))
    verdict = g.classify_validity(make_bin(straight_route(), log_xy), replay, thresholds)
    assert verdict["valid"] is True, verdict
    assert verdict["reason"] is None
    assert verdict["ego_retired_frame"] == 121
    row = g.score_from_data(make_bin(straight_route(), log_xy), replay, thresholds, DT, "late")
    assert row["valid"] is True and row["n_frames_scored"] == 121
    assert row["ego_is_comfortable"] == 1.0           # post-retirement spike not scored
    assert row["ego_progress_along_expert_route"] == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("first_removed,valid", [(1, False), (2, False), (3, True)])
def test_only_removal_within_first_two_frames_is_degenerate(thresholds, first_removed, valid):
    t_idx = np.arange(60)
    log_xy = np.stack([t_idx * 1.0, np.zeros(60)], axis=1)
    ego_xy = np.stack([t_idx * 0.8, np.zeros(60)], axis=1)
    replay = make_replay(ego_xy, np.full(60, 8.0), removed_frames=range(first_removed, 60))
    verdict = g.classify_validity(make_bin(straight_route(), log_xy), replay, thresholds)
    assert verdict["valid"] is valid, verdict
    if not valid:
        assert verdict["reason"] == "degenerate_route"


def test_collision_inputs_forward_the_active_mask(thresholds, monkeypatch):
    # The two slices were written against a contract: g1_metrics must hand g1_collision the per-frame
    # validity mask (others_active) so never-created / removed slots are skipped instead of fed as zeros.
    seen = {}

    class _Fake:
        @staticmethod
        def at_fault_collision(*args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return {"any_collision": False, "at_fault": False, "events": []}

        @staticmethod
        def ttc_within_bound(*args, **kwargs):
            return None

    orig_import = g._import_sibling
    monkeypatch.setattr(g, "_import_sibling", lambda name: (_Fake, None) if name == "g1_collision" else orig_import(name))
    t_idx = np.arange(40)
    log_xy = np.stack([t_idx * 1.0, np.zeros(40)], axis=1)
    ego_xy = np.stack([t_idx * 0.8, np.zeros(40)], axis=1)
    replay = make_replay(ego_xy, np.full(40, 8.0))
    replay[1]["agent_i32"][20:, 1, g.I32_SIM_VALID] = 0   # the background slot disappears from frame 20
    row = g.score_from_data(make_bin(straight_route(), log_xy), replay, thresholds, DT, "mask")
    assert "others_active" in seen["kwargs"], seen["kwargs"].keys()
    mask = np.asarray(seen["kwargs"]["others_active"])
    assert mask.shape == (40, 1) and mask[:20, 0].all() and not mask[20:, 0].any()
    assert row["no_ego_at_fault_collisions"] == 1.0
