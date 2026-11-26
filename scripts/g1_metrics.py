#!/usr/bin/env python
"""G1 PDM metrics: numpy post-processing of one G1 replay and its scenario bin.

Every metric follows the nuPlan devkit (source root and commit in g1_pdm_thresholds.json `_meta`); the
file:line of each constant is in that table. The metric functions are pure (no I/O, inputs not mutated);
the only readers are `load_thresholds` and `score_scenario`.

Sources per metric (paths relative to nuplan/planning/):
  ego_progress_along_expert_route  metrics/evaluation_metrics/common/ego_progress_along_expert_route.py:232-256
  ego_is_making_progress           common/ego_is_making_progress.py:56-58
  ego_is_comfortable               common/ego_is_comfortable.py:74-75, base/within_bound_metric_base.py:67-72,
                                   windows from metrics/utils/state_extractors.py:187-273
  speed_limit_compliance           common/speed_limit_compliance.py:113-140, :174-203
  driving_direction_compliance     common/driving_direction_compliance.py:96-100, :124-133
  drivable_area_compliance         common/drivable_area_compliance.py:146-171
  no_ego_at_fault_collisions      delegated to scripts/g1_collision.py (see `_collision_metrics`)
  time_to_collision_within_bound   delegated to scripts/g1_collision.py
  score                            script/config/simulation/metric_aggregator/closed_loop_reactive_agents_weighted_average.yaml:7-18
                                   (constants imported from scripts/val14_pdm.py)

`deviations` in every row lists every place this port differs from the devkit.

usage: python scripts/g1_metrics.py --out FILE.bin1:REPLAY1 [BIN:REPLAY ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

THRESHOLDS_PATH = Path(__file__).resolve().parent / "g1_pdm_thresholds.json"

# Column indices: pufferlib/ocean/drive/constants.h (AGENT_F32_FIELDS / AGENT_I32_FIELDS comments).
F32_X, F32_Y, F32_H = 0, 1, 3
F32_LEN, F32_WID, F32_SPD = 4, 5, 6
F32_ACC_LONG, F32_ACC_LAT = 8, 9
I32_TYPE, I32_SIM_VALID, I32_REMOVED, I32_LANE = 1, 2, 5, 6
M_OFFROAD = 1  # OFFROAD_IDX
EGO = 0  # EGO_IDX
INVALID_POSITION = -10000.0  # constants.h INVALID_POSITION
INVALID_POS_MARGIN = 1.0  # positions at or below INVALID_POSITION + this margin are INVALID

# Aggregate table order = scripts/val14_pdm.py TABLE_COLUMNS
TABLE_COLUMNS = (
    "score",
    "speed_limit_compliance",
    "driving_direction_compliance",
    "ego_is_making_progress",
    "no_ego_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_is_comfortable",
    "ego_progress_along_expert_route",
)
SCENARIO_METRICS = TABLE_COLUMNS[1:]

# Every difference from the devkit, written into each row.
DEVIATIONS = [
    "progress: route = the bin lane sequence (agents[0]['route'] = lane ids) concatenated into one centreline polyline; "
    "the devkit walks per-roadblock baselines with a map API (ego_progress_along_expert_route.py:132-159). Poses far "
    "off the polyline are still projected to the nearest route point (a devkit pose outside every route roadblock "
    "adds 0 progress for that frame).",
    "progress: frames with an INVALID / removed ego position are skipped and add 0 progress; the devkit has no "
    "removed-ego analogue.",
    "progress: the route doc B.2 draft said 'monotone max reached arc length'; the devkit sums signed per-frame "
    "deltas (:234), so that is what is computed -- a net backward move lowers the ratio.",
    "progress / expert: the expert trajectory is the bin log columns of agent 0 over the replay window, not a "
    "scenario API expert trajectory.",
    "comfort: acceleration input = kernel agent_f32 accel_long / accel_lat (the sim's own dynamics state, drive.h "
    "move_dynamics), the analogue of devkit dynamic_car_state.center_acceleration_2d; magnitude jerk = "
    "hypot(accel_long, accel_lat) smoothed (devkit: rear-axle acceleration magnitude). NOT finite-differenced "
    "speed: the speed column is float32 quantised to 0.01 m/s and dt=0.1 amplifies that noise into jerk.",
    "comfort: kernel accelerations are clipped by the dynamics model, which can hide violations the devkit would "
    "see from the raw planner output (not verified against the kernel limits).",
    "comfort: the Savitzky-Golay filter is re-implemented in numpy (scipy not imported); it reproduces "
    "scipy.signal.savgol_filter(mode='interp', default centre) to 1e-13 for the four devkit filters on "
    "signals of 3..200 samples with scipy 1.17.1. The scipy version on the devkit host was not checked.",
    "speed_limit_compliance: limit = bin lane table of the lane index in agent_i32 col 6 (same B2 bypass as "
    "scripts/g1_eval.py attainment_with_bin_limits); the devkit takes max speed limit of the ego's lane or of "
    "the connector's incoming + outgoing lanes (speed_limit_compliance.py:124-131). No lane / no limit = no "
    "violation, as the devkit. max_violation_threshold 1.0 is declared in the yaml but never read by the devkit "
    "metric, so any overspeed > 0 scores below 1.",
    "driving_direction_compliance: progress is measured along the expert route polyline, not along the ego's "
    "driven lane baselines with resets at lane changes (driving_direction_compliance.py:70-94).",
    "drivable_area_compliance: kernel metrics_f32 offroad flag over all frames; the devkit tests the 4 ego corners "
    "against the drivable-area polygons with a 0.3 m tolerance (drivable_area_compliance.py:68-85). The kernel "
    "flag has no such tolerance (stricter); whether it changes with offroad_behavior is not verified here.",
    "no_ego_at_fault_collisions: 0 if at_fault else 1. The devkit score is the product over VRU / vehicle / "
    "object of 0 (count > threshold), 0.5 (count == threshold), 1 (no_ego_at_fault_collisions.py:213-234); the "
    "collision contract returns a boolean, so the count-based 0.5 tier is not represented.",
    "validity (degenerate_route / stationary_log) is a G1 harness convention, not a devkit metric: an invalid "
    "scenario gets no metric values and no score.",
]


# ----------------------------------------------------------------------------- utils
def load_thresholds(path: str | Path | None = None) -> dict:
    """Read the threshold table (the only threshold source; never edited in code)."""
    with open(path or THRESHOLDS_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def arc_len(xy: np.ndarray) -> float:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))) if len(xy) > 1 else 0.0


def _import_sibling(module_name: str) -> tuple[object | None, str | None]:
    """Import scripts/<module_name>.py by path; -> (module, None) or (None, reason)."""
    source = Path(__file__).resolve().parent / f"{module_name}.py"
    if not source.exists():
        return None, f"{source.name} not found"
    try:
        spec = importlib.util.spec_from_file_location(module_name, source)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - the reason is reported, never hidden
        return None, f"{source.name} import failed: {type(exc).__name__}: {exc}"
    return module, None


# ----------------------------------------------------------------------------- filtering
def _savgol_coeffs(window_length: int, poly_order: int, deriv: int, delta: float) -> np.ndarray:
    """Savitzky-Golay coefficients giving the deriv-th derivative at the window centre.

    Same construction as scipy.signal.savgol_coeffs: least-squares fit of a poly_order polynomial to the
    window offsets -(w-1)/2 .. (w-1)/2 (half-step offsets for an even w, scipy 1.17); coefficients =
    pinv(Vandermonde)[deriv] * deriv! / delta**deriv.
    """
    offsets = np.arange(window_length, dtype=np.float64) - (window_length - 1) / 2.0  # half-step for even windows
    vandermonde = np.vander(offsets, poly_order + 1, increasing=True)
    return np.linalg.pinv(vandermonde)[deriv] * math.factorial(deriv) / float(delta) ** deriv


def savgol(y: np.ndarray, window_length: int, poly_order: int, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Savitzky-Golay smoothing (deriv=0) or derivative, one value per input sample = what the devkit's
    `savgol_filter` / `approximate_derivatives` calls return (scipy.signal.savgol_filter, mode='interp').

    Interior = the SG filter centred on index window // 2. The first and last window // 2 samples = a
    poly_order polynomial fit to the first / last `window_length` samples, with the deriv-th derivative
    read at those sample positions (scipy _fit_edges_polyfit / _fit_edge). window_length shrinks to
    len(y) as in state_extractors.py:101 / :215.
    """
    values = np.asarray(y, dtype=np.float64)
    n = len(values)
    window = int(min(window_length, n))
    if window <= poly_order:
        raise ValueError(f"poly_order < window_length does not hold! ({poly_order} < {window}, n={n})")
    if n == 1:
        return values.copy()
    out = np.empty(n, dtype=np.float64)
    half = window // 2
    coeffs = _savgol_coeffs(window, poly_order, deriv, delta)
    start = (window - 1) // 2  # window offset of the sample the kernel is evaluated at
    if n >= window:
        for i in range(half, n - half):
            out[i] = float(np.dot(coeffs, values[i - start : i - start + window]))
    fit_left = np.polyfit(np.arange(window, dtype=np.float64), values[:window], poly_order)
    out[:half] = np.polyval(np.polyder(fit_left, deriv), np.arange(half, dtype=np.float64)) / float(delta) ** deriv
    fit_right = np.polyfit(np.arange(window, dtype=np.float64), values[n - window :], poly_order)
    out[n - half :] = (
        np.polyval(np.polyder(fit_right, deriv), np.arange(window - half, window, dtype=np.float64))
        / float(delta) ** deriv
    )
    return out


def _within_bound(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Frame mask of the devkit bound test: strict `min < value < max` (within_bound_metric_base.py:67-69)."""
    values = np.asarray(values, dtype=np.float64)
    return ~((values > low) & (values < high))  # True = violating frame


# ----------------------------------------------------------------------------- route geometry
def expert_route_xy(bin_data: dict) -> np.ndarray:
    """Expert route polyline: the lanes listed in bin agents[0]['route'] (lane ids) joined in order.

    Route doc: agents[0]['route'] is the expert route; binding.c:1101 reads each entry as a lane id.
    """
    roads = bin_data["roads"]
    points = []
    for lane_id in bin_data["agents"][EGO]["route"]:
        road = roads[int(lane_id)]
        points.append(np.stack([road["x"], road["y"]], axis=1))
    if not points:
        return np.zeros((0, 2), dtype=np.float64)
    route_xy = np.concatenate(points).astype(np.float64)
    if len(route_xy) > 1:
        keep = np.ones(len(route_xy), dtype=bool)
        keep[1:] = np.hypot(*np.diff(route_xy, axis=0).T) > 1e-6
        route_xy = route_xy[keep]
    return route_xy


def arclength_on_route(route_xy: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (arc length of the nearest route point for every xy row, distance to that point in m)."""
    route_xy = np.asarray(route_xy, dtype=np.float64).reshape(-1, 2)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(route_xy) < 2:
        return np.zeros(len(xy)), np.full(len(xy), np.inf)
    seg = route_xy[1:] - route_xy[:-1]
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    cum[-1] = float(cum[-1])
    s = np.zeros(len(xy))
    offset = np.zeros(len(xy))
    for i, point in enumerate(xy):
        t = np.clip(((point - route_xy[:-1]) * seg).sum(axis=1) / np.maximum(seg_len, 1e-12) ** 2, 0.0, 1.0)
        closest = route_xy[:-1] + t[:, None] * seg
        dist = np.hypot(*(closest - point).T)
        j = int(np.argmin(np.where(seg_len > 0, dist, np.inf)))
        s[i] = cum[j] + t[j] * seg_len[j]
        offset[i] = dist[j]
    return s, offset


def _route_progress(s: np.ndarray, frame_ok: np.ndarray) -> tuple[float, np.ndarray]:
    """Sum of signed per-frame deltas along the route (devkit PerFrameProgressAlongRouteComputer: sum of
    distance_to_start differences, ego_progress_along_expert_route.py:148-159, :234). Frames marked
    `frame_ok == False` contribute 0 and the step into / out of them is dropped.
    -> (total meters, per-frame deltas with the first frame = 0)."""
    s = np.asarray(s, dtype=np.float64)
    per_frame = np.zeros(len(s))
    for t in range(1, len(s)):
        per_frame[t] = s[t] - s[t - 1] if frame_ok[t] and frame_ok[t - 1] else 0.0
    return float(np.sum(per_frame)), per_frame


def progress_along_expert_route(ego_xy, route_xy, log_xy, ego_frame_ok=None, log_frame_ok=None, score_progress_threshold=2.0) -> float:
    """devkit ego_progress_along_expert_route ratio (ego_progress_along_expert_route.py:246-256).

    ego progress = sum of signed per-frame progress of ego along the route, expert progress the same for the
    expert (log) poses (:232-241). 0 if ego progress < -score_progress_threshold, else
    min(1, max(ego, thr) / max(expert, thr)). An excursion that returns (a teleport out and back) adds 0.
    """
    s_ego, _ = arclength_on_route(route_xy, ego_xy)
    s_log, _ = arclength_on_route(route_xy, log_xy)
    ok_ego = np.ones(len(s_ego), dtype=bool) if ego_frame_ok is None else np.asarray(ego_frame_ok, dtype=bool)
    ok_log = np.ones(len(s_log), dtype=bool) if log_frame_ok is None else np.asarray(log_frame_ok, dtype=bool)
    ego_m, _ = _route_progress(s_ego, ok_ego)
    expert_m, _ = _route_progress(s_log, ok_log)
    thr = float(score_progress_threshold)
    if ego_m < -thr:
        return 0.0
    return float(min(1.0, max(ego_m, thr) / max(expert_m, thr)))


def ego_is_making_progress(progress_ratio: float, min_progress_threshold: float = 0.2) -> float:
    """Binary: ratio >= min_progress_threshold (ego_is_making_progress.py:56-58)."""
    return 1.0 if progress_ratio >= float(min_progress_threshold) else 0.0


def driving_direction_compliance(ego_xy, route_xy, dt, frame_ok=None, time_horizon=1.0, compliance_threshold=2.0, violation_threshold=6.0) -> dict:
    """devkit driving_direction_compliance (driving_direction_compliance.py:96-100, :124-133).

    Per-frame progress along the route (first frame 0), summed over the window [ind - n_horizon, ind]
    (n_horizon = int(time_horizon / dt); the window holds n_horizon + 1 deltas, i.e. 1.1 s for the yaml's
    time_horizon 1.0 at 10 Hz -- the devkit's arithmetic as written). The most negative window sum in
    metres gives: < compliance_threshold -> 1.0, < violation_threshold -> 0.5, else 0.0.
    -> {score, min_progress_m}."""
    s, _ = arclength_on_route(route_xy, ego_xy)
    ok = np.ones(len(s), dtype=bool) if frame_ok is None else np.asarray(frame_ok, dtype=bool)
    _, per_frame = _route_progress(s, ok)
    n_horizon = int(float(time_horizon) / float(dt))
    over_interval = np.array([np.sum(per_frame[max(0, i - n_horizon) : i + 1]) for i in range(len(per_frame))])
    max_negative = abs(float(np.min(over_interval))) if len(over_interval) else 0.0
    if max_negative < float(compliance_threshold):
        score = 1.0
    elif max_negative < float(violation_threshold):
        score = 0.5
    else:
        score = 0.0
    return {"score": score, "min_progress_m": max_negative}


# ----------------------------------------------------------------------------- comfort
def ego_is_comfortable(accel_long, accel_lat, heading, dt, thresholds=None) -> dict:
    """devkit ego_is_comfortable: binary AND of six within-bound checks (ego_is_comfortable.py:74-75).

    Signal chain = state_extractors.py: acceleration = savgol(window 8, poly 2) of the acceleration
    (:187-218); jerk = savgol derivative (window 15, poly 2, delta dt) of that acceleration (:221-248);
    yaw rate = savgol derivative (window 5, poly 2) of the unwrapped heading, yaw acceleration the same
    with poly 3 / 2nd derivative (:251-273 -- the function's window_length argument is never forwarded).
    A check fails when any frame is not strictly inside its bounds (within_bound_metric_base.py:67-72).
    -> {score, checks: {name: {low, high, within, violating_frames, worst_frame, worst_value}}}."""
    thr = (thresholds or load_thresholds())["comfort"]
    windows = thr["windows"]
    accel_long = np.asarray(accel_long, dtype=np.float64)
    accel_lat = np.asarray(accel_lat, dtype=np.float64)
    heading = np.unwrap(np.asarray(heading, dtype=np.float64))
    a_lon = savgol(accel_long, windows["acceleration_savgol"]["window_length"], windows["acceleration_savgol"]["poly_order"])
    a_lat = savgol(accel_lat, windows["acceleration_savgol"]["window_length"], windows["acceleration_savgol"]["poly_order"])
    a_mag = savgol(np.hypot(accel_long, accel_lat), windows["acceleration_savgol"]["window_length"], windows["acceleration_savgol"]["poly_order"])
    jerk_window, jerk_poly = windows["jerk_savgol"]["window_length"], windows["jerk_savgol"]["poly_order"]
    j_lon = savgol(a_lon, jerk_window, jerk_poly, windows["jerk_savgol"]["deriv_order"], dt)
    j_mag = savgol(a_mag, jerk_window, jerk_poly, windows["jerk_savgol"]["deriv_order"], dt)
    yr_win, yr_poly = windows["yaw_rate_savgol"]["window_length"], windows["yaw_rate_savgol"]["poly_order"]
    yaw_rate = savgol(heading, yr_win, yr_poly, windows["yaw_rate_savgol"]["deriv_order"], dt)
    ya_win, ya_poly = windows["yaw_acceleration_savgol"]["window_length"], windows["yaw_acceleration_savgol"]["poly_order"]
    yaw_acc = savgol(heading, ya_win, ya_poly, windows["yaw_acceleration_savgol"]["deriv_order"], dt)
    signals = {
        "lon_acceleration": a_lon,
        "lat_acceleration": a_lat,
        "lon_jerk": j_lon,
        "mag_jerk": j_mag,
        "yaw_rate": yaw_rate,
        "yaw_acceleration": yaw_acc,
    }
    checks = {}
    for name, values in signals.items():
        low, high = float(thr[name]["min"]), float(thr[name]["max"])
        bad = _within_bound(values, low, high)
        frames = np.flatnonzero(bad)
        distance = np.maximum(low - values, values - high)  # how far outside, per frame (<= 0 inside)
        worst = int(np.argmax(distance))
        checks[name] = {
            "low": low,
            "high": high,
            "within": not bool(np.any(bad)),
            "violating_frames": [int(f) for f in frames],
            "worst_frame": worst,
            "worst_value": float(values[worst]),
        }
    return {"score": 1.0 if all(c["within"] for c in checks.values()) else 0.0, "checks": checks}


# ----------------------------------------------------------------------------- violations
def speed_limit_compliance(speed, lane_idx, lane_limits, max_overspeed_value_threshold=2.23) -> dict:
    """devkit speed_limit_compliance (speed_limit_compliance.py:113-140 extraction, :174-203 score).

    depth_t = speed - limit where a limit is known and speed > it, else 0 (frames with no lane or no
    limit data are never a violation). score = 1.0 if no frame has depth > 0, else
    max(0, 1 - sum(depth) * dt / (max_overspeed_value_threshold * duration)); duration = (n - 1) * dt.
    -> {score, max_overspeed_mps, frames_over, frames_with_limit, n_frames}."""
    speed = np.abs(np.asarray(speed, dtype=np.float64))
    lane_idx = np.asarray(lane_idx)
    limit = np.array([lane_limits.get(int(li), np.nan) if li >= 0 else np.nan for li in lane_idx], dtype=np.float64)
    known = np.isfinite(limit) & (limit > 0)
    depth = np.where(known, np.maximum(speed - np.nan_to_num(limit), 0.0), 0.0)
    n = len(depth)
    dt_local = 1.0  # cancels in the ratio below (sum * dt / (thr * (n - 1) * dt))
    duration = (n - 1) * dt_local
    thr = max(float(max_overspeed_value_threshold), 1e-3)
    if not np.any(depth > 0) or duration <= 0:
        score = 1.0
    else:
        score = float(max(0.0, 1.0 - float(np.sum(depth)) * dt_local / (thr * duration)))
    return {
        "score": score,
        "max_overspeed_mps": float(np.max(depth)) if n else 0.0,
        "frames_over": int(np.sum(depth > 0)),
        "frames_with_limit": int(np.sum(known)),
        "n_frames": int(n),
    }


def drivable_area_compliance(offroad) -> float:
    """Binary: 1.0 when no frame has the offroad flag (devkit corners_in_drivable_area, np.all,
    drivable_area_compliance.py:180-184)."""
    offroad = np.asarray(offroad, dtype=np.float64).reshape(-1)
    return 1.0 if not np.any(offroad > 0) else 0.0


# ----------------------------------------------------------------------------- delegated
def _collision_metrics(frames: dict) -> tuple[float | None, float | None, list[str]]:
    """no_ego_at_fault_collisions and time_to_collision_within_bound via scripts/g1_collision.py.

    Any failure (module missing, exception, None result) leaves the metric None with its reason; nothing is
    approximated here. Argument shapes handed to the contract (assumed, not verified: the module did not
    exist when this was written): ego_xyh (T,3), ego_speed (T,), others_xyh (T,N,3), others_speed (T,N),
    others_len / others_wid / others_types (N,)."""
    module, reason = _import_sibling("g1_collision")
    if module is None:
        return None, None, [f"no_ego_at_fault_collisions/time_to_collision_within_bound: g1_collision unavailable ({reason})"]
    out: list[float | None] = [None, None]
    notes: list[str] = []
    args = (
        frames["ego_xyh"], frames["ego_len"], frames["ego_wid"], frames["ego_speed"],
        frames["others_xyh"], frames["others_len"], frames["others_wid"], frames["others_speed"], frames["others_types"],
    )
    # per-frame validity mask: never-created / removed slots are skipped, never fed in as zeros at the origin
    kwargs = {"others_active": frames["others_active"]}
    try:
        result = module.at_fault_collision(*args, frames["dt"], **kwargs)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"no_ego_at_fault_collisions: at_fault_collision failed: {type(exc).__name__}: {exc}")
        result = None
    if result is not None:
        at_fault = result.get("at_fault")
        if at_fault is None:
            notes.append("no_ego_at_fault_collisions: at_fault_collision returned at_fault=None")
        else:
            out[0] = 0.0 if bool(at_fault) else 1.0
    else:
        notes.append("no_ego_at_fault_collisions: at_fault_collision returned None")
    try:
        ttc = module.ttc_within_bound(*args, frames["dt"], **kwargs)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"time_to_collision_within_bound: ttc_within_bound failed: {type(exc).__name__}: {exc}")
        ttc = None
    if ttc is None:
        notes.append("time_to_collision_within_bound: ttc_within_bound returned None")
    else:
        out[1] = 1.0 if bool(ttc) else 0.0
    return out[0], out[1], notes


def _median_or_zero(values: np.ndarray, axis: int) -> np.ndarray:
    """Median over axis ignoring non-finite entries; a slice with none at all (a slot never valid) is 0."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    median = np.nanmedian(np.where(finite, values, 0.0), axis=axis)  # no NaN left: nanmedian cannot warn
    return np.where(np.any(finite, axis=axis), median, 0.0)


def _collision_inputs(agent_f32, agent_i32, n_frames: int, dt: float, others_active=None) -> dict:
    """Arrays for the collision contract from the replay chunks (all slots but the ego are 'others')."""
    a32 = agent_f32[:n_frames].astype(np.float64)
    i32 = agent_i32[:n_frames]
    ego_xyh = a32[:, EGO, [F32_X, F32_Y, F32_H]]
    cap = a32.shape[1]
    others = np.arange(1, cap)
    others_xyh = a32[:, others][:, :, [F32_X, F32_Y, F32_H]]
    others_valid = i32[:n_frames, others, I32_SIM_VALID] == 1
    len_wid = a32[:, others][:, :, [F32_LEN, F32_WID]]
    len_wid = np.where(others_valid[:, :, None], len_wid, np.nan)
    return {
        "ego_xyh": ego_xyh,
        "ego_len": float(_median_or_zero(a32[:, EGO, F32_LEN], axis=0)),
        "ego_wid": float(_median_or_zero(a32[:, EGO, F32_WID], axis=0)),
        "ego_speed": np.abs(a32[:, EGO, F32_SPD]),
        "others_xyh": np.where(others_valid[:, :, None], others_xyh, np.nan),
        "others_len": _median_or_zero(len_wid[:, :, 0], axis=0),
        "others_wid": _median_or_zero(len_wid[:, :, 1], axis=0),
        "others_speed": np.where(others_valid, np.abs(a32[:, others, F32_SPD]), np.nan),
        "others_active": others_active if others_active is not None else others_valid,
        "others_types": np.nan_to_num(np.median(i32[:n_frames, others, I32_TYPE].astype(np.float64), axis=0)),
        "dt": dt,
    }


# ----------------------------------------------------------------------------- validity
def classify_validity(bin_data, replay, thresholds=None) -> dict:
    """-> {valid, reason, route_arc_m, log_arc_m, first_removed_frame, first_invalid_pos_frame}.

    degenerate_route: route arc length < min_route_arc_m, or the ego is removed / at an INVALID position
    within the first `early_removed_frame_max` frames (frame 0 excluded: the hook forces removed=0 there,
    route doc G.6). A removal later in the window is the kernel retiring a replay ego that reached the end
    of its logged route (drive.h:1385-1390): the scenario stays valid, `ego_retired_frame` records it and
    score_from_data stops scoring at that frame (route completed early; parent ruling 2026-11-26).
    stationary_log: safe-driver log arc length over the window < min_log_arc_m (checked only when the
    route is not degenerate)."""
    thr = (thresholds or load_thresholds())["validity"]
    _, chunks = replay
    agent_f32, agent_i32 = chunks["agent_f32"], chunks["agent_i32"]
    n_frames = int(min(agent_f32.shape[0], agent_i32.shape[0]))
    route_arc = arc_len(expert_route_xy(bin_data))
    log_xy = np.stack([bin_data["agents"][EGO]["cols"]["x"], bin_data["agents"][EGO]["cols"]["y"]], axis=1)
    log_arc = arc_len(log_xy[:n_frames])
    removed = np.asarray(agent_i32[:n_frames, EGO, I32_REMOVED]) == 1
    pos = np.asarray(agent_f32[:n_frames, EGO, [F32_X, F32_Y]], dtype=np.float64)
    bad_pos = np.any(~np.isfinite(pos) | (pos <= INVALID_POSITION + INVALID_POS_MARGIN), axis=1)
    first_removed = int(np.flatnonzero(removed[1:])[0] + 1) if np.any(removed[1:]) else None
    first_bad = int(np.flatnonzero(bad_pos[1:])[0] + 1) if np.any(bad_pos[1:]) else None
    info = {
        "route_arc_m": round(route_arc, 3),
        "log_arc_m": round(log_arc, 3),
        "first_removed_frame": first_removed,
        "first_invalid_pos_frame": first_bad,
        "frame0_invalid_pos": bool(bad_pos[0]) if n_frames else None,
        "n_frames": n_frames,
    }
    max_early = int(thr.get("early_removed_frame_max", {}).get("value", 2))
    info["ego_retired_frame"] = None
    if route_arc < float(thr["min_route_arc_m"]["value"]):
        return {"valid": False, "reason": "degenerate_route", **info}
    first_event = min((f for f in (first_removed, first_bad) if f is not None), default=None)
    if first_event is not None:
        if first_event <= max_early:
            return {"valid": False, "reason": "degenerate_route", **info}
        info["ego_retired_frame"] = first_event  # route completed early: valid, scored up to this frame
    if log_arc < float(thr["min_log_arc_m"]["value"]):
        return {"valid": False, "reason": "stationary_log", **info}
    return {"valid": True, "reason": None, **info}


# ----------------------------------------------------------------------------- scoring
def scenario_score(row: dict) -> float | None:
    """devkit per-scenario score: product of the multiplicative metrics x weighted average of the rest
    (weighted_average_metric_aggregator.py:99-124, mirrored in scripts/val14_pdm.py scenario_score with
    the same constants, imported from there). Any one of the eight metrics None -> None."""
    val14, reason = _import_sibling("val14_pdm")
    if val14 is None:
        raise RuntimeError(f"scripts/val14_pdm.py unavailable: {reason}")
    if any(row.get(name) is None for name in SCENARIO_METRICS):
        return None
    multiple = 1.0
    metric_scores = 0.0
    sum_weights = 0.0
    for key in sorted(SCENARIO_METRICS):
        value = float(row[key])
        if key in val14.SCENARIO_MULTIPLE_METRICS:
            multiple *= value
        else:
            weight = val14.SCENARIO_METRIC_WEIGHTS.get(key, val14.SCENARIO_DEFAULT_WEIGHT)
            sum_weights += weight
            metric_scores += weight * value
    return multiple * (metric_scores / sum_weights if sum_weights else 0.0)


def threshold_sources(thresholds: dict) -> list[dict]:
    """Flat view of the table: every {path, value, source} for the output JSON."""
    flat = []

    def walk(node, path):
        if isinstance(node, dict) and "source" in node:
            if "value" in node:  # one yaml constant per node
                flat.append({"name": path, "value": node["value"], "source": node["source"]})
            for key, child in node.items():  # min / max / window constants sharing the node's source
                if isinstance(child, (int, float)) and not isinstance(child, bool) and key not in ("value",):
                    flat.append({"name": f"{path}.{key}", "value": child, "source": node["source"]})
            return
        if isinstance(node, dict):
            for key, child in node.items():
                if not key.startswith("_"):
                    walk(child, f"{path}.{key}" if path else key)

    walk(thresholds, "")
    return flat


def score_from_data(bin_data: dict, replay: tuple, thresholds: dict | None = None, dt: float = 0.1, name: str = "") -> dict:
    """One scenario row from an already read bin and replay (pure). Invalid scenarios carry
    valid=False / reason and all-None metrics."""
    thresholds = thresholds or load_thresholds()
    _, chunks = replay
    agent_f32, agent_i32, metrics_f32 = chunks["agent_f32"], chunks["agent_i32"], chunks["metrics_f32"]
    n_frames = int(min(agent_f32.shape[0], agent_i32.shape[0], metrics_f32.shape[0]))
    validity = classify_validity(bin_data, replay, thresholds)
    row = {
        "scenario": name,
        "valid": validity["valid"],
        "reason": validity["reason"],
        "n_frames": n_frames,
        "dt": float(dt),
        "score": None,
        "deviations": DEVIATIONS,
        "notes": [],
    }
    row.update({metric: None for metric in SCENARIO_METRICS})
    row.update({k: v for k, v in validity.items() if k not in ("valid", "reason")})
    if not validity["valid"]:
        return row
    # A late removal (ego retired at the end of its logged route) is not scored from that frame on.
    n_eval = int(validity.get("ego_retired_frame") or n_frames)
    row["n_frames_scored"] = n_eval
    a32 = agent_f32[:n_eval].astype(np.float64)
    i32 = agent_i32[:n_eval]
    ego = a32[:, EGO]
    pos_ok = np.all(np.isfinite(ego[:, [F32_X, F32_Y]]) & (ego[:, [F32_X, F32_Y]] > INVALID_POSITION + INVALID_POS_MARGIN), axis=1) & (i32[:, EGO, I32_REMOVED] != 1)
    ego_xy = ego[:, [F32_X, F32_Y]]
    log_xy = np.stack([bin_data["agents"][EGO]["cols"]["x"][:n_frames], bin_data["agents"][EGO]["cols"]["y"][:n_frames]], axis=1).astype(np.float64)
    log_ok = np.asarray(bin_data["agents"][EGO]["cols"]["valid"][:n_frames]) == 1
    route_xy = expert_route_xy(bin_data)
    _, ego_offset = arclength_on_route(route_xy, ego_xy[pos_ok])
    row["max_ego_route_offset_m"] = round(float(np.max(ego_offset)), 2) if len(ego_offset) else None

    progress_thr = float(thresholds["ego_progress_along_expert_route"]["score_progress_threshold"]["value"])
    progress = progress_along_expert_route(ego_xy, route_xy, log_xy, pos_ok, log_ok, progress_thr)
    row["ego_progress_along_expert_route"] = progress
    row["ego_is_making_progress"] = ego_is_making_progress(progress, thresholds["ego_is_making_progress"]["min_progress_threshold"]["value"])

    offroad = np.asarray(metrics_f32[:n_eval, EGO, M_OFFROAD], dtype=np.float64)
    row["drivable_area_compliance"] = drivable_area_compliance(offroad)
    row["offroad_frames"] = int(np.sum(offroad[:1] > 0)) + int(np.sum(offroad[1:] > 0))
    row["offroad_frame0"] = bool(offroad[0] > 0) if n_frames else None

    comfort = ego_is_comfortable(ego[:, F32_ACC_LONG], ego[:, F32_ACC_LAT], ego[:, F32_H], dt, thresholds)
    row["ego_is_comfortable"] = comfort["score"]
    row["comfort_failed_checks"] = sorted(k for k, c in comfort["checks"].items() if not c["within"])
    row["comfort_checks"] = comfort["checks"]

    lane_limits = {int(r["id"]): float(r["speed_limit"]) for r in bin_data["roads"] if r["type"] >= 0 and r["type"] <= 9 and "speed_limit" in r}
    speed = speed_limit_compliance(ego[:, F32_SPD], i32[:, EGO, I32_LANE], lane_limits, thresholds["speed_limit_compliance"]["max_overspeed_value_threshold"]["value"])
    row["speed_limit_compliance"] = speed["score"]
    row["speed_limit_detail"] = speed

    direction = driving_direction_compliance(ego_xy, route_xy, dt, pos_ok,
                                             thresholds["driving_direction_compliance"]["time_horizon"]["value"],
                                             thresholds["driving_direction_compliance"]["driving_direction_compliance_threshold"]["value"],
                                             thresholds["driving_direction_compliance"]["driving_direction_violation_threshold"]["value"])
    row["driving_direction_compliance"] = direction["score"]
    row["driving_direction_min_progress_m"] = round(direction["min_progress_m"], 3)

    collisions, ttc, notes = _collision_metrics(_collision_inputs(agent_f32, agent_i32, n_eval, dt))
    row["no_ego_at_fault_collisions"] = collisions
    row["time_to_collision_within_bound"] = ttc
    row["notes"].extend(notes)
    row["score"] = scenario_score(row)
    return row


def score_scenario(bin_path, replay_path, thresholds: dict | None = None, dt: float | None = None) -> dict:
    """Read one scenario bin + replay and score it (-> row, see score_from_data). dt: None = replay
    header 'dt', falling back to 0.1 (= log_dt, route doc C.1) and recorded in `dt_source`."""
    import data_utils.mirror_map_bin as mbin  # repo root on sys.path, as scripts/g1_eval.py does
    import pufferlib.viz

    bin_path, replay_path = Path(bin_path), Path(replay_path)
    data = mbin.read_bin(bin_path)
    header, chunks = pufferlib.viz.read_replay_zlib(str(replay_path), chunk_names={"agent_f32", "agent_i32", "metrics_f32"})
    if dt is None:
        if header.get("dt"):
            dt, source = float(header["dt"]), "replay header dt"
        else:
            dt, source = 0.1, "default 0.1 (= log_dt); replay header has no dt"
    else:
        source = "argument"
    row = score_from_data(data, (header, chunks), thresholds, dt, bin_path.stem)
    row.update({"bin": str(bin_path), "replay": str(replay_path), "dt_source": source})
    return row


def aggregate(rows: list[dict]) -> dict:
    """Cross-scenario table over valid rows: per metric mean over its non-None values with n_nonnull, plus
    the devkit aggregator number (sum of non-None / all valid rows, a None row counting as 0 --
    weighted_average_metric_aggregator.py as mirrored by scripts/val14_pdm.py final_table)."""
    valid_rows = [r for r in rows if r["valid"]]
    n_valid = len(valid_rows)
    table = {}
    for name in TABLE_COLUMNS:
        values = [float(r[name]) for r in valid_rows if r.get(name) is not None]
        table[name] = {
            "mean": float(np.mean(values)) if values else None,
            "n_nonnull": len(values),
            "mean_devkit_null_as_zero": float(np.sum(values) / n_valid) if n_valid else None,
        }
    return {
        "n_total": len(rows),
        "n_valid": n_valid,
        "n_invalid": len(rows) - n_valid,
        "invalid_reasons": dict(Counter(r["reason"] for r in rows if not r["valid"])),
        "table": table,
    }


def _parse_pair(text: str) -> tuple[str, str]:
    bin_path, sep, replay_path = text.partition(":")
    if not sep or not bin_path or not replay_path:
        raise argparse.ArgumentTypeError(f"expected BIN:REPLAY, got {text!r}")
    return bin_path, replay_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="+", type=_parse_pair, help="SCENARIO.bin:REPLAY.replay.zlib")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--dt", type=float, default=None, help="override the replay dt")
    parser.add_argument("--repo-root", default=None, help="repo root to import data_utils / pufferlib from")
    args = parser.parse_args()
    if args.repo_root:
        import sys

        sys.path.insert(0, args.repo_root)
    thresholds = load_thresholds()
    rows = [score_scenario(b, r, thresholds, args.dt) for b, r in args.pairs]
    result = {
        "thresholds": threshold_sources(thresholds),
        "aggregate": aggregate(rows),
        "rows": rows,
        "deviations": DEVIATIONS,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result["aggregate"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
