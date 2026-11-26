"""Pure-numpy port of the nuPlan-devkit "ego at-fault collision" rule for G1 replay evaluation.

Source of truth (read-only copy on lab42): /media/pc/data2/rino_we/nuplan-devkit at commit ce3c323
(v1.2, 2023-04-27). Every rule cites file:line of that checkout. Short cites used below:
    NAFC = nuplan/planning/metrics/evaluation_metrics/common/no_ego_at_fault_collisions.py
    OBOX = nuplan/common/actor_state/oriented_box.py
    IDMU = nuplan/planning/simulation/observation/idm/utils.py
    CUTL = nuplan/planning/metrics/utils/collision_utils.py
    TTC  = nuplan/planning/metrics/evaluation_metrics/common/time_to_collision_within_bound.py
All numeric thresholds live in g1_collision_thresholds.json next to this file (with their sources).

The task brief named every_pose_metric.py, time_to_collision_within_bound_statistic.py and a
classify_collision function with a "stopped >= N seconds" rule. None of these exist in the lab42
checkout; the real implementation is NAFC (EgoAtFaultCollisionStatistics, _get_collision_type) and its
stopped-ego rule is an instantaneous speed test (NAFC:57-61). This port follows the real source.

Declared deviations from devkit (the contract has no input for them):
  1. The relative-angle tests (IDMU:19-30) are measured from the ego box centre, not the ego rear axle
     (NAFC:68). Only tracks within ~ +/-20 deg of the ego lateral axis can change class.
  2. ACTIVE_LATERAL_COLLISION is at fault only when ego is outside common/connected route objects
     (NAFC:149-154); that needs the map-based ego_lane_change metric. Such an event gets at_fault=None
     and the top-level at_fault is None when no other event is at fault.
  3. shapely predicates are replaced by an exact separating-axis test on the same closed polygons;
     float behaviour at exact contact is not bit-identical to GEOS (未验证).
"""
from __future__ import annotations

import json
from enum import IntEnum
from pathlib import Path
from typing import Optional

import numpy as np

_THRESHOLDS = json.loads((Path(__file__).resolve().parent / "g1_collision_thresholds.json").read_text(encoding="utf-8"))

# Agent types: pufferlib/ocean/drive/constants.h:26-30 (AGENT TYPE)
AGENT_UNKNOWN = 0
AGENT_VEHICLE = 1
AGENT_PEDESTRIAN = 2
AGENT_CYCLIST = 3

# CUTL:25-32 (CollisionType) - identical integer values.
class CollisionType(IntEnum):
    """Collision classes of the nuPlan devkit (CUTL:25-32)."""

    STOPPED_EGO_COLLISION = 0
    STOPPED_TRACK_COLLISION = 1
    ACTIVE_FRONT_COLLISION = 2
    ACTIVE_REAR_COLLISION = 3
    ACTIVE_LATERAL_COLLISION = 4


# NAFC:48 (stopped_speed_threshold), NAFC:57
STOPPED_EGO_SPEED_MPS = float(_THRESHOLDS["collision_classification"]["stopped_ego_speed_threshold_mps"]["value"])
# IDMU:191 (is_track_stopped default). All constants.h agent types are moving-agent types in devkit
# terms, so the non-Agent (always stopped) branch IDMU:200 has no counterpart here.
STOPPED_TRACK_SPEED_MPS = float(_THRESHOLDS["collision_classification"]["stopped_track_speed_threshold_mps"]["value"])
# IDMU:44 (is_agent_behind angle_tolerance=150), strict '>' at IDMU:52
BEHIND_ANGLE_RAD = np.deg2rad(float(_THRESHOLDS["collision_classification"]["behind_angle_deg"]["value"]))

# CUTL:12-22 and CUTL:75-82: the three scored track groups.
_TRACK_GROUP_BY_TYPE = {AGENT_PEDESTRIAN: "VRUs", AGENT_CYCLIST: "VRUs", AGENT_VEHICLE: "vehicles"}


def track_group(agent_type: int) -> Optional[str]:
    """Devkit score group of a constants.h agent type: 'VRUs' or 'vehicles' (CUTL:12-22, :75-82).

    Returns None for constants.h UNKNOWN and for anything else: the devkit 'objects' group holds static
    types (cone/barrier/sign/generic object) that constants.h does not define.
    """
    return _TRACK_GROUP_BY_TYPE.get(int(agent_type))


def box_corners(xyh: np.ndarray, length, width) -> np.ndarray:
    """Corners (..., 4, 2) of an oriented box in devkit order FL, RL, RR, FR.

    OBOX:70-77 (corner), OBOX:91-101 (all_corners order), transform.py:97-104 (lateral unit =
    (cos(h+pi/2), sin(h+pi/2)) = (-sin h, cos h)).
    """
    xyh = np.asarray(xyh, dtype=np.float64)
    cos_h, sin_h = np.cos(xyh[..., 2]), np.sin(xyh[..., 2])
    forward = np.stack([cos_h, sin_h], axis=-1)
    left = np.stack([-sin_h, cos_h], axis=-1)
    half_len = np.asarray(length, dtype=np.float64)[..., None] / 2.0
    half_wid = np.asarray(width, dtype=np.float64)[..., None] / 2.0
    centre = xyh[..., :2]
    return np.stack(
        [
            centre + half_len * forward + half_wid * left,  # FL
            centre - half_len * forward + half_wid * left,  # RL
            centre - half_len * forward - half_wid * left,  # RR
            centre + half_len * forward - half_wid * left,  # FR
        ],
        axis=-2,
    )


def _edge_axes(corners: np.ndarray) -> np.ndarray:
    """Normals of the polygon edges (..., K, 2) used as separating axes."""
    edges = np.roll(corners, -1, axis=-2) - corners
    return np.concatenate([-edges[..., 1:2], edges[..., 0:1]], axis=-1)  # (..., K, 2)


def closed_convex_intersect(corners_a: np.ndarray, corners_b: np.ndarray) -> np.ndarray:
    """True where two closed convex polygons (or segments) share at least one point.

    Equivalent to shapely's intersects() on the two polygons (OBOX:229-232) for valid convex input:
    touching counts, containment counts. Non-finite corners never intersect.
    """
    shape = np.broadcast_shapes(corners_a.shape[:-2], corners_b.shape[:-2])
    a = np.broadcast_to(corners_a, shape + corners_a.shape[-2:]).reshape(-1, *corners_a.shape[-2:])
    b = np.broadcast_to(corners_b, shape + corners_b.shape[-2:]).reshape(-1, *corners_b.shape[-2:])
    axes = np.concatenate([_edge_axes(a), _edge_axes(b)], axis=-2)  # (P, Ka + Kb, 2)
    proj_a = np.einsum("pik,pak->pai", a, axes)
    proj_b = np.einsum("pik,pak->pai", b, axes)
    lo = np.maximum(proj_a.min(axis=-1), proj_b.min(axis=-1))
    hi = np.minimum(proj_a.max(axis=-1), proj_b.max(axis=-1))
    return (lo <= hi).all(axis=-1).reshape(shape)


def in_collision(xyh_a, len_a, wid_a, xyh_b, len_b, wid_b, radius_m=None) -> np.ndarray:
    """devkit in_collision (OBOX:220-233): circle pre-check, then exact polygon test.

    radius_m is OBOX's radius_threshold: None (or 0) means the default
    (hypot(w_a, l_a) + hypot(w_b, l_b)) / 2 (OBOX:210-213). It is only a conservative filter.
    """
    xyh_a = np.asarray(xyh_a, dtype=np.float64)
    xyh_b = np.asarray(xyh_b, dtype=np.float64)
    if not radius_m:  # OBOX:210 'if not radius_threshold'
        radius_m = (np.hypot(np.asarray(wid_a, dtype=np.float64), np.asarray(len_a, dtype=np.float64))
                    + np.hypot(np.asarray(wid_b, dtype=np.float64), np.asarray(len_b, dtype=np.float64))) / 2.0
    distance = np.hypot(xyh_a[..., 0] - xyh_b[..., 0], xyh_a[..., 1] - xyh_b[..., 1])  # OBOX:215
    near = distance < radius_m  # OBOX:217 strict
    hit = closed_convex_intersect(box_corners(xyh_a, len_a, wid_a), box_corners(xyh_b, len_b, wid_b))
    return near & hit


def _validate(ego_xyh, others_xyh, others_speed, others_types, dt) -> tuple:
    ego_xyh = np.asarray(ego_xyh, dtype=np.float64)
    others_xyh = np.asarray(others_xyh, dtype=np.float64)
    if ego_xyh.ndim != 2 or ego_xyh.shape[1] != 3:
        raise ValueError(f"ego_xyh must be (T, 3), got {ego_xyh.shape}")
    if others_xyh.ndim != 3 or others_xyh.shape[2] != 3 or others_xyh.shape[0] != ego_xyh.shape[0]:
        raise ValueError(f"others_xyh must be (T, N, 3) sharing T with ego_xyh, got {others_xyh.shape}")
    t_steps, n_tracks = others_xyh.shape[:2]
    if np.asarray(others_speed).shape != (t_steps, n_tracks):
        raise ValueError(f"others_speed must be ({t_steps}, {n_tracks}), got {np.asarray(others_speed).shape}")
    if np.asarray(others_types).shape != (n_tracks,):
        raise ValueError(f"others_types must be ({n_tracks},), got {np.asarray(others_types).shape}")
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    return ego_xyh, others_xyh, np.asarray(others_speed, dtype=np.float64), np.asarray(others_types)


def _relative_angle(ego_xyh: np.ndarray, other_xyh: np.ndarray) -> np.ndarray:
    """IDMU:19-30 (get_agent_relative_angle), measured from the ego box centre (deviation 1).

    NaN (zero offset) and |cos| > 1 by rounding both map to 'not behind', as in devkit where the
    NaN comparison is False.
    """
    offset_x = other_xyh[..., 0] - ego_xyh[..., 0]
    offset_y = other_xyh[..., 1] - ego_xyh[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_angle = (offset_x * np.cos(ego_xyh[..., 2]) + offset_y * np.sin(ego_xyh[..., 2])) / np.hypot(offset_x, offset_y)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.where(np.isnan(angle), 0.0, angle)


def _stopped_seconds(ego_speed: np.ndarray, dt: float) -> np.ndarray:
    """(T,) span of the run of stopped samples (speed <= STOPPED_EGO_SPEED_MPS) ending at each t.

    Informational only: NAFC:57 tests the instantaneous speed, this devkit version has no duration
    rule. n consecutive stopped samples span (n - 1) * dt, 0.0 where ego is not stopped.
    """
    stopped = ego_speed <= STOPPED_EGO_SPEED_MPS
    index = np.arange(len(ego_speed))
    last_moving = np.maximum.accumulate(np.where(stopped, -1, index))
    return np.maximum(index - last_moving - 1, 0) * dt


def at_fault_collision(ego_xyh, ego_len, ego_wid, ego_speed, others_xyh, others_len, others_wid, others_speed,
                       others_types, dt, others_active=None) -> dict:
    """Port of NAFC find_new_collisions + classify_at_fault_collisions over a replay.

    Args:
        ego_xyh: (T, 3) ego box centre x, y, heading [rad].
        ego_len, ego_wid: ego box length / width [m].
        ego_speed: (T,) ego speed [m/s].
        others_xyh: (T, N, 3) track box centres x, y, heading [rad].
        others_len, others_wid: (N,) track box length / width [m].
        others_speed: (T, N) track speed [m/s].
        others_types: (N,) constants.h agent types (0 unknown, 1 vehicle, 2 pedestrian, 3 cyclist).
            Not used by the classification: every one of these is a moving-agent type, so the
            stopped-track test is speed-based for all of them (IDMU:198-201). Use track_group() for
            the devkit score groups.
        dt: sample spacing [s] (only used for ego_stopped_seconds).
        others_active: (T, N) bool mask, False = slot not counted. None = all counted.

    Returns:
        any_collision: True if any active track box overlaps ego at any timestamp.
        at_fault: True if some event is at fault; None if none is but an ACTIVE_LATERAL event cannot be
            decided (deviation 2); else False.
        events: one dict per track, at the first timestamp it overlaps ego (NAFC:91-92, :102-107):
            t (int), j (int), collision_type (CollisionType int, CUTL:25-32),
            at_fault (True / False / None), ego_stopped_seconds (float, informational).

    Rules, in evaluation order:
      overlap     in_collision: circle pre-check + polygon intersects, touching counts (OBOX:201-233)
      once/track  a collided track is never re-counted (NAFC:100-107)
      type        ego speed <= 0.05 -> STOPPED_EGO (NAFC:57-61)
                  track speed <= 0.05 -> STOPPED_TRACK (NAFC:64-65, IDMU:191-202)
                  relative angle > 150 deg -> ACTIVE_REAR (NAFC:68-69, IDMU:44-52)
                  ego front edge FL->FR intersects track box -> ACTIVE_FRONT (NAFC:72-78)
                  else ACTIVE_LATERAL (NAFC:81-82)
      at fault    ACTIVE_FRONT or STOPPED_TRACK -> True; ACTIVE_LATERAL -> only off common/connected
                  route objects, undecidable here -> None; STOPPED_EGO / ACTIVE_REAR -> False
                  (NAFC:143-154)
    """
    ego_xyh, others_xyh, others_speed, others_types = _validate(ego_xyh, others_xyh, others_speed, others_types, dt)
    t_steps, n_tracks = others_xyh.shape[:2]
    ego_speed = np.asarray(ego_speed, dtype=np.float64).reshape(t_steps)

    if others_active is None:
        active = np.ones((t_steps, n_tracks), dtype=bool)
    else:
        active = np.asarray(others_active).astype(bool).reshape(t_steps, n_tracks)

    overlap = in_collision(ego_xyh[:, None, :], ego_len, ego_wid, others_xyh, others_len, others_wid)
    overlap &= active & np.isfinite(ego_xyh).all(axis=1)[:, None] & np.isfinite(others_xyh).all(axis=-1)

    collided = overlap.any(axis=0)          # (N,)
    ev_j = np.flatnonzero(collided)
    ev_t = overlap.argmax(axis=0)[ev_j]     # first True along time

    ego_corners = box_corners(ego_xyh, ego_len, ego_wid)[ev_t]            # (E, 4, 2)
    track_corners = box_corners(others_xyh, others_len, others_wid)[ev_t, ev_j]
    ego_stopped = ego_speed[ev_t] <= STOPPED_EGO_SPEED_MPS                 # NAFC:57
    track_stopped = others_speed[ev_t, ev_j] <= STOPPED_TRACK_SPEED_MPS   # NAFC:64, IDMU:201
    behind = _relative_angle(ego_xyh[ev_t], others_xyh[ev_t, ev_j]) > BEHIND_ANGLE_RAD  # NAFC:68, IDMU:52
    # NAFC:72-77: LineString([exterior.coords[0], exterior.coords[3]]) = FL -> FR (OBOX:91-101)
    front_edge = np.stack([ego_corners[:, 0], ego_corners[:, 3]], axis=1)
    front_hit = closed_convex_intersect(front_edge, track_corners)

    stopped_seconds = _stopped_seconds(ego_speed, dt)[ev_t]
    events = []
    for k in range(len(ev_j)):
        if ego_stopped[k]:
            collision_type, at_fault = CollisionType.STOPPED_EGO_COLLISION, False
        elif track_stopped[k]:
            collision_type, at_fault = CollisionType.STOPPED_TRACK_COLLISION, True
        elif behind[k]:
            collision_type, at_fault = CollisionType.ACTIVE_REAR_COLLISION, False
        elif front_hit[k]:
            collision_type, at_fault = CollisionType.ACTIVE_FRONT_COLLISION, True
        else:
            collision_type, at_fault = CollisionType.ACTIVE_LATERAL_COLLISION, None
        events.append(
            {
                "t": int(ev_t[k]),
                "j": int(ev_j[k]),
                "collision_type": collision_type,
                "at_fault": at_fault,
                "ego_stopped_seconds": float(stopped_seconds[k]),
            }
        )
    events.sort(key=lambda e: (e["t"], e["j"]))

    if any(e["at_fault"] is True for e in events):
        at_fault: Optional[bool] = True
    elif any(e["at_fault"] is None for e in events):
        at_fault = None
    else:
        at_fault = False
    return {"any_collision": len(events) > 0, "at_fault": at_fault, "events": events}


def ttc_within_bound(ego_xyh, ego_speed, others_xyh, others_speed, others_len, others_wid, others_types, dt,
                     time_bound_s=None, radius_m=None, others_active=None) -> Optional[bool]:
    """NOT PORTED: always returns None. The devkit TTC cannot be evaluated exactly from these inputs.

    Blocking rules in TTC (time_to_collision_within_bound.py):
      1. Track filter TTC:85-99 keeps a track if it is ahead (< 30 deg) OR if ego is outside
         common/connected route objects or inside an INTERSECTION map layer and the track is not
         behind. Both conditions need the map-based ego_lane_change metric and the map API; the
         signature has neither. Dropping them would over-state TTC whenever cross/lateral tracks matter.
      2. TTC=0 at every timestamp with an at-fault collision (TTC:265-268) needs the collision geometry,
         but the signature carries no ego length/width (nor does the ego box itself, TTC:149, :203-208).
      3. The ahead/behind angles use the ego rear axle (TTC:90, :96), which the signature cannot express.
    The devkit statistic itself (TTC:474, :487-492): True iff at every timestamp the minimal TTC over
    the projected constant-speed boxes is strictly greater than least_min_ttc (0.95 s, yaml), with TTC
    left at inf when ego is stopped (<= 0.005 m/s, TTC:270-272) or no track is relevant; 'within bound'
    True therefore means no violation. time_bound_s maps to least_min_ttc, radius_m only to the
    in_collision circle pre-check (OBOX:201-217; the devkit TTC has no radius inflation, it elongates
    boxes: TTC:119-129). None of these are applied because the result would not be the devkit's.

    Args mirror the contract; they are accepted but not evaluated.
    Returns:
        None.
    """
    return None


__all__ = [
    "AGENT_UNKNOWN", "AGENT_VEHICLE", "AGENT_PEDESTRIAN", "AGENT_CYCLIST",
    "CollisionType", "STOPPED_EGO_SPEED_MPS", "STOPPED_TRACK_SPEED_MPS", "BEHIND_ANGLE_RAD",
    "track_group", "box_corners", "closed_convex_intersect", "in_collision",
    "at_fault_collision", "ttc_within_bound",
]
