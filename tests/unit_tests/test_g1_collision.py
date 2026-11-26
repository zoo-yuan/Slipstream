"""Unit tests for scripts/g1_collision.py (pure-numpy port of nuPlan-devkit v1.2 @ ce3c323).

Every assertion cites the devkit file:line it checks. Devkit checkout (lab42, read-only):
/media/pc/data2/rino_we/nuplan-devkit, commit ce3c323. Short cites:
    NAFC = nuplan/planning/metrics/evaluation_metrics/common/no_ego_at_fault_collisions.py
    TTC   = nuplan/planning/metrics/evaluation_metrics/common/time_to_collision_within_bound.py
    OBOX  = nuplan/common/actor_state/oriented_box.py
    IDMU  = nuplan/planning/simulation/observation/idm/utils.py
    CUTL  = nuplan/planning/metrics/utils/collision_utils.py

All fixtures are hand-computable: ego 4.0 x 2.0 m, heading 0 (+x), so ego front bumper x = x_e + 2.0
and rear bumper x = x_e - 2.0 (OBOX:70-77, transform.py:97-104). dt = 0.1 s.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import g1_collision as g1c  # noqa: E402

DT = 0.1
LEN = 4.0
WID = 2.0
FRONT = g1c.CollisionType.ACTIVE_FRONT_COLLISION
REAR = g1c.CollisionType.ACTIVE_REAR_COLLISION
LATERAL = g1c.CollisionType.ACTIVE_LATERAL_COLLISION
STOPPED_EGO = g1c.CollisionType.STOPPED_EGO_COLLISION


def line(t_steps, x0, speed, y=0.0, heading=0.0):
    """Constant-speed straight pose series (T, 3) moving along its own heading (x0 along the heading axis)."""
    t = np.arange(t_steps)
    return np.stack([x0 + speed * DT * t * np.cos(heading), y + speed * DT * t * np.sin(heading),
                     np.full(t_steps, heading)], axis=-1)


def run(ego_xyh, ego_speed, others_xyh, others_speed, others_active=None, others_types=None, n=None):
    """Call at_fault_collision with 4.0 x 2.0 m boxes and VEHICLE type unless overridden."""
    n = n or others_xyh.shape[1]
    t_steps = ego_xyh.shape[0]
    return g1c.at_fault_collision(
        ego_xyh, LEN, WID, np.broadcast_to(np.asarray(ego_speed, dtype=float), (t_steps,)),  # scalar = constant
        others_xyh, np.full(n, LEN), np.full(n, WID), np.asarray(others_speed, dtype=float),
        np.full(n, g1c.AGENT_VEHICLE) if others_types is None else others_types,
        DT, others_active,
    )


# ---------------------------------------------------------------- (a) front collision -> at fault
def test_ego_front_hits_moving_lead_is_at_fault():
    t_steps = 5
    ego = line(t_steps, 0.0, 6.0)          # x = 0.6 t, front = 0.6 t + 2.0
    lead = line(t_steps, 5.0, 3.0)          # x = 5 + 0.3 t, rear = 3.0 + 0.3 t
    # hand calc: gap = lead rear - ego front = 1.0 - 0.3 t -> t=3: 0.1 m, t=4: -0.2 m (0.2 m overlap)
    res = run(ego, 6.0, lead[:, None], np.full((t_steps, 1), 3.0))

    # one event, at the first overlap only: NAFC:102-107 (find_new_collisions), :91-92 (one collision per track)
    assert len(res["events"]) == 1
    ev = res["events"][0]
    assert (ev["t"], ev["j"]) == (4, 0)
    # ego 6 m/s and lead 3 m/s are both > 0.05 -> neither stopped branch (NAFC:57, :64; IDMU:191-202);
    # lead centre is straight ahead (0 deg, not > 150 deg) -> not ACTIVE_REAR (NAFC:68-69; IDMU:44-52);
    # ego front edge FL->FR crosses the lead box -> ACTIVE_FRONT (NAFC:72-78; OBOX:91-101)
    assert ev["collision_type"] == FRONT == 2
    assert type(ev["collision_type"]) is g1c.CollisionType
    # ACTIVE_FRONT is in the at-fault set: NAFC:143-147
    assert ev["at_fault"] is True
    assert ev["ego_stopped_seconds"] == 0.0
    assert res["any_collision"] is True
    assert res["at_fault"] is True


# ------------------------------------------- (b) rear collision into ego -> collision, not at fault
def test_follower_front_hits_ego_rear_is_collision_but_not_at_fault():
    t_steps = 9
    ego = line(t_steps, 0.0, 5.0)              # x = 0.5 t, rear = 0.5 t - 2.0
    follower = line(t_steps, -5.875, 7.5)      # x = -5.875 + 0.75 t, front = -3.875 + 0.75 t
    # hand calc: gap = ego rear - follower front = 1.875 - 0.25 t -> t=7: 0.125 m, t=8: -0.125 m
    res = run(ego, 5.0, follower[:, None], np.full((t_steps, 1), 7.5))

    assert res["any_collision"] is True
    assert len(res["events"]) == 1
    ev = res["events"][0]
    assert (ev["t"], ev["j"]) == (8, 0)
    # follower centre at t=8 is x=-1.125, i.e. 180 deg behind ego (x=4.0): > 150 deg -> ACTIVE_REAR
    # (NAFC:68-69; IDMU:44-52 angle_tolerance=150, strict '>')
    assert ev["collision_type"] == REAR == 3
    # ACTIVE_REAR is not in the at-fault set: NAFC:143-154
    assert ev["at_fault"] is False
    assert res["at_fault"] is False


# ------------------------------------- (c) ego stopped (longer than any threshold) then hit -> not at fault
def test_stopped_ego_hit_from_the_front_is_not_at_fault():
    t_steps = 13
    ego_speed = np.array([2.0] * 3 + [0.0] * 10)
    ego_x = 0.2 * np.minimum(np.arange(t_steps), 3)      # 0.2 t up to t=3, then 0.6
    ego = np.stack([ego_x, np.zeros(t_steps), np.zeros(t_steps)], axis=-1)
    oncoming = line(t_steps, 10.0, 5.0, heading=np.pi)    # heading pi -> x = 10 - 0.5 t, front bumper = 8 - 0.5 t
    # hand calc: ego front = 2.6; overlap when 8 - 0.5 t < 2.6 -> t > 10.8 -> first overlap t=11 (0.1 m)
    res = run(ego, ego_speed, oncoming[:, None], np.full((t_steps, 1), 5.0))

    ev = res["events"][0]
    assert (ev["t"], ev["j"]) == (11, 0)
    # ego speed 0 <= 0.05 at t=11 -> STOPPED_EGO_COLLISION, checked before the stopped-track/behind/front
    # branches: NAFC:57-61 (instantaneous speed test; this devkit version has no duration rule)
    assert ev["collision_type"] == STOPPED_EGO == 0
    # STOPPED_EGO is not in the at-fault set: NAFC:143-154
    assert ev["at_fault"] is False
    assert res["at_fault"] is False
    # informational: stopped since t=3, hit at t=11 -> 8 intervals * 0.1 s = 0.8 s
    assert ev["ego_stopped_seconds"] == pytest.approx(0.8)


def test_creeping_ego_0p2_mps_hit_from_the_front_is_at_fault():
    """Same geometry as above, but ego still rolls at 0.2 m/s (> 0.05) when hit: devkit is instantaneous."""
    t_steps = 10
    ego_speed = np.array([2.0] * 8 + [0.2] * 2)
    ego_x = np.concatenate([0.2 * np.arange(8), [1.62, 1.64]])   # +0.02 m per step once creeping
    ego = np.stack([ego_x, np.zeros(t_steps), np.zeros(t_steps)], axis=-1)
    oncoming = line(t_steps, 10.0, 5.0, heading=np.pi)
    # hand calc: t=8: ego front 3.6 vs oncoming front 4.0 (gap 0.4); t=9: 3.62 vs 3.5 (overlap 0.12)
    res = run(ego, ego_speed, oncoming[:, None], np.full((t_steps, 1), 5.0))

    ev = res["events"][0]
    assert (ev["t"], ev["j"]) == (9, 0)
    # 0.2 > 0.05 -> not STOPPED_EGO (NAFC:57); head-on -> ACTIVE_FRONT (NAFC:72-78) -> at fault (NAFC:143-147)
    assert ev["collision_type"] == FRONT
    assert ev["at_fault"] is True
    assert ev["ego_stopped_seconds"] == 0.0


# ---------------------------------------------------------------- (d) no overlap -> no collision
def test_side_by_side_with_positive_gap_is_no_collision():
    t_steps = 6
    ego = line(t_steps, 0.0, 5.0)
    other = line(t_steps, 1.0, 5.0, y=2.25)    # lateral gap = 2.25 - 1.0 - 1.0 = 0.25 m
    # centre distance 2.25 < radius pre-check (hypot(2,4)+hypot(2,4))/2 = 4.472 (OBOX:201-217), so the
    # polygon test decides: disjoint polygons -> intersects False (OBOX:229-232)
    res = run(ego, 5.0, other[:, None], np.full((t_steps, 1), 5.0))
    assert res["events"] == []
    assert res["any_collision"] is False
    assert res["at_fault"] is False


def test_exact_edge_contact_counts_as_collision():
    """shapely intersects() is true for touching (zero-gap) polygons: OBOX:229-232."""
    t_steps = 3
    ego = line(t_steps, 0.0, 5.0)
    other = line(t_steps, -2.0, 5.0, y=2.0)    # ego y in [-1, 1], other y in [1, 3]: shared edge y = 1.0
    res = run(ego, 5.0, other[:, None], np.full((t_steps, 1), 5.0))
    assert res["any_collision"] is True
    assert len(res["events"]) == 1
    assert res["events"][0]["t"] == 0


# ------------------------------------------------------ lateral collision: fault needs the map metric
def test_lateral_collision_fault_is_undetermined_without_lane_change_metric():
    t_steps = 4
    ego = line(t_steps, 0.0, 5.0)
    t = np.arange(t_steps)
    other = np.stack([-1.0 + 0.5 * t, np.full(t_steps, 1.5), np.zeros(t_steps)], axis=-1)
    # hand calc: overlap area x in [-2, 0] + 0.5 t, y in [0.5, 1.0]; centre angle atan2(1.5, -1) = 123.7 deg
    # (< 150 deg, not behind); ego front edge x = 0.5 t + 2.0 never touches the other box (x <= 0.5 t)
    # -> ACTIVE_LATERAL (NAFC:81-82)
    res = run(ego, 5.0, other[:, None], np.full((t_steps, 1), 5.0), n=1)
    ev = res["events"][0]
    assert ev["collision_type"] == LATERAL == 4
    # lateral is at fault only if ego is not in a common/connected route object at that timestamp
    # (NAFC:149-154), which needs the map-based ego_lane_change metric -> not decidable here
    assert ev["at_fault"] is None
    assert res["at_fault"] is None
    assert res["any_collision"] is True


# ------------------------------------------------------------------- (f) inactive slots are ignored
def test_inactive_slot_is_not_counted():
    t_steps = 5
    ego = line(t_steps, 0.0, 6.0)
    lead = line(t_steps, 5.0, 3.0)
    others = np.stack([lead, lead], axis=1)                      # slot 1 would collide exactly like slot 0
    speeds = np.full((t_steps, 2), 3.0)
    active = np.ones((t_steps, 2), dtype=bool)
    active[:, 1] = False
    res = run(ego, 6.0, others, speeds, others_active=active)
    assert [(e["t"], e["j"]) for e in res["events"]] == [(4, 0)]
    assert res["at_fault"] is True

    res_all_off = run(ego, 6.0, others, speeds, others_active=np.zeros((t_steps, 2), dtype=bool))
    assert res_all_off["events"] == []
    assert res_all_off["any_collision"] is False
    assert res_all_off["at_fault"] is False


# ------------------------------------------------------------------- (e) TTC: not portable -> None
@pytest.mark.parametrize(
    "label, ego_speed, other_x0, other_speed, other_heading",
    [
        ("head-on approach", 5.0, 20.0, 5.0, np.pi),   # closing 10 m/s, overlap 4 m -> contact near t=1.6 s
        ("diverging", 5.0, 20.0, 5.0, 0.0),             # same speed, same direction -> never meets
        ("ego stopped", 0.0, 20.0, 5.0, np.pi),         # TTC:270-272 ego_speed <= 0.005 -> no TTC value
    ],
)
def test_ttc_within_bound_returns_none_because_rules_are_not_portable(label, ego_speed, other_x0, other_speed, other_heading):
    """ttc_within_bound cannot be ported exactly from its contract inputs and returns None.

    Blockers (see g1_collision.ttc_within_bound docstring): map-based track filter TTC:83-99, ego box
    dims absent from the signature (TTC:149, :203-208), rear-axle angle reference (TTC:90, :96), and
    the at-fault-collision TTC=0 rule (TTC:265-268). The three cases are the task's (e) fixtures; none
    of them can be answered without those inputs, so no boolean is fabricated.
    """
    t_steps = 20
    ego = line(t_steps, 0.0, ego_speed)
    other = line(t_steps, other_x0, other_speed, heading=other_heading)
    out = g1c.ttc_within_bound(ego, np.full(t_steps, ego_speed), other[:, None], np.full((t_steps, 1), other_speed),
                               np.array([LEN]), np.array([WID]), np.array([g1c.AGENT_VEHICLE]), DT)
    assert out is None, label


# ------------------------------------------------------------------------ primitives and plumbing
def test_box_corners_follow_devkit_order_for_90deg_heading():
    # FL, RL, RR, FR: OBOX:91-101; heading +pi/2 -> forward (0, 1), left (-1, 0): transform.py:97-104
    corners = g1c.box_corners(np.array([1.0, 1.0, np.pi / 2]), LEN, WID)
    assert corners.shape == (4, 2)
    # cos(pi/2) is 6e-17 in float, hence the tolerance on the hand-computed values
    np.testing.assert_allclose(corners, [[0.0, 3.0], [0.0, -1.0], [2.0, -1.0], [2.0, 3.0]], atol=1e-12)


def test_events_are_json_serializable():
    t_steps = 5
    res = run(line(t_steps, 0.0, 6.0), 6.0, line(t_steps, 5.0, 3.0)[:, None], np.full((t_steps, 1), 3.0))
    assert json.loads(json.dumps(res))["events"][0]["collision_type"] == 2


def test_track_group_follows_devkit_vru_vehicle_split():
    # VRU_types / [VEHICLE] / object_types: CUTL:12-22, :75-82; agent types constants.h:26-30
    assert g1c.track_group(g1c.AGENT_VEHICLE) == "vehicles"
    assert g1c.track_group(g1c.AGENT_PEDESTRIAN) == "VRUs"
    assert g1c.track_group(g1c.AGENT_CYCLIST) == "VRUs"
    assert g1c.track_group(g1c.AGENT_UNKNOWN) is None
