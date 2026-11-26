"""scripts/val14_pdm.py: official-口径 val14 table over several val14_run.sh GROUP dirs.

Contract (lane v14, 2026-11-26): the table is the nuPlan devkit WeightedAverageMetricAggregator's
`final_score` row, rebuilt from the per-scenario rows of any number of runs with the devkit's own
arithmetic (weighted_average_metric_aggregator.py:126-222, cited in the script): every column =
sum of its non-null per-scenario values / number of per-scenario rows.

The fixture below is a devkit-layout aggregator CSV written by hand (three scenarios over two
scenario types, the real 23-column layout incl. the statistic columns that are null on
per-scenario rows). Every per-scenario score is derived by hand from the challenge formula
(weights progress/TTC 5, speed limit 4, comfort 2; multiplicative collisions, drivable area,
making progress, direction):

  A (type_x): all eight metrics 1.0
      -> (5+5+4+2)/16 = 1, product 1                       -> score 1
  B (type_y): progress 0.5, direction 0.5, drivable 0, comfort 0, the rest 1.0
      -> (5*0.5+5+4+2*0)/16 = 0.71875, product 1*0*1*0.5=0  -> score 0
  C (type_x): as A, but speed limit NULL and comfort 0.5
      -> (5+5+2*0.5)/(5+5+2) = 11/12, product 1            -> score 11/12

so over A+B+C (N=3): score (1+0+11/12)/3 = 23/36, speed limit 2/3 (the NULL counts in the
denominator and not in the numerator), comfort (1+0+0.5)/3 = 0.5, drivable area 2/3, direction and
progress 5/6, the rest 1. The fixture's per-type rows carry the devkit's per-type SUMS and its
final_score row a sentinel: both must be ignored.
"""

import csv
import json
import math

import pytest

from scripts import val14_pdm as pdm

TOKENS = {"A": "aaaabbbbccccddd1", "B": "aaaabbbbccccddd2", "C": "aaaabbbbccccddd3"}
ALL_ONES = {name: 1.0 for name in pdm.TABLE_COLUMNS[1:]}
SCENARIOS = {
    "A": ("type_x", ALL_ONES, 1.0),
    "B": (
        "type_y",
        dict(
            ALL_ONES,
            ego_progress_along_expert_route=0.5,
            driving_direction_compliance=0.5,
            drivable_area_compliance=0.0,
            ego_is_comfortable=0.0,
        ),
        0.0,
    ),
    "C": ("type_x", dict(ALL_ONES, speed_limit_compliance=None, ego_is_comfortable=0.5), 11 / 12),
}
EXPECTED = {
    "score": (1 + 0 + 11 / 12) / 3,
    "speed_limit_compliance": 2 / 3,
    "driving_direction_compliance": (1 + 0.5 + 1) / 3,
    "ego_is_making_progress": 1.0,
    "no_ego_at_fault_collisions": 1.0,
    "drivable_area_compliance": (1 + 0 + 1) / 3,
    "time_to_collision_within_bound": 1.0,
    "ego_is_comfortable": (1 + 0 + 0.5) / 3,
    "ego_progress_along_expert_route": (1 + 0.5 + 1) / 3,
}
# column order of the real aggregator CSV (lab42, 2026-11-25 run)
STATISTIC_COLUMNS = (
    "corners_in_drivable_area",
    "ego_jerk",
    "ego_lane_change",
    "ego_lat_acceleration",
    "ego_lon_acceleration",
    "ego_lon_jerk",
    "ego_yaw_acceleration",
    "ego_yaw_rate",
)
CSV_COLUMNS = [
    "scenario",
    "log_name",
    "scenario_type",
    "num_scenarios",
    "planner_name",
    "aggregator_type",
    "corners_in_drivable_area",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_is_comfortable",
    "ego_is_making_progress",
    "ego_jerk",
    "ego_lane_change",
    "ego_lat_acceleration",
    "ego_lon_acceleration",
    "ego_lon_jerk",
    "ego_progress_along_expert_route",
    "ego_yaw_acceleration",
    "ego_yaw_rate",
    "no_ego_at_fault_collisions",
    "speed_limit_compliance",
    "time_to_collision_within_bound",
    "score",
]


def write_group(root, name, keys, run_ts="2026.01.01.00.00.01", checkpoint="/ckpt/model_a.pt", score_override=None):
    """One val14_run.sh GROUP dir holding one finished run of the scenarios named in `keys` (SCENARIOS).

    Also writes the devkit's per-type rows (per-type sums) and a final_score row of sentinels.
    `score_override` = {token: value} writes a score the formula does not give (devkit's column wins).
    """
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / name / "simulation" / "closed_loop_reactive_agents_pufferdrive" / run_ts
    (run_dir / "aggregator_metric").mkdir(parents=True)
    (run_dir / "code" / "hydra").mkdir(parents=True)
    if checkpoint:
        (run_dir / "code" / "hydra" / "config.yaml").write_text(f"planner:\n  pufferdrive_planner:\n    checkpoint_path: {checkpoint}\n")
    csv_path = run_dir / "aggregator_metric" / f"closed_loop_reactive_agents_weighted_average_metrics_{run_ts}.csv"

    def row(scenario, scenario_type, num_scenarios, metrics, score):
        values = {column: "" for column in CSV_COLUMNS}
        values.update(scenario=scenario, log_name="", scenario_type=scenario_type, planner_name="PufferDrivePlanner", aggregator_type="weighted_average")
        if num_scenarios is not None:
            values["num_scenarios"] = num_scenarios
        values.update({k: ("" if v is None else v) for k, v in metrics.items()})
        values["score"] = score
        return [values[column] for column in CSV_COLUMNS]

    scenarios = [(key, *SCENARIOS[key]) for key in keys]
    per_scenario = []
    for key, scenario_type, metrics, score in scenarios:
        score = (score_override or {}).get(TOKENS[key], score)
        per_scenario.append(row(TOKENS[key], scenario_type, "", metrics, score))
    by_type = {}
    for key, scenario_type, metrics, score in scenarios:
        by_type.setdefault(scenario_type, []).append((metrics, score))
    type_rows = []
    for scenario_type, members in by_type.items():
        sums = {name: sum(m[0][name] for m in members if m[0][name] is not None) for name in pdm.TABLE_COLUMNS[1:]}
        sums["score"] = sum(s for _, s in members) / len(members)
        type_rows.append(row(scenario_type, scenario_type, len(members), sums, sums["score"]))
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(per_scenario + type_rows)
        writer.writerow(row("final_score", "final_score", len(scenarios), {c: 7.7777 for c in pdm.TABLE_COLUMNS[1:]}, 7.7777))
    return str(root / name)


def make_groups(root, groups, **kwargs):
    """groups = [[scenario key, ...], ...] -> list of GROUP dirs shard_0.. (later ones = later runs)."""
    return [
        write_group(root, f"shard_{index}", keys, run_ts=f"2026.01.0{index + 1}.00.00.01", **kwargs)
        for index, keys in enumerate(groups)
    ]


def table_of(groups, policy="error"):
    table, rows, info = pdm.build(groups, policy)
    return table, rows, info


def test_sharded_table_equals_hand_computed_values(tmp_path):
    groups = make_groups(tmp_path, [["A"], ["B", "C"]])  # type_x spans both shards
    table, rows, info = table_of(groups)
    assert list(rows["scenario"]) == sorted(TOKENS.values())
    assert info["duplicate_tokens"] == []
    for column, expected in EXPECTED.items():
        assert table[column]["value"] == pytest.approx(expected, abs=1e-12), column
        assert table[column]["denominator"] == 3
        assert table[column]["non_null"] == (2 if column == "speed_limit_compliance" else 3)
        if column != "speed_limit_compliance":
            assert table[column]["numerator"] == pytest.approx(expected * 3, abs=1e-12)
    assert table["speed_limit_compliance"]["numerator"] == pytest.approx(2.0)
    # the hand-derived per-scenario scores (1, 0, 11/12) are what the cited devkit formula gives
    assert info["scenario_score_check_max_abs_diff"] == pytest.approx(0.0, abs=1e-15)
    assert {s["checkpoint"] for s in info["sources"]} == {"/ckpt/model_a.pt"}
    assert {s["challenge"] for s in info["sources"]} == {"closed_loop_reactive_agents_pufferdrive"}


def test_table_does_not_depend_on_how_scenarios_are_sharded(tmp_path):
    references = table_of(make_groups(tmp_path / "one_run", [["A", "B", "C"]]))[0]
    for index, split in enumerate(([["A"], ["B"], ["C"]], [["A", "B"], ["C"]], [["C"], ["A", "B"]])):
        table = table_of(make_groups(tmp_path / f"split_{index}", split))[0]
        for column in pdm.TABLE_COLUMNS:
            assert table[column]["value"] == pytest.approx(references[column]["value"], abs=1e-12)


def test_scenario_score_formula_on_hand_derived_values():
    def devkit_row(metrics):
        return {**{c: math.nan for c in STATISTIC_COLUMNS}, **metrics}

    assert pdm.scenario_score(devkit_row(ALL_ONES)) == pytest.approx(1.0)
    b = SCENARIOS["B"][1]
    assert pdm.scenario_score(devkit_row(b)) == pytest.approx(0.0)  # drivable area 0 zeroes the product
    comfortable = dict(b, drivable_area_compliance=1.0)
    assert pdm.scenario_score(devkit_row(comfortable)) == pytest.approx(0.5 * 0.71875)  # only direction 0.5 in the product
    assert pdm.scenario_score(devkit_row(SCENARIOS["C"][1])) == pytest.approx(11 / 12)
    assert pdm.scenario_score(devkit_row({})) == 0.0  # no weighted metric: weighted_average_metric_aggregator.py:122


def test_table_uses_the_devkit_score_column_not_a_rederivation(tmp_path, capsys):
    groups = make_groups(tmp_path, [["A", "B", "C"]], score_override={TOKENS["C"]: 0.9})
    assert pdm.main([*groups, "--label", "t"]) == 0
    table = pdm.build(groups)[0]
    assert table["score"]["value"] == pytest.approx((1 + 0 + 0.9) / 3)
    out = capsys.readouterr().out
    assert "max |diff| = " in out and "WARNING: that check FAILED" in out
    score_line = next(line for line in out.splitlines() if line.startswith("score "))
    assert score_line.split() == ["score", f"{(1 + 0.9) / 3:.4f}", "1.9", "3", "3"]  # value, numerator, denominator, non-null


def test_duplicate_tokens_are_refused_by_default(tmp_path, capsys):
    groups = make_groups(tmp_path, [["A", "B"], ["B", "C"]])  # B handed in twice
    with pytest.raises(pdm.PdmError) as caught:
        table_of(groups)
    assert TOKENS["B"] in str(caught.value)
    assert groups[0] in str(caught.value) and groups[1] in str(caught.value)
    assert pdm.main(groups) == pdm.EXIT_INCONSISTENT
    assert "1 token(s) have rows in more than one run" in capsys.readouterr().err


def test_dedup_latest_keeps_the_newest_run_and_flags_conflicting_values(tmp_path):
    older = make_groups(tmp_path, [["A"], ["B", "C"]])
    newer = write_group(tmp_path, "rerun_shard_1", "BC", run_ts="2026.06.01.12.00.00", score_override={TOKENS["B"]: 0.25})
    table, rows, info = table_of([*older, newer], policy="latest")
    assert list(rows["scenario"]) == sorted(TOKENS.values()) and info["dropped"] == 2
    assert float(rows.set_index("scenario").loc[TOKENS["B"], "score"]) == 0.25
    assert info["duplicate_tokens"] == [TOKENS["B"], TOKENS["C"]] and info["conflicts"] == {TOKENS["B"]: 0.25}
    assert table["score"]["value"] == pytest.approx((1 + 0.25 + 11 / 12) / 3)
    # --dedup first = first GROUP argument, whatever the run timestamps
    table_first, rows_first, info_first = table_of([*older, newer], policy="first")
    assert float(rows_first.set_index("scenario").loc[TOKENS["B"], "score"]) == 0.0
    assert table_first["score"]["value"] == pytest.approx(EXPECTED["score"])
    assert info_first["conflicts"] == {TOKENS["B"]: 0.25}


def test_identical_rerun_rows_are_not_a_conflict(tmp_path):
    first = make_groups(tmp_path, [["A", "B"]])
    rerun = write_group(tmp_path, "rerun", "AB", run_ts="2026.06.01.12.00.00")
    table, rows, info = table_of([*first, rerun], policy="latest")
    assert info["dropped"] == 2 and info["conflicts"] == {}
    assert len(rows) == 2 and table["score"]["value"] == pytest.approx(0.5)


def test_dedup_ties_use_the_group_argument_order(tmp_path):
    same_ts = [
        write_group(tmp_path, "g0", "A", run_ts="2026.01.01.00.00.01", score_override={TOKENS["A"]: 0.2}),
        write_group(tmp_path, "g1", "A", run_ts="2026.01.01.00.00.01", score_override={TOKENS["A"]: 0.8}),
    ]
    latest = table_of(same_ts, policy="latest")[1]
    first = table_of(same_ts, policy="first")[1]
    assert float(latest.loc[0, "score"]) == 0.8 and latest.loc[0, "group"].endswith("g1")
    assert float(first.loc[0, "score"]) == 0.2 and first.loc[0, "group"].endswith("g0")


def test_runs_of_different_checkpoints_are_refused(tmp_path):
    groups = make_groups(tmp_path, [["A"], ["B", "C"]])
    (tmp_path / "shard_1" / "simulation" / "closed_loop_reactive_agents_pufferdrive" / "2026.01.02.00.00.01" / "code" / "hydra" / "config.yaml").write_text(
        "planner:\n  pufferdrive_planner:\n    checkpoint_path: /ckpt/model_b.pt\n"
    )
    with pytest.raises(pdm.PdmError, match="different checkpoints"):
        table_of(groups)
    unknown = make_groups(tmp_path / "unknown", [["A"]], checkpoint=None)[0]
    assert {s["checkpoint"] for s in table_of([unknown])[2]["sources"]} == {None}


def test_group_without_aggregator_csv_is_refused(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(pdm.PdmError, match="not OUT"):
        table_of([str(tmp_path / "out")])


def test_cli_expect_tokens_coverage(tmp_path, capsys):
    groups = make_groups(tmp_path, [["A", "B"], ["C"]])
    tokens = tmp_path / "tokens.txt"
    tokens.write_text(f" {TOKENS['A']},{TOKENS['B']} \r{TOKENS['C']},fff0eee9ddd8ccc7\n")
    assert pdm.parse_tokens(str(tokens)) == [TOKENS["A"], TOKENS["B"], TOKENS["C"], "fff0eee9ddd8ccc7"]
    report = tmp_path / "report.json"
    assert pdm.main([*groups, "--expect-tokens", str(tokens), "--json", str(report), "--per-scenario", str(tmp_path / "rows.csv")]) == pdm.EXIT_COVERAGE
    out = capsys.readouterr().out
    assert "coverage: expected 4 token(s), found 3, missing 1, unexpected 0" in out
    assert f"{EXPECTED['score']:.4f}" in out  # the table is still printed
    coverage = json.loads(report.read_text())["coverage"]
    assert coverage["missing"] == ["fff0eee9ddd8ccc7"]
    assert len((tmp_path / "rows.csv").read_text().splitlines()) == 1 + 3
    tokens.write_text(",".join(TOKENS[k] for k in "ABC"))
    assert pdm.main([*groups, "--expect-tokens", str(tokens)]) == 0
