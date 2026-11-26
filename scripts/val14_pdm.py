#!/usr/bin/env python
"""val14 official-口径 PDM table over the output dirs (GROUPs) of several val14_run.sh runs.

The official table -- "E3 vegas 255, score 0.6561" in
artifacts/2026-11-21-NIGHT-CAMPAIGN-ACCEPTANCE.html section ⑤ -- is the `final_score` row the nuPlan
devkit's WeightedAverageMetricAggregator writes at the end of ONE run_simulation:
  <GROUP>/simulation/<challenge>/<ts>/aggregator_metric/*_weighted_average_metrics_*.csv
(lab42 source of the 255 row: artifacts/val14/full543-E3/vegas/simulation/
 closed_loop_reactive_agents_pufferdrive/2026.11.20.20.48.17/aggregator_metric/...csv, all 9 numbers
 of section ⑤ match that row at 4 decimals). This tool rebuilds the same table from the
per-scenario rows of ANY set of runs (the N shards of scripts/val14_shard.sh, re-runs, a mix). Nothing
is re-derived:

  * per-scenario score + sub-metrics: taken as written in the devkit's per-scenario rows. Row
    selection = `scenario_rows` in scripts/eval/render_obs_html.py:78-84 (same filter as
    scripts/eval/analyze_nuplan_cosim.py:280-284): scenario_type != "final_score" and
    scenario != scenario_type (those are the devkit's per-type / final summary rows).
  * across scenarios: the devkit's own arithmetic, mirrored below in `final_table` line for line
    from nuplan-devkit/nuplan/planning/metrics/aggregator/weighted_average_metric_aggregator.py
    (`_group_scenario_type_metric` :126-174, then `_group_final_score_metric` :176-222):
    every column = sum of its non-null per-scenario values / number of per-scenario rows. The
    denominator counts rows whose value is null too (so "denominator" and "non-null" are both
    printed).
  * `scenario_score_check` re-derives each per-scenario score with the devkit formula
    (`_compute_scenario_score` :99-124; weights and multiplicative metrics from the challenge
    yaml quoted at the constants) and compares it with the devkit's `score` column. It is a check on
    those cited constants only; the table always uses the devkit's own score column.

Duplicate tokens (one token with rows in more than one run: overlapping shards, a shard re-run
into the same GROUP, two runs handed in together) -- one scenario must count once, so:
  --dedup error  (default) refuse: exit 3, print the tokens and every file they are in.
  --dedup latest keep the row of the newest run (run timestamp, then GROUP argument order for
                 ties); for a shard re-run into the same GROUP.
  --dedup first  keep the row of the first GROUP argument (then oldest run).
  A kept-and-dropped pair whose metric values differ is reported as a conflict (token + max abs diff)
  under latest/first; identical duplicates are silent.

usage: python scripts/val14_pdm.py <GROUP> [<GROUP> ...] [--expect-tokens FILE] [--dedup error|latest|first]
                                      [--label TEXT] [--json FILE] [--per-scenario FILE.csv]
  <GROUP>  = val14_run.sh GROUP dirs, e.g. OUT/shard_0 OUT/shard_1 ... (not their parent OUT).
  --expect-tokens FILE  token list (commas/newlines); the table must cover exactly these tokens.
exit: 0 ok; 3 duplicate tokens under --dedup error, or runs of different checkpoints; 4 the token
  coverage differs from --expect-tokens (the table is still printed).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

# devkit aggregator CSVs under a GROUP dir = scripts/eval/render_obs_html.py:79
AGGREGATOR_GLOB = "simulation/*/20*/aggregator_metric/*_weighted_average_metrics_*.csv"
# the acceptance page table: score + its 8 sub-metrics, page order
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
# nuplan-devkit nuplan/planning/script/config/simulation/metric_aggregator/
# closed_loop_reactive_agents_weighted_average.yaml :7-11 (weights) and :14-18 (multiplicative)
SCENARIO_METRIC_WEIGHTS = {
    "ego_progress_along_expert_route": 5.0,
    "time_to_collision_within_bound": 5.0,
    "speed_limit_compliance": 4.0,
    "ego_is_comfortable": 2.0,
}
SCENARIO_DEFAULT_WEIGHT = 1.0  # same yaml :11
SCENARIO_MULTIPLE_METRICS = (
    "no_ego_at_fault_collisions",
    "drivable_area_compliance",
    "ego_is_making_progress",
    "driving_direction_compliance",
)
# weighted_average_metric_aggregator.py:105
SCENARIO_SCORE_EXCLUDED = ("log_name", "planner_name", "aggregator_type", "scenario_type", "num_scenarios", "score")

# columns this script adds to the devkit rows (where a row came from)
PROVENANCE_COLUMNS = ("scenario", "arg_i", "run_ts", "row_i", "group", "csv")

EXIT_INCONSISTENT = 3
EXIT_COVERAGE = 4


class PdmError(Exception):
    """Inconsistent inputs: the table must not be built from them."""


def scenario_score(row: Mapping[str, object]) -> float:
    """Mirror of the devkit's per-scenario score, weighted_average_metric_aggregator.py:99-124.

    Columns are visited in the devkit's order (its sorted metric names, :233), every non-null
    metric column of the row takes part: multiplicative ones in the product, the rest in the
    weighted average with their weight (default 1.0).
    """
    metric_scores = 0.0  # :107
    sum_weights = 0.0  # :108
    multiple_factor = 1.0  # :109
    for key in sorted(k for k in row.keys() if k not in SCENARIO_SCORE_EXCLUDED and k not in PROVENANCE_COLUMNS):
        value = row[key]
        if pd.isna(value):
            continue  # :112-113
        value = float(value)
        if key in SCENARIO_MULTIPLE_METRICS:
            multiple_factor *= value  # :114-115
        else:
            weight = SCENARIO_METRIC_WEIGHTS.get(key, SCENARIO_DEFAULT_WEIGHT)  # :117, :94-95
            sum_weights += weight  # :120
            metric_scores += weight * value  # :121
    weighted_average_score = metric_scores / sum_weights if sum_weights else 0.0  # :122
    return multiple_factor * weighted_average_score  # :123


def final_table(rows: pd.DataFrame) -> dict[str, float | None]:
    """Cross-scenario numbers = the devkit's, weighted_average_metric_aggregator.py:126-222.

    `rows` = one row per scenario. Per scenario type: the sum of its non-null values (:162-165),
    score divided by the type's row count (:169). Over the types: score * row count (:208-211),
    every column summed and divided by the total number of rows (:193, :219). A column that is
    null in every row stays None (:215-216).
    """
    total_scenarios = len(rows)  # :193 (sum of the per-type counts of :160)
    table: dict[str, float | None] = {}
    for column in TABLE_COLUMNS:
        per_type = []
        for _, block in rows.groupby("scenario_type", sort=False):  # first-appearance order, :139-143
            raw = list(block[column])
            available = [float(v) for v in raw if not pd.isna(v)]  # :162-164
            value = float(np.sum(np.asarray(available, dtype=np.float64))) if available else None  # :165
            if column == "score" and value is not None:
                value = value / len(raw) * len(raw)  # :169 then :211
            per_type.append(value)
        kept = [v for v in per_type if v is not None]  # :210/:213
        table[column] = None if not kept else float(np.sum(np.asarray(kept, dtype=np.float64))) / total_scenarios  # :215-219
    return table


def find_runs(group_dirs: list[str]) -> list[dict]:
    """Every devkit aggregator CSV under each GROUP dir, in GROUP argument order then run timestamp."""
    runs = []
    for arg_index, group in enumerate(group_dirs):
        if not Path(group).is_dir():
            raise PdmError(f"not a directory: {group}")
        csvs = sorted(Path(group).glob(AGGREGATOR_GLOB), key=lambda p: (p.parent.parent.name, p.name))
        if not csvs:
            raise PdmError(f"no aggregator CSV under {group} (pass the val14_run.sh GROUP dirs, e.g. OUT/shard_0, not OUT)")
        for csv in csvs:
            runs.append({"group": group, "arg": arg_index, "csv": str(csv), "run": csv.parent.parent.name})
    return runs


def run_provenance(csv: Path) -> dict:
    """Challenge + checkpoint of the run_simulation process that wrote `csv` (its hydra dump)."""
    checkpoint = None
    config = csv.parents[1] / "code" / "hydra" / "config.yaml"
    if config.is_file():
        for line in config.read_text().splitlines():
            match = re.match(r"\s+checkpoint_path:\s*(\S+)\s*$", line)
            if match:
                checkpoint = match.group(1)
                break
    return {"run": csv.parents[1].name, "challenge": csv.parents[2].name, "checkpoint": checkpoint}


def load_rows(runs: list[dict]) -> pd.DataFrame:
    frames = []
    for run in runs:
        agg = pd.read_csv(run["csv"])
        # scripts/eval/render_obs_html.py:81
        frame = agg[(agg["scenario_type"] != "final_score") & (agg["scenario"] != agg["scenario_type"])].copy()
        frame["scenario"] = frame["scenario"].astype(str)
        frame["arg_i"], frame["run_ts"], frame["row_i"] = run["arg"], run["run"], frame.index
        frame["group"], frame["csv"] = run["group"], run["csv"]
        frames.append(frame)
    if not frames:
        raise PdmError("no per-scenario rows")
    return pd.concat(frames, ignore_index=True)


def parse_tokens(path: str) -> list[str]:
    """Tokens of a val14 token file: commas and/or newlines, surrounding blanks dropped."""
    return [t for t in re.split(r"[,\s]+", Path(path).read_text().strip()) if t]


def dedup(rows: pd.DataFrame, policy: str) -> tuple[pd.DataFrame, dict]:
    """One row per scenario token; see the module docstring for the three policies."""
    counts = rows["scenario"].value_counts()
    duplicates = sorted(counts[counts > 1].index)
    info = {"policy": policy, "duplicate_tokens": duplicates, "dropped": int(len(rows) - len(counts)), "conflicts": {}}
    if not duplicates:
        return rows, info
    if policy == "error":
        lines = ""
        for token in duplicates:
            hits = rows[rows["scenario"] == token]
            lines += "\n  " + token + ": " + "; ".join(f"{g} (run {t})" for g, t in zip(hits["group"], hits["run_ts"]))
        raise PdmError(
            f"{len(duplicates)} token(s) have rows in more than one run:{lines}"
            "\npick --dedup latest|first if that is intended"
        )
    order = ["run_ts", "arg_i", "row_i"] if policy == "latest" else ["arg_i", "run_ts", "row_i"]
    ordered = rows.sort_values(order, kind="stable")
    for token in duplicates:
        occurrences = ordered[ordered["scenario"] == token][list(TABLE_COLUMNS)]
        worst = 0.0
        for column in TABLE_COLUMNS:
            values = occurrences[column]
            if values.isna().any() and values.notna().any():  # one run has the metric, another lacks it
                worst = None
                break
            if values.notna().all():
                worst = max(worst, float(values.max() - values.min()))
        if worst is None or worst > 0.0:
            info["conflicts"][token] = worst
    kept = ordered.drop_duplicates("scenario", keep="last" if policy == "latest" else "first")
    return kept.sort_values("scenario", kind="stable").reset_index(drop=True), info


def build(group_dirs: list[str], dedup_policy: str = "error") -> tuple[dict, pd.DataFrame, dict]:
    """-> (table with numerators, kept per-scenario rows, provenance/dedup info)."""
    runs = find_runs(group_dirs)
    sources = [dict(run_provenance(Path(run["csv"])), csv=run["csv"], group=run["group"]) for run in runs]
    checkpoints = sorted({s["checkpoint"] for s in sources if s["checkpoint"]})
    if len(checkpoints) > 1:
        raise PdmError(f"the runs come from different checkpoints, one table would be meaningless: {checkpoints}")
    rows, info = dedup(load_rows(runs), dedup_policy)
    info["scenario_score_check_max_abs_diff"] = max(
        abs(scenario_score(row) - float(row["score"])) for _, row in rows.iterrows()
    )
    table = final_table(rows)
    out = {}
    for column in TABLE_COLUMNS:
        values = [float(v) for v in rows[column] if not pd.isna(v)]
        out[column] = {
            "value": table[column],
            "numerator": float(np.sum(np.asarray(values, dtype=np.float64))) if values else None,
            "denominator": len(rows),
            "non_null": len(values),
        }
    info["sources"] = sources
    return out, rows, info


def format_report(table: dict, rows: pd.DataFrame, info: dict, coverage: dict | None, label: str) -> list[str]:
    check = info["scenario_score_check_max_abs_diff"]
    groups = sorted({s["group"] for s in info["sources"]})
    checkpoints = sorted({s["checkpoint"] or "unknown" for s in info["sources"]})
    challenges = sorted({s["challenge"] for s in info["sources"]})
    lines = [
        f"[val14_pdm] label={label} ckpt={' | '.join(checkpoints)} challenge={' | '.join(challenges)}",
        f"[val14_pdm] {len(rows)} scenario row(s) from {len(info['sources'])} aggregator CSV(s) in {len(groups)} GROUP dir(s)",
        f"[val14_pdm] duplicate tokens: {len(info['duplicate_tokens'])} (dropped rows {info['dropped']}, policy={info['policy']}, "
        f"conflicting values {len(info['conflicts'])})",
        f"[val14_pdm] scenario-score check: cited devkit formula vs devkit `score` column, max |diff| = {check:.3g}",
    ]
    if check > 1e-9:
        lines.append("[val14_pdm] WARNING: that check FAILED -- the devkit formula cited in this file no longer reproduces the devkit's score column")

    if coverage is not None:
        lines.append(
            f"[val14_pdm] coverage: expected {coverage['expected']} token(s), found {coverage['found']}, "
            f"missing {len(coverage['missing'])}, unexpected {len(coverage['unexpected'])}"
        )
    width = max(len(c) for c in TABLE_COLUMNS)
    lines.append(f"{'metric'.ljust(width)}  {'value':>8}  {'numerator':>18}  {'denominator':>10}  non-null")
    for column in TABLE_COLUMNS:
        cell = table[column]
        if cell["value"] is None:
            value, numerator = "n/a", "0 (null everywhere)"
        else:
            value, numerator = f"{cell['value']:.4f}", f"{cell['numerator']:.12g}"
        lines.append(
            f"{column.ljust(width)}  {value:>8}  {numerator:>18}  {cell['denominator']:>10}  {cell['non_null']}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("usage:", 1)[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", help="val14_run.sh GROUP dir(s), e.g. OUT/shard_0 OUT/shard_1")
    parser.add_argument("--expect-tokens", help="token file the table must cover exactly")
    parser.add_argument("--dedup", choices=("error", "latest", "first"), default="error")
    parser.add_argument("--label", default="")
    parser.add_argument("--json", help="write everything printed here as JSON to this file")
    parser.add_argument("--per-scenario", help="write the kept per-scenario rows to this CSV")
    args = parser.parse_args(argv)
    try:
        table, rows, info = build(args.groups, args.dedup)
    except PdmError as error:
        print(f"[val14_pdm] ERROR: {error}", file=sys.stderr)
        return EXIT_INCONSISTENT

    coverage = None
    if args.expect_tokens:
        expected = set(parse_tokens(args.expect_tokens))
        found = set(rows["scenario"])
        coverage = {
            "expected": len(expected),
            "found": len(found),
            "missing": sorted(expected - found),
            "unexpected": sorted(found - expected),
        }
    report = format_report(table, rows, info, coverage, args.label)
    print("\n".join(report))
    if info["conflicts"]:
        print("[val14_pdm] CONFLICT: dropped duplicates with different values:", file=sys.stderr)
        for token, diff in info["conflicts"].items():
            print(f"  {token}: {'null pattern differs' if diff is None else f'max |diff| {diff:.6g}'}", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "label": args.label,
                    "table": table,
                    "coverage": coverage,
                    "duplicates": info,
                },
                indent=2,
            )
            + "\n"
        )
    if args.per_scenario:
        rows[["scenario", "scenario_type", *TABLE_COLUMNS, "run_ts", "group"]].rename(
            columns={"run_ts": "run"}
        ).to_csv(args.per_scenario, index=False)
    if coverage and (coverage["missing"] or coverage["unexpected"]):
        return EXIT_COVERAGE
    return 0


if __name__ == "__main__":
    sys.exit(main())
