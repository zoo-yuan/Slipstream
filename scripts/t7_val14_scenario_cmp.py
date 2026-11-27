#!/usr/bin/env python3
"""t7_val14_scenario_cmp.py — val14 官方口径分场景对照（STATE.md 代理项「E3 vs L3 的 val14 分场景对照：哪些场景 L3 不推进」）。

用法：
  python scripts/t7_val14_scenario_cmp.py --baseline E3=path/E3.scenarios.csv \
      L3=path/L3.per_scenario.csv E5=... [--out artifacts/t7-realmaps-local/val14_scn_cmp.md]

输入：label=csv 对。E3 可用 devkit 原始 scenarios.csv，其余用 val14_pdm per_scenario.csv——
两源列同构（scenario/score/8 指标/ego_progress_along_expert_route），merge 键 = scenario token。
产出（stdout + --out markdown）：
  1. 各模型总分与逐指标均值（coverage 核对 = 255）；
  2. 基线对照：score 降幅 TOP 与归因（哪些布尔指标 1→0）；
  3. 「卡住」清单（ego_is_making_progress=0 或 progress<0.5）：各模型卡住数、
     基线能推进而对照卡住的差集（= 纯丢行进，不是本来就难的场景）；
  4. 按 scenario_type 的丢分聚合（有该列的源）。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

METRICS = [
    "score",
    "ego_progress_along_expert_route",
    "ego_is_making_progress",
    "no_ego_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "speed_limit_compliance",
    "time_to_collision_within_bound",
    "ego_is_comfortable",
]
BOOLS = [m for m in METRICS if m != "score" and m != "ego_progress_along_expert_route"]


def load(path: Path) -> dict[str, dict]:
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            tok = r["scenario"]
            d = {}
            for m in METRICS:
                v = r.get(m, "")
                try:
                    d[m] = float(v)
                except (TypeError, ValueError):
                    d[m] = float("nan")
            if r.get("scenario_type"):
                d["scenario_type"] = r["scenario_type"]
            rows[tok] = d
    return rows


def fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="label=path/to/csv")
    ap.add_argument("--baseline", required=True, help="baseline label")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    models: dict[str, dict[str, dict]] = {}
    for p in args.pairs:
        label, path = p.split("=", 1)
        models[label] = load(Path(path))
    base = models[args.baseline]
    toks = sorted(base)
    out: list[str] = []

    def emit(s: str = "") -> None:
        out.append(s)
        print(s)

    emit(f"# val14 分场景对照（基线 = {args.baseline}，n = {len(toks)}）")
    emit("")
    emit("## 1. 总分与逐指标均值")
    hdr = ["metric"] + list(models)
    emit("| " + " | ".join(hdr) + " |")
    emit("|" + "---|" * len(hdr))
    for m in METRICS:
        row = [m]
        for lbl, mm in models.items():
            vals = [mm[t][m] for t in toks if t in mm]
            row.append(fmt(sum(vals) / len(vals)) if vals else "-")
        emit("| " + " | ".join(row) + " |")
    cover = {lbl: sum(1 for t in toks if t in mm) for lbl, mm in models.items()}
    emit(f"\ncoverage（基线 token 集内命中数）: {cover}")

    for lbl, mm in models.items():
        if lbl == args.baseline:
            continue
        emit(f"\n## 2. {lbl} vs {args.baseline}")
        deltas = {t: mm[t]["score"] - base[t]["score"] for t in toks if t in mm}
        lost = {t: d for t, d in deltas.items() if d <= -0.2}
        won = {t: d for t, d in deltas.items() if d >= 0.2}
        emit(f"score Δ ≤ -0.2: {len(lost)} 场景 | Δ ≥ +0.2: {len(won)} | Δ∈±0.2: {len(deltas)-len(lost)-len(won)}")

        # 归因：降幅 TOP15 场景上哪些布尔指标 1→0
        top = sorted(lost, key=lambda t: lost[t])[:15]
        if top:
            emit("\n降幅 TOP15 的指标翻转（1→0 计数，+progress 降幅均值）：")
            flips = {b: 0 for b in BOOLS}
            prog_drop = 0.0
            for t in top:
                for b in BOOLS:
                    if base[t][b] >= 0.5 and mm[t][b] < 0.5:
                        flips[b] += 1
                prog_drop += base[t]["ego_progress_along_expert_route"] - mm[t]["ego_progress_along_expert_route"]
            for b, c in flips.items():
                if c:
                    emit(f"  - {b}: {c}/{len(top)}")
            emit(f"  - ego_progress_along_expert_route 降幅均值: {prog_drop/len(top):.3f}")

        # 卡住清单
        stuck = lambda d: d["ego_is_making_progress"] < 0.5 or d["ego_progress_along_expert_route"] < 0.5
        s_lbl = [t for t in toks if t in mm and stuck(mm[t])]
        s_base = [t for t in toks if stuck(base[t])]
        regressed = [t for t in s_lbl if base[t]["ego_is_making_progress"] >= 0.5 and base[t]["ego_progress_along_expert_route"] >= 0.5]
        emit(f"\n卡住（making_progress=0 或 progress<0.5）: {lbl} {len(s_lbl)} vs 基线 {len(s_base)}；"
             f"基线能推进而 {lbl} 卡住 = {len(regressed)}（纯丢行进，非本难场景）")
        if regressed:
            for t in sorted(regressed, key=lambda t: mm[t]['score'])[:12]:
                extra = f" type={mm[t]['scenario_type']}" if "scenario_type" in mm[t] else ""
                emit(f"  - {t} score={fmt(mm[t]['score'])} (base {fmt(base[t]['score'])}) prog={fmt(mm[t]['ego_progress_along_expert_route'])}{extra}")

        # scenario_type 聚合
        if any("scenario_type" in mm[t] for t in toks[:1] if t in mm):
            bytype: dict[str, list[float]] = {}
            for t, d in deltas.items():
                ty = mm[t].get("scenario_type", "?")
                bytype.setdefault(ty, []).append(d)
            worst = sorted(bytype.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:6]
            emit("\n按 scenario_type 的 score Δ 均值（最差 6 类）：")
            for ty, ds in worst:
                emit(f"  - {ty}: {sum(ds)/len(ds):+.3f} (n={len(ds)})")

    if args.out:
        Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
        print(f"\n[written] {args.out}")


if __name__ == "__main__":
    main()
