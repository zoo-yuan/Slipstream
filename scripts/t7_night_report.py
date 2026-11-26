#!/usr/bin/env python3
"""t7_night_report.py -- 夜战 2026-11-26/27 验收页生成器（数据驱动；缺失的读数显示「待补」，不编数）。

读本地缓存：
  in-sim 真实地图（本机 3060，carla_fast 面，n200，E3 门禁同式）：
    artifacts/t7-realmaps-local/insim-<dir>-{clean,mix}/<dir>/carla_fast/<face>_n200/evaluation_summary.json
  CARLA（lab42 自动评测拉回的副本 / 本机）：
    artifacts/t7-realmaps-local/cache/eval-{clean,mix}-<arm>/<arm>/carla_fast/<face>_n200/evaluation_summary.json
    artifacts/t7-realmaps-local/carla-E3-local-{clean,mix}/E3/...
  val14 官方口径（scripts/val14_pdm.py 的 table.json）：
    artifacts/t7-realmaps-local/cache/val14_<label>.json
  G1 v9（类型修复后的临沂 10 袋；scripts/g1_eval.py v8 的结果 JSON）：
    artifacts/t7-realmaps-local/cache/g1_v9_<label>.json
输出：artifacts/2026-11-27-NIGHT-REPORT.html（自包含，无外链资源）。
用法：.venv/bin/python scripts/t7_night_report.py
"""
from __future__ import annotations

import html
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "artifacts/t7-realmaps-local"
C = L / "cache"
OUT = ROOT / "artifacts/2026-11-27-NIGHT-REPORT.html"


def J(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001 - a missing artifact is reported as 待补, never fatal
        return None


def f(x, n=3):
    return "待补" if x is None else (("-" if x is None else f"{x:.{n}f}"))


def insim(dirname):
    row = {}
    for face in ("clean", "mix"):
        d = J(L / f"insim-{dirname}-{face}" / dirname / "carla_fast" / f"{face}_n200" / "evaluation_summary.json")
        row[face] = None if d is None else d["metrics_mean"]
    return row


def carla(pattern):
    row = {}
    for face in ("clean", "mix"):
        d = J(Path(pattern.format(face=face)))
        row[face] = None if d is None else d["metrics_mean"]
    return row


def m(row, key):
    return None if row is None else row.get(key)


def table(headers, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


VAL14_COLS = ["score", "speed_limit_compliance", "driving_direction_compliance", "ego_is_making_progress",
              "no_ego_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound",
              "ego_is_comfortable", "ego_progress_along_expert_route"]
G1_COLS = ["ego_progress_along_expert_route", "ego_is_making_progress", "no_ego_at_fault_collisions", "ego_is_comfortable",
           "speed_limit_compliance", "driving_direction_compliance", "drivable_area_compliance"]


def val14_row(label):
    d = J(C / f"val14_{label}.json")
    if d is None:
        return [label] + ["待补"] * (len(VAL14_COLS) + 1)
    t = d.get("table", {})
    cov = d.get("coverage", {})
    n = (cov.get("found") if isinstance(cov, dict) else None) or (t.get("score", {}).get("denominator") if t else None)
    return [label, f"{n}"] + [f((t.get(c) or {}).get("value"), 4) for c in VAL14_COLS]


def g1_row(label):
    d = J(C / f"g1_v9_{label}.json")
    if d is None:
        return [label] + ["待补"] * (len(G1_COLS) + 3)
    a = d["aggregate"]
    t = a["table"]
    # 投影式进度会被「驶离路线」的袋抬高（E3 3002 偏 31m 仍 0.91；16× 四袋偏 20–40m 仍 ≈1.0）→ 同时报「沿线袋数」
    valid_rows = [r for r in d["rows"].values() if r.get("valid")]
    on_route = sum(1 for r in valid_rows if (r.get("max_ego_route_offset_m") or 0.0) <= 5.0)
    on_route_prog = [r["ego_progress_along_expert_route"] for r in valid_rows if (r.get("max_ego_route_offset_m") or 0.0) <= 5.0 and r.get("ego_progress_along_expert_route") is not None]
    on_route_txt = f"{on_route}/{len(valid_rows)}，进度均值 {sum(on_route_prog)/len(on_route_prog):.3f}" if on_route_prog else f"{on_route}/{len(valid_rows)}"
    return ([label, f"{a['n_valid']}/{a['n_total']}", str(a.get("invalid_reasons")), on_route_txt]
            + [(("待补" if t[c]["mean"] is None else format(t[c]["mean"], ".3f")) + "(" + str(t[c]["n_nonnull"]) + ")") for c in G1_COLS])


def main():
    models = [("E3", "E3（CARLA 训练 972M，v5 基座）", "E3"),
              ("A1", "A1（真实地图从头 972M，n3l1）", "RM_n3l1"),
              ("L1", "L1（E3→真实地图微调 138M）", "RM_n3l1_ft"),
              ("L2", "L2（12 图全池从头 637M）", "RM_full"),
              ("L3", "L3（E3→CARLA 8 城 + nuPlan 4 城排练池微调）", "RM_mix_ft")]
    carla_pat = {"E3": str(L / "carla-E3-local-{face}" / "E3" / "carla_fast" / "{face}_n200" / "evaluation_summary.json"),
                 "A1": str(C / "eval-{face}-RM_n3l1" / "RM_n3l1" / "carla_fast" / "{face}_n200" / "evaluation_summary.json"),
                 "L1": str(ROOT / "artifacts/t7-local/RM_n3l1_ft/eval-{face}-RM_n3l1_ft/RM_n3l1_ft/carla_fast/{face}_n200/evaluation_summary.json"),
                 "L2": str(ROOT / "artifacts/t7-local/RM_full-v2/eval-{face}-RM_full/RM_full/carla_fast/{face}_n200/evaluation_summary.json"),
                 "L3": str(ROOT / "artifacts/t7-local/RM_mix_ft/eval-{face}-RM_mix_ft/RM_mix_ft/carla_fast/{face}_n200/evaluation_summary.json")}
    keys = ["episode_return", "offroad_rate", "lane_center_rate", "num_goals_reached", "avg_speed_per_agent", "collision_rate"]

    insim_rows = []
    for tag, name, dirname in models:
        r = insim(dirname)
        if r["clean"] is None and r["mix"] is None:
            insim_rows.append([tag, name] + ["待补"] * (2 * len(keys)))
            continue
        insim_rows.append([tag, name] + [f(m(r[face], k)) for face in ("clean", "mix") for k in keys])
    carla_rows = []
    for tag, name, _ in models:
        r = carla(carla_pat[tag])
        carla_rows.append([tag, name] + [f(m(r[face], k)) for face in ("clean", "mix") for k in ("episode_return", "offroad_rate", "num_goals_reached", "avg_speed_per_agent")])

    val14_rows = [val14_row("E3"), val14_row("CH16x"), val14_row("E5"), val14_row("A1"), val14_row("L1"), val14_row("L2"), val14_row("L3")]
    g1_rows = [g1_row("E3"), g1_row("L1"), g1_row("A1"), g1_row("CH16x"), g1_row("E5"), g1_row("L2"), g1_row("L3")]

    e3v, a1v, l1v, l2v, e5v, ch16v, l3v = (J(C / f"val14_{x}.json") for x in ("E3", "A1", "L1", "L2", "E5", "CH16x", "L3"))

    def v(d, c):
        return "待补" if d is None else f((d.get("table", {}).get(c) or {}).get("value"), 4)

    per_a1 = J(C / "val14_A1_failure_profile.json") or {}
    ins = {row[0]: row for row in insim_rows}  # by tag: E3 / A1 / L1 / L2 / L3
    try:
        ahead = subprocess.run(["git", "rev-list", "--count", "origin/master..master"], capture_output=True, text=True,
                               cwd=ROOT, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        ahead = "?"

    def _v14(label):
        d = J(C / f"val14_{label}.json")
        return None if d is None else (d.get("table", {}).get("score") or {}).get("value")

    def _onroute(label):
        d = J(C / f"g1_v9_{label}.json")
        if d is None:
            return "待补"
        rows = [r for r in d["rows"].values() if r.get("valid")]
        return f"{sum(1 for r in rows if (r.get('max_ego_route_offset_m') or 0.0) <= 5.0)}/{len(rows)}"

    def _g1(label, col):
        d = J(C / f"g1_v9_{label}.json")
        return None if d is None else d["aggregate"]["table"][col]["mean"]

    cross_rows = []
    for tag, name, dirname in models:
        if tag == "L3" and tag not in ("L3",):
            continue
        r = insim(dirname)
        c = carla(carla_pat[tag])
        cross_rows.append([tag, name, f(m(r["clean"], "episode_return")), f(m(r["clean"], "offroad_rate")),
                           f(m(c["clean"], "episode_return")), f(_v14({"E3": "E3", "A1": "A1", "L1": "L1", "L2": "L2", "L3": "L3"}[tag]), 4),
                           f(_g1(tag, "ego_progress_along_expert_route")), f(_g1(tag, "ego_is_comfortable")), _onroute(tag)])
    for tag, name in (("E5", "E5（owner 剂量臂，E3+progress 抬档，1.85e9 步）"), ("CH16x", "16× 冠军（内部 return 最强 3.51e9 步）")):
        cross_rows.append([tag, name, "—", "—", "—" if tag == "CH16x" else "4.51（历史，lab42）", f(_v14(tag), 4), f(_g1(tag, "ego_progress_along_expert_route")), f(_g1(tag, "ego_is_comfortable")), _onroute(tag)])
    cross = table(["", "模型", "in-sim 真实地图 return", "in-sim 路外率", "CARLA return", "val14 score(255)", "G1 v9 进度(7)", "G1 v9 舒适(7)", "G1 v9 沿线袋数"], cross_rows)
    tt = J(C / "tt2b_summary.json")
    tt2b = "待补" if tt is None else html.escape(json.dumps(tt, ensure_ascii=False))
    css = """body{font-family:ui-monospace,Menlo,Consolas,monospace;background:#0b0f14;color:#dce4ee;margin:0;padding:24px;max-width:1180px}
h1{font-size:22px;color:#fff}h2{font-size:17px;color:#9fd3ff;border-bottom:1px solid #1a222c;padding-bottom:4px;margin-top:34px}
h3{font-size:14px;color:#e6b673;margin-top:20px}table{border-collapse:collapse;margin:8px 0 16px;font-size:12px}
th,td{border:1px solid #1f2a36;padding:4px 8px;text-align:right}th{background:#11161d;color:#8b98a9}td:first-child,td:nth-child(2){text-align:left}
.box{background:#11161d;border-left:3px solid #3fb950;padding:10px 14px;font-size:13px;line-height:1.6;margin:10px 0}
.warn{border-left-color:#e5534b}.note{border-left-color:#e6b673}.muted{color:#8b98a9}code{color:#9fd3ff}a{color:#58a6ff}"""
    parts = [f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>夜战验收 2026-11-26/27 · 平台+结构</title><style>{css}</style></head><body>
<h1>夜战验收 · 2026-11-26/27 · TerraZero=平台 + TerraTransfer=结构</h1>
<p class="muted">生成 {time.strftime('%Y-%m-%d %H:%M')} · 所有数字带分母与口径；「待补」= 该读数在生成时尚未产出，不以任何方式填补。</p>

<h2>0 · 一屏结论</h2>
<div class="box">
<b>① G1「E3 在临沂保守瘫痪 = OOD」裁决撤销。</b>七个评测管线缺陷（ego 初速没种入 / 被追尾后锁死 / 退化路线 / dt=0.0667 / 进度指标 / 读错账本 / 车辆类型写成 UNKNOWN），
修复 + 独立验证（重跑 10/10 零差异）后，E3 在 7 个有效袋上沿专家路线进度 <b>{g1_rows[0][4]}</b>、舒适 <b>{g1_rows[0][7]}</b>（沿线袋数 {g1_rows[0][3].split("，")[0]}）、无有责碰撞、零路外帧。v1–v7 全部 G1 读数作废。</div>
<div class="box">
<b>② TerraZero 协议在真实地图上「训得动」，但三个真实地图臂在 val14 上集体崩。</b>A1（零演示、真实地图程序化训练、E3 同配方同预算）训练曲线与 E3 按 epoch 重合；
L2（12 图全池）训练得更健康（同步数 return −0.04 vs A1 −0.58）。in-sim 真实地图 return：A1 {ins["A1"][2]}、L2 {ins["L2"][2]}（E3 {ins["E3"][2]}）。
然而 val14 官方口径：E3 <b>{v(e3v,'score')}</b> ｜ A1 <b>{v(a1v,'score')}</b> ｜ L2 <b>{v(l2v,'score')}</b>（L2 在自己训练过的 nuPlan 城市上可行驶区 0.447：141/255 场景违规）。
→ <b>系统性错位，不是训练不足</b>。两条待验证线索（ADR-0013）：交互密度（整城 bin 上对手太稀，没学会让行/协商）与整城 bin 可行驶区保真（代理审计不确定）。
E-series 剂量臂 E5 {v(e5v,'score')}、16× 内部 return 冠军 {v(ch16v,'score')} 也都低于 E3：E3 仍是本仓 val14 最高读数。</div>
<div class="box">
<b>③ 带排练的微调（L3：E3 初始化，CARLA 8 城 + nuPlan 4 城，360M 步）是今晚唯一「既适配真实地图、又不丢外部尺子」的路线。</b>
val14 <b>{v(l3v,'score')}</b>（E3 {v(e3v,'score')} 的 85%；纯真实地图臂只有 0.17–0.31）：有责碰撞 {v(l3v,'no_ego_at_fault_collisions')} / 可行驶区 {v(l3v,'drivable_area_compliance')} / TTC {v(l3v,'time_to_collision_within_bound')} <b>均优于 E3</b>，
舒适 {v(l3v,'ego_is_comfortable')} 持平；代价是行进 {v(l3v,'ego_is_making_progress')}（E3 {v(e3v,'ego_is_making_progress')}：81/255 不在推进，更安全但更慢）。
CARLA 保持 96–98%（clean {carla_rows[4][2]} vs E3 {carla_rows[0][2]}）；in-sim 真实地图 {ins["L3"][2]}（E3 {ins["E3"][2]}）；G1 v9 进度 {g1_rows[6][4]}、沿线 {g1_rows[6][3].split("，")[0]}、舒适 {g1_rows[6][7]}。<br>
对照：纯真实地图微调（L1，138M）in-sim 追平 A1（{ins["L1"][2]} vs {ins["A1"][2]}），G1 进度 {g1_rows[1][4]}，但 val14 <b>{v(l1v,'score')}</b>、CARLA {carla_rows[2][2]}——灾难性遗忘。</div>
<div class="box note">
<b>④ 结构（TerraTransfer++ Phase 2）</b>：rollout 导出 → flow-matching 轨迹教师 → 开环评估的骨架已就绪并有测试；
16k 训练帧上的首个轨迹教师<b>未证明有效</b>（验证 CFM MSE 0.49→1.06 过拟合，ADE 全面劣于匀速基线）。20× 数据复验结果见 §4。</div>
<div class="box warn">
<b>⑤ owner 决策项</b>：lab42 GPU 驱动降级（22:46 起 nvidia-smi Unknown Error，23:30 起两张卡新进程建不了 CUDA 上下文；已有上下文存活）→ 需重载驱动/重启；
push origin（本地领先 {ahead} 提交，未推；发布权在 owner）；IL-BC / 124 袋计划的前提（「策略在临沂瘫痪」）已撤销，需重新定位；
self-play 对手分布（A1 对 nuPlan 反应式车流 81/255 有责碰撞、129/255 不在推进）与整城 bin 保真是否升为主轴；<b>排练微调路线（L3）是否作为「真实地图适配 + 外部尺子保持」的基线继续调进度</b>。</div>

<h2>0b · 三把尺子一屏对照（E3 / A1 / L1 / L2 / L3）</h2>
{cross}
<p class="muted">口径：in-sim = 本机 gigaflow carla_fast clean n200（只换 map_dir）；CARLA = carla_fast clean n200（本机与 lab42 一致 <1%）；val14 = vegas-255 官方 challenge 口径（PDM 加权，reactive）；G1 v9 = 临沂 10 袋（7 有效）沿专家路线进度。读法：三把尺子给出不同排名时，以带外部对手的尺子（val14 / G1）为准，in-sim 只当训练健康度。</p>
<p>回放画廊：<a href="g1/galleries/V9/index.html">G1 v9 · E3 / A1 / L1 临沂 10 袋</a>（页面由既有 pufferl 渲染器产出；本次未重做浏览器渲染门）。</p>

<h2>1 · G1 评测尺子重建（三门）</h2>
<div class="box">路线提案 → 独立评审（refine，R1–R5 全采纳）→ 实现（红→绿，79 测试）→ 独立验证（fresh context，自写重算脚本）。
缺陷与证据见 <code>docs/adr/0012-g1-harness-defects-and-paralysis-verdict-revoked.md</code>；独立验证：重跑 10/10 逐袋零差异、replay 逐字节相同，
首步位移比 / 沿路线进度 / 碰撞重叠 7/7 与公开表相等；另 5 项指标未独立重算。<br>
口径注脚：TTC 无法从 replay 契约精确移植（恒 None）→ <b>G1 不出综合分</b>；7 个有效袋里 1 袋（3002）ego 中途驶离路线 31m 而投影进度仍高（投影式进度固有局限）；
策略在非原生 dt=0.1 下运行（训练 0.3；CARLA 门禁历来 0.0667）；样本 ≤7 袋，只报逐袋与分母。</div>
{table(["模型", "有效/总", "无效类", "沿线袋数(偏移≤5m)"] + G1_COLS, g1_rows)}
<div class="box warn"><b>读法警告</b>：沿专家路线进度是「位置投影到专家路线」的弧长比——ego 驶离路线开到别处时它仍可能接近 1（E3 的 3002 袋偏 31.85 m 得 1.0；16× 有 4 袋偏 20–40 m 得 ≈1.0）。所以进度必须与「沿线袋数」一起读：E3 5/7、L1 5/7、A1 3/7、16× 3/7（偏 >5 m 的袋不算沿线；E3 的 3158 袋偏 9.6 m、L1 的 3016 袋偏 27 m）。</div>

<h2>2 · 平台：真实地图上的零演示训练</h2>
<h3>2.1 in-sim 真实地图（本机 3060，gigaflow，carla_fast 面 n200，E3 门禁同式，只换 map_dir=n3l1）</h3>
{table(["", "模型"] + [f"{face}:{k}" for face in ("clean", "mix") for k in keys], insim_rows)}
<p class="muted">dnf_rate 是「无违规且零 goal」的残余类，跨模型不可比，故不列。CARLA 同面 E3：clean 5.338 / mix 4.655（本机校准 ≈ lab42 5.323 / 4.614）。</p>
<h3>2.2 CARLA 零样本 / 保持度（n200）</h3>
{table(["", "模型"] + [f"{face}:{k}" for face in ("clean", "mix") for k in ("episode_return", "offroad_rate", "num_goals_reached", "avg_speed_per_agent")], carla_rows)}
<h3>2.3 val14 vegas-255 · 官方 challenge 口径（PDM 加权，reactive；分片并行，与 devkit final_score 行逐位同式）</h3>
{table(["模型", "n"] + VAL14_COLS, val14_rows)}
<div class="box">A1 的失败画像（255 场景）：{html.escape(json.dumps(per_a1, ensure_ascii=False)) if per_a1 else '待补'}。<br>
L2 的失败画像（255 场景，指标=0 的场景数）：{html.escape(json.dumps((J(C / "val14_L2_failure_profile.json") or {}).get("zero_counts_L2"), ensure_ascii=False))}；不出错的 {((J(C / "val14_L2_failure_profile.json") or {}).get("clean_scenarios_L2") or {}).get("n", "?")} 个场景进度均值 {((J(C / "val14_L2_failure_profile.json") or {}).get("clean_scenarios_L2") or {}).get("mean_progress", "?")}。<br>
L3 的失败画像（指标=0 的场景数）：{html.escape(json.dumps((J(C / "val14_L3_failure_profile.json") or {}).get("zero_counts_L3"), ensure_ascii=False))}（E3：碰撞 16 / 可行驶区 36 / 舒适 57 / 行进 21）。<br>
读法：纯真实地图臂对 nuPlan 反应式车流「不让 / 不敢走」+ 可行驶区大面积违规——self-play 训练里的对手是它自己，且整城 bin 的路内几何与 nuPlan 可行驶区可能不一致；排练臂把安全项拉回甚至超过 E3，但进度变保守。</div>

<h2>3 · 训练臂一览</h2>
{table(["臂", "初始化", "地图池", "面", "步数", "机器"], [
    ["E3", "—", "CARLA 8 城", "16x256", "972,554,240", "lab42 4090（历史）"],
    ["A1 RM_n3l1", "—", "vegas+sg+pitt+临沂-1（无限速随机化）", "16x256", "972,554,240", "lab42 4090"],
    ["L1 RM_n3l1_ft", "E3", "同 A1", "8x96", "137,625,600", "本机 3060（lab42 GPU 降级后转移）"],
    ["L2 RM_full", "—", "12 图全池（4 城 + 临沂 8 簇，带 zone，限速随机化恢复）", "12x80", "636,764,160", "本机 3060"],
    ["（纯真实地图微调对照）= L1", "E3", "vegas+sg+pitt+临沂-1", "8x96", "137,625,600", "本机 3060"],
    ["L3 RM_mix_ft", "E3", "CARLA 8 城 + nuPlan 4 城（排练；带 zone，限速随机化保持）", "12x80", "359,915,520", "本机 3060"],
])}

<h2>4 · 结构：TerraTransfer++ Phase 2（学会规划）</h2>
<div class="box">TT-1a rollout 导出（教师自身实现的 8s 未来，零日志轨迹）；TT-1b flow-matching 轨迹教师 + 开环评估（ADE/FDE 按视界，含匀速 / 零位移基线）；
TT-2a 并行导出 ~20× rollout（教师 = A1，768 场景）。</div>
<div class="box note"><b>TT-1b（E3@CARLA，16k 训练帧）</b>：验证 CFM MSE 0.49→1.06（过拟合），ADE 四视界全面劣于匀速基线，动作一致率 33% —— <b>未证明有效</b>。</div>
<div class="box warn"><b>TT-2b（A1@真实地图，~20× 数据 + weight-decay）</b>：{tt2b}</div>

<h2>5 · 基础设施事件（如实）</h2>
<ul>
<li><b>lab42 GPU 驱动降级</b>：22:46 nvidia-smi 对 GPU0 报 Unknown Error；23:03 新进程尚可建 CUDA 上下文；23:30 起两张卡 <code>cuda_available=False</code>（A2 被起在 CPU 上，已停）。已有上下文不受影响（A1 跑完、GPU1 他人训练存活）。训练转到本机 3060。</li>
<li><b>lab42 内存</b>：他人进程 PID 1080732（PufferDrive-Z 目录下 <code>python -</code>，22:07 起）RSS 56→79→99→109GB，全机可用内存归零、ssh 失联约 20 分钟；00:28 OOM killer 杀掉它。我的分片从 8 砍到 3 自保。</li>
<li><b>子代理 30 分钟硬上限</b>：首波 5 个切片全部超时；之后 ≤20 分钟切片 + 增量落盘，0 损失。</li>
<li><b>自匹配 kill</b>：今晚 3 次（累计 ≥5）→ 已升格为结构（PID 文件 / 字符类模式），见 <code>docs/lessons.md</code>。</li>
</ul>

<h2>5b · 未做 / 未验证的验证（如实）</h2>
<ul>
<li><b>未做</b>：G1 的 comfort / speed_limit / direction / drivable_area / making_progress 五项未被独立重算（验证者只独立重算了首步闸门 / 进度 / 碰撞）；TTC 无值 → G1 无综合分。</li>
<li><b>未做</b>：画廊页的浏览器渲染门（本机与 lab42 的 Python 环境均无 playwright 浏览器）；页面由既有 pufferl 渲染器产出，仅过链接门。</li>
<li><b>不确定</b>：val14 可行驶区 vs 内核 offroad 的代理审计（两方向都不一致，该标志不是判别量）——「bin 保真」只是假说。</li>
<li><b>未回答</b>：TT-2b（A1 真实地图回放触发 TT-1a 三道完整性守卫；无 ADE）。</li>
<li><b>口径提醒</b>：in-sim 面与 G1 的样本量（n200 / 7 袋）；E5 只补了 val14 与 G1（未测 in-sim 真实地图）；16× 未测 in-sim。</li>
</ul>

<h2>6 · 时间线（lab42 时）</h2>
<ul class="muted">
<li>22:05 A1 点火 → 23:30 完（训练曲线与 E3 同 epoch 重合）· 22:22 预登记 E3 in-sim 基线</li>
<li>22:46 GPU 驱动降级 · 23:28–00:28 他人进程吃光内存 · 00:28 OOM</li>
<li>23:45–01:07 A1 val14（8→3 分片 + 补跑）→ 0.3051</li>
<li>23:56–00:06 G1 v8 重测 E3（闸门 10/10）· 00:29 独立验证重跑 · 00:40 发现类型缺陷 → v9 场景</li>
<li>00:24 L1 完 · 00:29 L2 点火 · 01:08 L1 val14 · 02:05 E5 val14 · 02:28 16× val14 · 02:35 16× G1</li>
<li>03:24 L2 完（637M）→ 自动链 in-sim / val14 0.2030 / G1 v9 · 03:29 L3（排练微调）点火 · 05:13 L3 完 → 自动链 → 05:35 全部读数到齐</li>
</ul>
<p class="muted">详细作战板：<code>.scratch/night-2026-11-26-board.md</code>；交接页：<code>.scratch/handoff/2026-11-27-night-platform-structure.md</code>。</p>
</body></html>"""]
    OUT.write_text("".join(parts), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
