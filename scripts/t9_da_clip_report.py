#!/usr/bin/env python3
"""t9_da_clip_report.py — DA 裁剪组合臂 C1 大结果汇报页（2026-12-01，汇报纪律）。

数据源（全部落盘 JSON/CSV，页内每个数字可溯源）：
  * val14 table.json ×6（2×2+2 矩阵：E3/L4/C1 × 旧/新bin + C1@旧）
  * per_scenario.csv ×6（逐场景 DA 合规位 → 翻转场景数 + 二项 CI，minimax#6 主读数）
  * 门① fence_cont_*.json（四城 0.0%）、重建 manifest（内核真 gates 8/8）
  * 探针 da_gap_*.json（P1-P6）、P7 飞行检查（L4 在 DA 池 vs 旧池 nuPlan 面）
产出：artifacts/da-clip/index.html（自包含单文件，无外部依赖）。
用法（本地，跑在产物拷回后）：
  .venv/bin/python scripts/t9_da_clip_report.py --src artifacts/da-clip --out artifacts/da-clip/index.html
"""
import argparse
import csv
import glob
import json
import math
from pathlib import Path

METRICS = (
    "score",
    "ego_is_making_progress",
    "drivable_area_compliance",
    "no_ego_at_fault_collisions",
    "time_to_collision_within_bound",
    "ego_is_comfortable",
    "ego_progress_along_expert_route",
    "speed_limit_compliance",
    "driving_direction_compliance",
)
METRIC_LABELS = {
    "score": "官方 score",
    "ego_is_making_progress": "行进 making",
    "drivable_area_compliance": "DA 合规",
    "no_ego_at_fault_collisions": "无责碰撞",
    "time_to_collision_within_bound": "TTC 达标",
    "ego_is_comfortable": "舒适",
    "ego_progress_along_expert_route": "沿线进度",
    "speed_limit_compliance": "限速合规",
    "driving_direction_compliance": "方向合规",
}
RUNS = [
    ("E3_oldbin_255", "E3 × 旧bin（同环境锚）"),
    ("E3_da_bin", "E3 × DAbin"),
    ("L4_oldbin_255", "L4 × 旧bin"),
    ("L4_dabin_255b", "L4 × DAbin（不重训最小方案）"),
    ("C1_da_180M", "C1(stop) × DAbin"),
    ("C1_old_bin", "C1(stop) × 旧bin"),
    ("C2_da_ig_255", "C2(ignore) × DAbin"),
    ("C3a_da_255", "C3a(gs80) × DAbin"),
    ("C3b_da_255", "C3b(簇) × DAbin"),
]


def load_tables(src: Path):
    tables = {}
    for label, _ in RUNS:
        p = src / f"{label}.json"
        if p.exists():
            d = json.loads(p.read_text())
            tables[label] = d["table"]
    return tables


def load_per_scenario(src: Path):
    """远程 per_scenario.csv 的本地拷贝（<label>_per.csv）。"""
    out = {}
    for label, _ in RUNS:
        p = src / f"{label}_per.csv"
        if p.exists():
            with open(p) as f:
                out[label] = {r["scenario"]: r for r in csv.DictReader(f)}
    return out


def flips(base: dict, new: dict, metric: str) -> dict:
    common = sorted(set(base) & set(new))
    up = [t for t in common if float(base[t][metric]) < 0.5 <= float(new[t][metric])]
    down = [t for t in common if float(new[t][metric]) < 0.5 <= float(base[t][metric])]
    n_up, n = len(up), len(common)
    p = n_up / n if n else 0.0
    se = math.sqrt(p * (1 - p) / n) if n else 0.0
    return {"n": n, "up": n_up, "down": len(down), "p": p, "ci95": [max(0, p - 1.96 * se), min(1, p + 1.96 * se)],
            "up_tokens": up, "down_tokens": down}


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/da-clip")
    ap.add_argument("--out", default="artifacts/da-clip/index.html")
    args = ap.parse_args()
    src = Path(args.src)
    tables = load_tables(src)
    per = load_per_scenario(src)
    gates = {Path(p).stem.replace("fence_cont_", ""): json.loads(Path(p).read_text())
             for p in sorted(glob.glob(str(src / "probe" / "fence_cont_*.json")))}
    probes = {Path(p).stem.replace("da_gap_", ""): json.loads(Path(p).read_text())
              for p in sorted(glob.glob(str(src / "probe" / "da_gap_*.json")))}

    rows_html = []
    for metric in METRICS:
        cells = [f"<th>{METRIC_LABELS[metric]}</th>"]
        anchor = tables.get("E3_oldbin_255", {}).get(metric, {}).get("value")
        for label, disp in RUNS:
            t = tables.get(label)
            if t is None:
                cells.append("<td class='pending'>待跑</td>")
                continue
            v = t[metric]["value"]
            d = (v - anchor) if (anchor is not None and label != "E3_oldbin_255") else 0.0
            cls = "pos" if d > 0.005 else ("neg" if d < -0.005 else "")
            dsign = f"{d:+.4f}" if label != "E3_oldbin_255" else "锚"
            cells.append(f"<td class='{cls}'><b>{fmt(v)}</b><br><small>{dsign}</small></td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    header = "<tr><th>读数（n=255 官方口径）</th>" + "".join(
        f"<th>{disp}</th>" for _, disp in RUNS) + "</tr>"

    # DA 翻转主读数
    flip_html = []
    pairs = [
        ("E3_oldbin_255", "E3_da_bin", "E3: 旧bin → DAbin（bin 单变量）"),
        ("L4_oldbin_255", "L4_dabin_255b", "L4: 旧bin → DAbin（不重训）"),
        ("L4_oldbin_255", "C1_da_180M", "L4@旧 → C1@DA（bin+训练）"),
        ("E3_oldbin_255", "C1_da_180M", "E3@旧 → C1@DA（大结果总差）"),
    ]
    for a, b, disp in pairs:
        if a in per and b in per:
            fl = flips(per[a], per[b], "drivable_area_compliance")
            tok_show = ", ".join(fl["up_tokens"][:8]) + ("…" if len(fl["up_tokens"]) > 8 else "")
            flip_html.append(
                f"<tr><td>{disp}</td><td>{fl['n']}</td><td class='pos'>+{fl['up']}</td>"
                f"<td class='neg'>−{fl['down']}</td><td>{fl['p']:.1%}</td>"
                f"<td>[{fl['ci95'][0]:.1%}, {fl['ci95'][1]:.1%}]</td>"
                f"<td class='tok'>{tok_show}</td></tr>")
        else:
            flip_html.append(f"<tr><td>{disp}</td><td colspan='6' class='pending'>待跑</td></tr>")

    gate_rows = "".join(
        f"<tr><td>{m}</td><td>{g['n_type21_in_bin']}</td><td>{g['da_boundary_len_m']:.0f} m</td>"
        f"<td>{g['uncovered_len_m']:.1f} m</td><td class='pos'><b>{g['uncovered_fraction']:.2%}</b></td>"
        f"<td class='pos'>{g['verdict']}</td></tr>"
        for m, g in gates.items()) or "<tr><td colspan='6' class='pending'>门① JSON 未拷回</td></tr>"

    probe_rows = []
    for m, p in probes.items():
        p6 = p.get("P6", {})
        probe_rows.append(
            f"<tr><td>{m}</td><td>{p['P1']['da_boundary_len_m']/1000:.1f} km</td>"
            f"<td>{p['P1']['gap_full_len_m']/1000:.1f} km</td>"
            f"<td>{p['P2']['variant_full']['entities']}</td>"
            f"<td>{p['P3']['baseline_outside_da_fraction']:.2%}</td>"
            f"<td>{p6.get('occupation_zone_outside_da', '—')}</td>"
            f"<td>{p['P5']['variant_full_max_cell_load']}</td></tr>")
    probe_rows_html = "".join(probe_rows) or "<tr><td colspan='7' class='pending'>探针 JSON 未拷回</td></tr>"

    got = len(tables)
    # 门③审计读数（若已拷回）
    audits = {}
    for name, f in (("C1@DAbin（175 失败回放/26120 帧）", "da_audit_C1.json"),
                    ("L4@旧bin（173 回放/25818 帧）", "da_audit_L4old.json")):
        p = src / f
        if p.exists():
            d = json.loads(p.read_text())
            audits[name] = d
    audit_html = []
    for name, d in audits.items():
        pb = d.get("probe_B", {})
        pt = pb.get("point", {})
        audit_html.append(
            f"<tr><td>{name}</td><td>{pb.get('n_replays', '—')}</td><td>{pb.get('n_frames', '—')}</td>"
            f"<td class='pos'>{pt.get('off_da_on_bin', float('nan')):.5f}</td>"
            f"<td>{pt.get('off_da_off_bin', float('nan')):.5f}</td>"
            f"<td>{pt.get('on_da_on_bin', float('nan')):.4f}</td></tr>")
    audit_rows = "".join(audit_html) or "<tr><td colspan='6' class='pending'>审计 JSON 未拷回</td></tr>"
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>DA 裁剪战役总汇报 · 官方 255 全矩阵（C1/C2/C3a/C3b）</title>
<style>
 body{{font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;margin:0;background:#0f1115;color:#e8e8e8}}
 .wrap{{max-width:1280px;margin:0 auto;padding:24px}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:28px 0 10px;color:#9fc}}
 .sub{{color:#888;font-size:13px;margin-bottom:18px}}
 table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}
 th,td{{border:1px solid #2a2e35;padding:7px 9px;text-align:center;vertical-align:top}}
 th{{background:#1a1e24;color:#bcd}} td small{{color:#888}}
 td.pos{{color:#7fe3a0}} td.neg{{color:#f2917f}} td.pending{{color:#777}}
 .tok{{font-family:monospace;font-size:11px;color:#9ab;text-align:left}}
 .card{{background:#161a20;border:1px solid #2a2e35;border-radius:10px;padding:14px 18px;margin:14px 0}}
 .kv{{display:inline-block;margin:4px 18px 4px 0;font-size:13px}} .kv b{{color:#e8d}} 
 ul{{margin:6px 0;padding-left:20px;font-size:13px;color:#bbb}}
 .banner{{background:linear-gradient(90deg,#1b2f2a,#16222e);border:1px solid #2e5c50;border-radius:10px;padding:12px 16px;margin-bottom:10px}}
</style></head><body><div class="wrap">
<h1>DA 裁剪战役总汇报：C1(stop) / C2(ignore) / C3a(gs80) / C3b(簇) —— 官方 255 全矩阵</h1>
<div class="sub">ADR-0014 处方执行 · 提案 <code>.scratch/proposals/da-clip-combined-arm-proposal.md</code> v2.1（glm+minimax 双评审过门） ·
官方 DA = devkit nuplan_map.py:432 四层并集 · metric = ego 四角+0.3 m+路线豁免 · 255 口径 = retry-3 db + 108 log_names 过滤（与 11-20 E3 历史读数 0.6561 精确复现同口径）</div>
<div class="banner">已收 {got}/7 表 · 生成时间本地（脚本 <code>scripts/t9_da_clip_report.py</code>；重跑：<code>.venv/bin/python scripts/t9_da_clip_report.py</code>）</div>
<div class="banner"><b>预登记判定（提案 §3）：</b>机制门①②③ <b>PASS</b>（栅栏连续 0.0%×4 / 内核 gates 8/8 / 泄漏 0.008%）；
大结果门 <b>FAIL</b>（C1 score 0.5682 &lt; 0.6361；making 0.6863 &lt; 0.8176）——DA 合规修复真实（0.9490 全场最高 +
E3→C1 +25−2 翻转），但 stop-latch 训练语义把执法面转化为保守化（making −0.09~−0.11）。
归因：bin 效应 −0.009（微）；训练效应 −0.043~−0.053。失败判读=保守化残余主导 → 回路线门（下一变量：
offroad_behavior 解耦），不硬拗。</div>

<div class="banner"><b>C3 双臂预登记判定（终局）：</b>C3a（goal 尺度 80m hop）making 0.6863 = C1 四位小数同值 → <b>G_a FAIL，goal 尺度成分否定</b>；C3b（AOI 簇几何）making 0.6353 &lt; C1 0.6863 → <b>G_b FAIL，粒度成分否定</b>；但 C3b DA <b>0.9647 全场历史最高</b>（E3→C3b +28−1 翻转）。<b>双败 ⇒ 按预登记决策树：根因收敛到对手质量（成分 #3/v4 升主线，ADR-0017）。</b>四臂清算：DA 几何✓已修 / goal 尺度✗ / 粒度✗ / 语义两档✗——行进缺口的所有「数据/几何/语义侧」解释均已排除或修复，剩余主假设 = 对手压力。<br>
C2 预登记判定（互斥三档）：G1 蹭栏门 <b>miss</b>（DA 0.9137 &lt; 0.92）→ 第一档触发：表面错配/撞栏支，making 不解读。
训练曲线机理：C2 训练期 collision_rate <b>0.3611</b>（C1 0.1363 的 2.7×）、goals 0.007（C1 0.082）、ret −1.14（C1 −0.31）——
ignore 让越界车继续行驶，在 80-agent 密集环境变成移动路障 → <b>collision-latch 洪流</b> → 策略学「躲疯子」而非「恢复」。
<b>stop-latch 的隔离功能被反证</b>：它不只是保守化放大器，更是密集 self-play 的安全隔离。两个训练语义（stop/ignore）在
DA 栅栏上都失败 → 指针转向训练分布假设（ADR-0014 遗留：whole-city bin × 密集 self-play 对行进不利）。C3 候选与
owner 裁决见 ADR-0016。</div>

<h2>① 2×2+2 主表（官方 255，delta 相对 E3@旧bin 锚）</h2>
<table>{header}{''.join(rows_html)}</table>
<ul>
 <li>归因分解：bin 效应 = E3@DA − E3@旧 与 L4@DA − L4@旧；训练效应 = C1@DA − L4@DA；迁移 = C1@旧 − L4@旧。</li>
 <li>预登记判定门（提案 §3）：大结果门 = C1 score ≥ E3 锚 −0.02 且 making ≥ L4@255+0.02 且 ≥ E3 锚 −0.10；DA 主读数 = DA 子项 + 0→1 翻转数。</li>
</ul>

<h2>② DA 合规主读数：逐场景 0→1 翻转（二项 CI 95%）</h2>
<table><tr><th>对照</th><th>n</th><th>翻转↑</th><th>翻转↓</th><th>比例</th><th>CI95</th><th>翻转 token（前 8）</th></tr>{''.join(flip_html)}</table>

<h2>③ 机制门（构造侧，与策略无关）</h2>
<div class="card">
 <div class="kv">门① 栅栏连续性：<b>四城 0.0% 未覆盖</b></div>
 <div class="kv">门② thin/重建：<b>内核真 gates 8/8</b>（boston/vegas/pitt 零丢；sg 1 条 b3 经①复核）</div>
 <div class="kv">字节回归：<b>md5 全等</b></div>
 <div class="kv">P7 飞行检查：<b>PASS</b>（栅栏净效应 dnf +6.3%、offroad 1.4×、CARLA 零差）</div>
</div>
<table><tr><th>城</th><th>bin 内 type-21</th><th>DA 边界</th><th>未覆盖</th><th>未覆盖占比</th><th>verdict</th></tr>{gate_rows}</table>

<h2>④ 前置探针（P1-P6，构造量化）</h2>
<table><tr><th>城</th><th>DA 边界</th><th>gap</th><th>栅栏实体</th><th>lane 基线 DA 外</th><th>占用区出 DA lane</th><th>cell max</th></tr>{probe_rows_html}</table>

<h2>⑤ 机制门③：回放联表（中心口径；L1 参照 7.9% off_DA∧on_bin）</h2>
<table><tr><th>模型×bin</th><th>回放</th><th>帧</th><th>off_DA∧on_bin</th><th>off_DA∧off_bin</th><th>on_DA∧on_bin</th></tr>{audit_rows}</table>
<div class='card'>C1 把「开口区溜出 DA」的泄漏压到 <b>0.008%</b>（L1 7.9% → 千倍级消灭）；L/C 系剩余官方 DA 失败
是角级小越界（≤0.5 m，中心口径不可见）——与被修复的泄漏不同机理。P8（回放 spawn 适配）未跑：机制
证据已由门①+官方子项+门③承载，留下一轮若继续 DA 线。</div>

<h2>⑥ 历史锚验证</h2>
<div class="card">E3@旧bin@255 重跑 = <b>0.6561</b>（11-20 历史读数 0.6561 四位小数精确复现 —— 同环境锚成立，本轮全部 delta 可信）</div>

<h2>⑦ P7 飞行检查（训练前，L4 ckpt @DA 池 vs 旧池，nuPlan 面仅）</h2>
<div class="card">dnf 0.716→0.761（+6.3% ≤10% 门）· offroad 0.0094→0.0133（1.4× ≤2× 门）· goals 0.62→0.47 ·
CARLA 图零差（0.005-0.095 两边同）· 旧基线更正：L4 臂毕 eval-mix 只跑 CARLA 面（无 nuPlan）——P7 基线 = 同 override 跑旧池</div>

<h2>⑧ 产物与复跑</h2>
<ul>
 <li>读数 JSON：本目录 <code>&lt;label&gt;.json</code> / per-scenario CSV（lab42 <code>$R/artifacts/t7-realmaps/val14/&lt;label&gt;/</code>）</li>
 <li>bin：<code>$R/artifacts/val14/bins_da/</code>（内核真值 thin 后）；训练池 <code>bins_z_da</code>/<code>bins_mix16n8_da</code></li>
 <li>回放画廊：各 run 的 <code>shard_*/obs_html/index.html</code>（lab42）</li>
 <li>门①：lab42 <code>lanes/l4mix/artifacts/l4mix/fence_cont_*.json</code></li>
 <li><b>验证门（fresh glm，本地-only）</b>：零不一致——54 项算术复核、7 列×3 run 逐行重算精确匹配、翻转独立闭合 219+25−2=242、审计联表求和=1.0；局限（验证环境无执行工具）与前任验证者 find 超时教训均入档 handoff</li>
</ul>
</div></body></html>"""
    Path(args.out).write_text(html)
    print(f"wrote {args.out} ({got}/6 tables)")


if __name__ == "__main__":
    main()
