#!/usr/bin/env python3
"""t7_artifacts_index.py — artifacts/ 实验导航入口页生成器（owner 2026-11-30 指令）。

痛点：实验 HTML 散落在 artifacts/ 各处，每次要挨个找。本脚本扫全部「入口页」生成分组
导航页 artifacts/index.html：顶层报告（*.html）+ 各目录 index.html + 显式白名单诊断页
（叶子回放页不收——它们由各自的 index 链接进去）。每条目带 HTML <title> 与修改时间，
组内按时间倒序，页面原生 JS 支持折叠 + 全局过滤；生成后自动死链自检（check_report_links）。

用法（实验收尾惯例，AGENTS.md 汇报纪律）：
  .venv/bin/python scripts/t7_artifacts_index.py            # 生成 + 自检
  .venv/bin/python scripts/t7_artifacts_index.py --check-only
"""
from __future__ import annotations

import argparse
import html as html_mod
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "index.html"

# 非入口的显式白名单（不叫 index.html 但应进导航）
NAMED_ENTRIES = ["t7-realmaps-local/density_diag.html", "t7-realmaps-local/da_audit.html"]
# 已知的叶子页目录模式（即使叫 index 也可能是深叶——不排除，index 就是入口）

REMOTE_SECTION = [
    ("lab42 val14 官方口径表", "zoo@192.168.202.42:$R/artifacts/t7-realmaps/val14/<label>/{table.json,per_scenario.csv}"),
    ("lab42 L3S 小扫训练 run", "lanes/l3sweep/artifacts/l3sweep/<arm>/（ckpt/config/metrics）"),
    ("lab42 TT-2a/2b 数据", "artifacts/t7-realmaps/tt/{rollouts_a1,tt2b_v2}/"),
    ("lab42 g1 v9 场景与结果", "lanes/g1fix/artifacts/g1/{scenarios_v9,v9}/"),
]

GROUPS = [
    ("reports", "夜报与验收报告（artifacts 顶层）"),
    ("diagnosis", "对照与诊断"),
    ("insim", "in-sim 评测画廊（t7-realmaps-local）"),
    ("sweep", "实验运行（t2/t3/t5/… 目录）"),
    ("gallery", "渲染与回放画廊（render-*/g1/val14 galleries）"),
    ("remote", "lab42 远端资产（不在本地，ssh 取）"),
]


def group_of(rel: str) -> str | None:
    if "/" not in rel:
        return "reports"
    head, rest = rel.split("/", 1)
    if head == "val14-scn-gallery":
        return "diagnosis"
    if head == "t7-realmaps-local":
        return "diagnosis" if rest in ("density_diag.html", "da_audit.html") else "insim"
    if head.startswith("render-"):
        return "gallery"
    if head in ("g1", "val14", "onnx"):
        return "gallery"
    return "sweep"


def title_of(path: Path) -> str:
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:4096]
        m = re.search(r"<title>(.*?)</title>", head, re.S | re.I)
        if m:
            return html_mod.unescape(m.group(1).strip())[:80]
    except OSError:
        pass
    return ""


def collect() -> list[dict]:
    items = []
    seen = set()
    for p in sorted(ART.rglob("*.html")):
        rel = p.relative_to(ART).as_posix()
        if rel in seen:
            continue
        is_entry = ("/" not in rel) or (rel.endswith("index.html")) or (rel in NAMED_ENTRIES)
        if not is_entry:
            continue
        g = group_of(rel)
        if g is None:
            continue
        seen.add(rel)
        items.append({"rel": rel, "title": title_of(p), "group": g,
                      "mtime": p.stat().st_mtime, "size": p.stat().st_size})
    return items


def render(items: list[dict]) -> str:
    by_group: dict[str, list[dict]] = {k: [] for k, _ in GROUPS}
    for it in items:
        by_group[it["group"]].append(it)
    for k in by_group:
        by_group[k].sort(key=lambda x: -x["mtime"])

    now = time.time()
    glabel = dict(GROUPS)

    def rel_time(mt: float) -> str:
        d = now - mt
        if d < 90:
            return "刚刚"
        if d < 3600:
            return f"{int(d // 60)} 分钟前"
        if d < 86400:
            return f"{d / 3600:.1f} 小时前"
        return f"{d / 86400:.1f} 天前"

    def item_html(it: dict, hero: bool = False) -> str:
        full = time.strftime("%Y-%m-%d %H:%M", time.localtime(it["mtime"]))
        d = time.strftime("%m-%d %H:%M", time.localtime(it["mtime"]))
        name = it["rel"].rsplit("/", 1)[-1] if "/" in it["rel"] else it["rel"]
        dirname = it["rel"].rsplit("/", 1)[0] if "/" in it["rel"] else ""
        label = html_mod.escape(dirname or name)
        t = html_mod.escape(it["title"] or "")
        fresh = (now - it["mtime"]) < 48 * 3600
        badge = '<span class="new">NEW</span>' if fresh else ""
        rt = f'<span class="rt">{rel_time(it["mtime"])}</span>'
        if hero:
            g = html_mod.escape(glabel.get(it["group"], it["group"]))
            return (f'<tr class="hero-row" data-q="{html_mod.escape((label + " " + t + " " + it["rel"]).lower())}">'
                    f'<td class="mono">{full}</td><td>{rt}</td><td>{badge}</td>'
                    f'<td><span class="grp-tag">{g}</span></td>'
                    f'<td><a href="{html_mod.escape(it["rel"])}">{label}</a></td>'
                    f'<td class="t">{t}</td></tr>')
        return (f'<div class="item" data-q="{html_mod.escape((label + " " + t + " " + it["rel"]).lower())}">'
                f'{badge}<a href="{html_mod.escape(it["rel"])}">{label}</a>'
                f'<span class="t">{t}</span><span class="d" title="{full}">{d}</span>{rt}</div>')

    # —— 最新更新榜（跨组按 mtime 倒序前 12；owner 2026-12-02 需求：时间戳+谁最新）——
    recent = sorted((it for it in items if it["rel"] != "index.html"), key=lambda x: -x["mtime"])[:12]
    hero_rows = "".join(item_html(it, hero=True) for it in recent)
    hero_ts = time.strftime("%Y-%m-%d %H:%M", time.localtime())

    sections = ""
    counts = {}
    for key, label in GROUPS:
        if key == "remote":
            rows = "".join(
                f'<div class="item"><span class="rn">{html_mod.escape(n)}</span>'
                f'<span class="t mono">{html_mod.escape(p)}</span></div>' for n, p in REMOTE_SECTION)
            sections += f'<section><h2 onclick="tog(this)">{label} ▾</h2><div class="grp">{rows}</div></section>'
            counts[key] = len(REMOTE_SECTION)
            continue
        its = by_group[key]
        counts[key] = len(its)
        if not its:
            continue
        rows = "".join(item_html(it) for it in its)
        sections += (f'<section><h2 onclick="tog(this)">{label} · {len(its)} ▾</h2>'
                     f'<div class="grp">{rows}</div></section>')

    n = len(items)
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>Slipstream · artifacts 实验导航（{n} 入口）</title>
<style>
body{{background:#0b0f14;color:#dce4ee;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;margin:0;padding:28px 20px}}
h1{{font-size:16px;color:#9fd3ff;margin:0 0 2px}} .sub{{color:#8b98a9;font-size:11px;margin-bottom:16px}}
input{{background:#0e141b;border:1px solid #1a222c;color:#dce4ee;border-radius:6px;padding:6px 10px;font:inherit;width:420px;max-width:90%}}
section{{margin-bottom:14px}} h2{{font-size:13px;color:#9fd3ff;margin:0;cursor:pointer;user-select:none;background:#11161d;border:1px solid #1a222c;border-radius:6px;padding:6px 12px}}
.grp{{padding:4px 10px}}
.item{{display:flex;gap:12px;align-items:baseline;padding:4px 2px;border-bottom:1px solid #141b23}}
.item a{{color:#58a6ff;text-decoration:none;min-width:220px}} .item a:hover{{text-decoration:underline}}
.t{{color:#8b98a9;font-size:11px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.d{{color:#5b6675;font-size:11px;white-space:nowrap}} .mono{{font-size:11px}}
.rn{{color:#d29922;min-width:220px}}
.new{{background:#238636;color:#fff;font-size:9px;font-weight:700;border-radius:4px;padding:1px 5px;margin-right:6px;vertical-align:1px}}
.rt{{color:#7ee787;font-size:11px;white-space:nowrap;margin-left:8px}}
.hero{{background:#10161d;border:1px solid #2e5c50;border-radius:10px;padding:10px 14px;margin-bottom:16px}}
.hero h2{{border:none;background:none;margin-bottom:6px}}
.hero table{{width:100%;border-collapse:collapse}}
.hero-row td{{padding:4px 8px;border-bottom:1px solid #141b23;text-align:left}}
.hero-row a{{color:#58a6ff;text-decoration:none;font-weight:700}} .hero-row a:hover{{text-decoration:underline}}
.grp-tag{{color:#d29922;font-size:11px}}
.note{{color:#8b98a9;font-size:11px;margin-top:18px}}
</style></head><body>
<h1>Slipstream · artifacts 实验导航</h1>
<div class="sub">{n} 个本地入口（index.html / 顶层报告 / 诊断页；叶子回放页由各自入口链接）· 生成器 scripts/t7_artifacts_index.py · 实验收尾请重跑刷新</div>
<input id="q" placeholder="过滤：名称 / 标题 / 路径…" oninput="filter(this.value)">
<div class="hero"><h2>🕐 最新更新（跨组 top 12 · 完成时间戳 · NEW = 48h 内）· 页面生成于 {hero_ts}</h2>
<table>{hero_rows}</table></div>
{sections}
<div class="note">分组：{ " / ".join(f"{label} {counts.get(k,0)}" for k, label in GROUPS) }。
死链自检：生成器内置（check_report_links）。远端资产路径中 $R = /home/zoo/rino_we/808-Scale-AD/Slipstream。</div>
<script>
function tog(h){{const g=h.nextElementSibling;g.style.display=g.style.display==='none'?'':'none';}}
function filter(v){{v=v.toLowerCase();document.querySelectorAll('.item,.hero-row').forEach(e=>{{e.style.display=(!v||e.dataset.q.includes(v))?'':'none'}});}}
</script></body></html>"""


def check_links(page: Path) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_report_links
    broken = check_report_links.check(page)
    for b in broken:
        print(f"  broken: {b}")
    return len(broken)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if not args.check_only:
        items = collect()
        OUT.write_text(render(items), encoding="utf-8")
        by = {}
        for it in items:
            by[it["group"]] = by.get(it["group"], 0) + 1
        print(f"[written] {OUT.relative_to(ROOT)}  entries={len(items)}  by_group={by}")
    bad = check_links(OUT)
    if bad:
        raise SystemExit(f"{bad} broken links")
    print(f"[check] {OUT.relative_to(ROOT)}: all local links resolve")


if __name__ == "__main__":
    main()
