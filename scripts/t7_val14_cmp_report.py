#!/usr/bin/env python3
"""t7_val14_cmp_report.py — val14 分场景对照交互页（owner 指令：汇报必须带可视化检查产物）。

生成 artifacts/val14-scn-gallery/index.html：单文件、零依赖（数据内嵌 + vanilla JS）。
  1. 模型总表：score + 8 指标均值，色阶；
  2. E3 vs 基线(L3) 分场景散点（255 点，hover 详情，卡住场景高亮，可点击跳回放）；
  3. 「E3 推进 / L3 卡住」清单：排序 / 类型过滤 / token 搜索 / ▶交互回放链接
     （html/<token>.html，由 render_interactive_replay_zlib 生成）；
  4. scenario_type 聚合 Δ 表 + 读法说明。

用法（本地）：
  .venv/bin/python scripts/t7_val14_cmp_report.py \
      --baseline E3=.../E3_vegas.scenarios.csv L3=.../L3_vegas.per_scenario.csv \
      [L3S_...=.../per_scenario.csv ...] [--gallery-dir artifacts/val14-scn-gallery]
回放页不存在时行内不渲染链接（主页可先行，回放后补）。
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

METRICS = [
    "score", "ego_progress_along_expert_route", "ego_is_making_progress",
    "no_ego_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
    "speed_limit_compliance", "time_to_collision_within_bound", "ego_is_comfortable",
]


def load(path: Path) -> dict[str, dict]:
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = {}
            for m in METRICS:
                try:
                    d[m] = float(r.get(m, "nan"))
                except (TypeError, ValueError):
                    d[m] = float("nan")
            if r.get("scenario_type"):
                d["scenario_type"] = r["scenario_type"]
            rows[r["scenario"]] = d
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="label=path；第一个 --baseline 指基线")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--cmp", default="L3", help="对照模型（散点/卡住清单的 y 轴）")
    ap.add_argument("--gallery-dir", default="artifacts/val14-scn-gallery")
    args = ap.parse_args()
    gdir = Path(args.gallery_dir)

    models = {lbl: load(Path(p)) for lbl, p in (s.split("=", 1) for s in args.pairs)}
    base = models[args.baseline]
    cmpm = models[args.cmp]
    toks = sorted(base)

    def stuck(t: str) -> bool:
        a, b = base[t], cmpm[t]
        return (b["ego_is_making_progress"] < 0.5 or b["ego_progress_along_expert_route"] < 0.5) \
            and a["ego_is_making_progress"] >= 0.5 and a["ego_progress_along_expert_route"] >= 0.5

    rows = []
    for t in toks:
        has_cmp = t in cmpm
        r = {"t": t, "type": cmpm.get(t, {}).get("scenario_type") or base[t].get("scenario_type", "?")}
        for lbl, mm in models.items():
            if t in mm:
                r[lbl] = {m: mm[t][m] for m in METRICS}
        r["stuck"] = has_cmp and stuck(t)
        r["replay"] = (gdir / "html" / f"{t}.replay.html").exists()
        rows.append(r)

    means = {}
    for lbl, mm in models.items():
        means[lbl] = {m: sum(mm[t][m] for t in toks if t in mm) / max(1, sum(1 for t in toks if t in mm))
                      for m in METRICS}

    data = {
        "metrics": METRICS, "models": list(models), "means": means,
        "baseline": args.baseline, "cmp": args.cmp, "rows": rows,
    }

    js = f"const DATA = {json.dumps(data)};"
    page = HTML.replace("/*DATA*/", js)
    out = gdir / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    n_stuck = sum(1 for r in rows if r["stuck"])
    n_replay = sum(1 for r in rows if r["replay"])
    print(f"[written] {out}  scenarios={len(rows)} stuck={n_stuck} replays_linked={n_replay}")


HTML = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>val14 分场景对照 · E3 vs L3 · 卡住场景回放</title>
<style>
:root{--bg:#0b0f14;--panel:#11161d;--line:#1a222c;--text:#dce4ee;--muted:#8b98a9;--accent:#58a6ff;--ok:#3fb950;--bad:#f85149;--warn:#d29922}
body{background:var(--bg);color:var(--text);font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;margin:0;padding:24px}
h1{font-size:16px;color:#9fd3ff;margin:0 0 4px} .sub{color:var(--muted);font-size:12px;margin-bottom:18px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:18px}
h2{font-size:14px;color:#9fd3ff;margin:0 0 10px}
table{border-collapse:collapse;width:100%} th,td{border:1px solid var(--line);padding:4px 8px;font-size:12px;text-align:right;white-space:nowrap}
th{cursor:pointer;color:var(--muted);background:#0e141b;position:sticky;top:0} th:hover{color:var(--text)}
td.l{text-align:left} .best{color:var(--ok);font-weight:700} .worst{color:var(--bad)}
.bar{display:inline-block;height:10px;background:linear-gradient(90deg,#1f6feb66,#1f6feb);border-radius:2px;vertical-align:middle}
.controls{margin-bottom:10px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
select,input{background:#0e141b;border:1px solid var(--line);color:var(--text);border-radius:5px;padding:4px 8px;font:inherit}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
.replay{display:inline-block;padding:1px 7px;border:1px solid #2d4a22;border-radius:4px;background:#12261a;color:#7ee787;font-size:11px}
.stuck-row td{background:#1c1113} .legend{color:var(--muted);font-size:12px}
#scatter{width:100%;height:360px} .note{color:var(--muted);font-size:11px;margin-top:8px}
.tag{display:inline-block;padding:0 6px;border-radius:3px;font-size:11px;background:#1c2733;color:#79c0ff}
</style></head><body>
<h1>val14 vegas-255 分场景对照 · 基线 <span id="lbl-base"></span> vs <span id="lbl-cmp"></span></h1>
<div class="sub">每格可排序；卡住 = <span class="tag">对照卡住 · 基线推进</span>（making_progress=0 或 progress&lt;0.5）；▶ 打开交互回放（L3 失败场景留档）。生成器 scripts/t7_val14_cmp_report.py。</div>

<div class="panel"><h2>1 · 模型总表（255 场景均值）</h2><div id="means"></div>
<div class="legend">绿=各列最优；红=各列最差。score 为官方口径均分。</div></div>

<div class="panel"><h2>2 · 分场景散点：x=基线 score，y=对照 score</h2>
<svg id="scatter"></svg>
<div class="legend">红点=卡住场景（57 类）；灰=其余；对角虚线 y=x。hover 看详情，红点点击开回放。</div></div>

<div class="panel"><h2>3 · 卡住清单（基线推进 / 对照卡住）</h2>
<div class="controls">
<select id="f-type"><option value="">全部类型</option></select>
<input id="f-q" placeholder="搜 token…" size="24">
<span class="legend" id="cnt"></span></div>
<div style="max-height:420px;overflow:auto"><table id="tbl"></table></div></div>

<div class="panel"><h2>4 · 按 scenario_type 的 score Δ（对照−基线，卡住场景内）</h2><div id="bytype"></div>
<div class="note">读法：Δ 越负丢分越重。对照 STATE.md owner ③：L3 的缺口全在行进（安全三项反超）。</div></div>

<script>/*DATA*/
const B=DATA.baseline,C=DATA.cmp,MS=DATA.metrics;
document.getElementById('lbl-base').textContent=B;document.getElementById('lbl-cmp').textContent=C;

// 1 means table
(function(){
  let h='<table><tr><th class="l">model</th>';
  for(const m of MS) h+=`<th>${m.replace('ego_','').replace(/_/g,' ').slice(0,18)}</th>`;
  h+='</tr>';
  for(const lbl of DATA.models){
    h+=`<tr><td class="l"><b>${lbl}</b></td>`;
    for(const m of MS){
      const vals=DATA.models.map(x=>DATA.means[x][m]);
      const v=DATA.means[lbl][m],mx=Math.max(...vals),mn=Math.min(...vals);
      const w=Math.round(60*Math.max(0,(v-mn)/(mx-mn||1)));
      const cls=v===mx?'best':v===mn?'worst':'';
      h+=`<td class="${cls}">${v.toFixed(3)} <span class="bar" style="width:${w}px"></span></td>`;
    }
    h+='</tr>';
  }
  document.getElementById('means').innerHTML=h+'</table>';
})();

// 2 scatter
(function(){
  const svg=document.getElementById('scatter'),W=svg.clientWidth||900,H=360,P=44;
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
  const rows=DATA.rows.filter(r=>r[B]&&r[C]);
  const X=v=>P+(W-2*P)*v, Y=v=>H-P-(H-2*P)*v;
  let s=`<line x1="${P}" y1="${H-P}" x2="${W-P}" y2="${H-P}" stroke="#2a2f37"/><line x1="${P}" y1="${P}" x2="${P}" y2="${H-P}" stroke="#2a2f37"/>`;
  s+=`<line x1="${P}" y1="${Y(0)}" x2="${W-P}" y2="${Y(0)}" stroke="#2a2f37" stroke-dasharray="4 4"/>`;
  for(let g=0;g<=1;g+=0.25){s+=`<text x="${X(g)-8}" y="${H-P+16}" fill="#8b98a9" font-size="10">${g.toFixed(2)}</text><text x="6" y="${Y(g)+4}" fill="#8b98a9" font-size="10">${g.toFixed(2)}</text>`}
  s+=`<text x="${W/2}" y="${H-8}" fill="#8b98a9" font-size="11">${B} score</text><text x="10" y="${H/2}" fill="#8b98a9" font-size="11" transform="rotate(-90 12 ${H/2})">${C} score</text>`;
  for(const r of rows){
    const x=X(r[B].score),y=Y(r[C].score),st=r.stuck;
    s+=`<circle cx="${x}" cy="${y}" r="${st?4:2.5}" fill="${st?'#f85149':'#58a6ff55'}" stroke="${st?'#f85149':'none'}" ${st&&r.replay?`style="cursor:pointer" data-t="${r.t}"`:''}><title>${r.t} ${r.type}\n${B} ${r[B].score.toFixed(3)} prog ${r[B].ego_progress_along_expert_route.toFixed(2)}\n${C} ${r[C].score.toFixed(3)} prog ${r[C].ego_progress_along_expert_route.toFixed(2)}</title></circle>`;
  }
  svg.innerHTML=s;
  svg.addEventListener('click',e=>{const t=e.target.dataset&&e.target.dataset.t;if(t)window.open('html/'+t+'.replay.html','_blank');});
})();

// 3 stuck table
(function(){
  const rows=DATA.rows.filter(r=>r.stuck);
  const types=[...new Set(rows.map(r=>r.type))].sort();
  const sel=document.getElementById('f-type');
  for(const t of types){const o=document.createElement('option');o.value=t;o.textContent=`${t} (${rows.filter(r=>r.type===t).length})`;sel.appendChild(o);}
  let sortKey='d_score',asc=true;
  function render(){
    const q=document.getElementById('f-q').value.toLowerCase(),ty=sel.value;
    const rs=rows.filter(r=>(!ty||r.type===ty)&&r.t.includes(q))
      .sort((a,b)=>{const k=x=>sortKey==='type'?(x.type||''):(sortKey==='t'?x.t:(x[C][sortKey]-x[B][sortKey]));return (asc?1:-1)*(k(a)<k(b)?-1:k(a)>k(b)?1:0);});
    let h='<table><tr><th class="l" data-k="t">token</th><th class="l" data-k="type">type</th><th>Δ score</th><th>E3 score</th><th>L3 score</th><th>L3 prog</th><th>L3 making</th><th>L3 碰撞安全</th><th>回放</th></tr>';
    for(const r of rs){
      const d=r[C].score-r[B].score;
      h+=`<tr class="stuck-row"><td class="l">${r.t}</td><td class="l"><span class="tag">${html_esc(r.type)}</span></td>`;
      h+=`<td class="${d<-0.5?'worst':''}">${d>=0?'+':''}${d.toFixed(3)}</td><td>${r[B].score.toFixed(3)}</td><td>${r[C].score.toFixed(3)}</td>`;
      h+=`<td>${r[C].ego_progress_along_expert_route.toFixed(2)}</td><td>${r[C].ego_is_making_progress>=0.5?'✓':'✗'}</td><td>${r[C].no_ego_at_fault_collisions>=0.5?'✓':'✗'}</td>`;
      h+=`<td>${r.replay?`<a class="replay" href='html/${r.t}.replay.html' target="_blank">▶ 回放</a>`:'—'}</td></tr>`;
    }
    document.getElementById('tbl').innerHTML=h+'</table>';
    document.getElementById('cnt').textContent=`${rs.length}/${rows.length} 行`;
    document.querySelectorAll('#tbl th').forEach(th=>th.onclick=()=>{const k=th.dataset.k;if(!k)return;if(sortKey===k)asc=!asc;else{sortKey=k;asc=true;}render();});
  }
  function html_esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
  sel.onchange=render;document.getElementById('f-q').oninput=render;render();
})();

// 4 by-type
(function(){
  const rows=DATA.rows.filter(r=>r.stuck);
  const agg={};
  for(const r of rows){(agg[r.type]=agg[r.type]||[]).push(r[C].score-r[B].score);}
  const ks=Object.keys(agg).sort((a,b)=>avg(agg[a])-avg(agg[b]));
  function avg(a){return a.reduce((x,y)=>x+y,0)/a.length;}
  let h='<table><tr><th class="l">type</th><th>n</th><th>Δ mean</th><th>Δ min</th></tr>';
  for(const k of ks){const a=agg[k];h+=`<tr><td class="l"><span class="tag">${k}</span></td><td>${a.length}</td><td class="${avg(a)<-0.3?'worst':''}">${avg(a).toFixed(3)}</td><td>${Math.min(...a).toFixed(3)}</td></tr>`;}
  document.getElementById('bytype').innerHTML=h+'</table>';
})();
</script></body></html>
"""

if __name__ == "__main__":
    main()
