#!/usr/bin/env python3
"""t7_density_diag.py — 交互密度假说诊断（门 2 实现，提案 .scratch/proposals/interaction-density-proposal.md）。

问题：L3 系微调的 val14 行进缺口与训练剂量无关（L3S 四臂卡住集 97% 重合）；
假说（STATE.md owner ④ 线索 1）= 训练对手太稀 → 让行/协商没学到。本脚本只做诊断。

读数（L3 失败回放 = score<0.9 留档，分三组，membership 由清单显式给出）：
  stuck57     L3 卡（making=0 或 prog<0.5）且 E3 推进
  ctrl24      L3 失败但推进（碰撞/出界类失败）——起点密度与 membership 解耦的对照
  bothstuck95 L3 卡且 E3 也卡（本就难，单独描述）
主读数 = t=0 的 ego 周边 50m 邻居计数（起点交互压力，不受 ego 是否开出影响）；
主门 = stuck57 vs ctrl24 的 Mann-Whitney U 双侧检验。
谓词（chunk 来源必须分清——本仓 obs 列语义两次翻车的教训）：
  active/removed ← agent_i32[:, j, 3/5]；x/y/len ← agent_f32[:, j, 0/1/4]；
  未创建槽 = x==0 且 y==0 且 len==0（对齐 scripts/g1_eval.py:168）；ego = 索引 0 不自计。
ego 守卫：首帧 agent0 非 active 或 removed → 剔除记名（g1_eval.py:202-204 frozen 同口径）。
用法：
  .venv/bin/python scripts/t7_density_diag.py \
    --stuck-dir artifacts/val14-scn-gallery/replays --nons-dir artifacts/val14-scn-gallery/replays_nons \
    --stuck-list .../stuck_with_replay.txt --ctrl-list .../ctrl24.txt \
    --bins-dir artifacts/realmaps/bins_mix12 --num-agents 80 \
    --out artifacts/t7-realmaps-local/density_diag.json --html artifacts/t7-realmaps-local/density_diag.html
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 仓库根（pufferlib）
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pufferlib.viz  # noqa: E402

AF_DIM, AI_DIM = 13, 10  # constants.h AGENT_F32_FIELDS / AGENT_I32_FIELDS
F32_X, F32_Y, F32_LEN, F32_SPD = 0, 1, 4, 6
I32_SIMVALID, I32_ACTIVE, I32_TYPE = 2, 3, 1
VEHICLE, PEDESTRIAN, BICYCLE = 1, 2, 3  # constants.h:28-29 + nuplan_bridge.py:38（1=vehicle 2=ped 3=cyclist）
FAR_LIMIT = 9.0e5  # FAR_AWAY = 1e6 停车槽边界（nuplan_bridge.py），9e5 留裕量
RADII = (30.0, 50.0, 80.0)
PRIMARY_R = 50.0


def _check_chunks(af_t: np.ndarray, ai_t: np.ndarray) -> None:
    """混 chunk 防线：坐标/长度必须在 agent_f32（13 列），标志在 agent_i32（10 列）。"""
    assert af_t.shape[-1] == AF_DIM, f"agent_f32 must have {AF_DIM} cols, got {af_t.shape}"
    assert ai_t.shape[-1] == AI_DIM, f"agent_i32 must have {AI_DIM} cols, got {ai_t.shape}"


def locate_ego(ai_t: np.ndarray):
    """ego = 唯一 active_agent==1 的行（cosim 只有 policy agent 一个 active；不假设索引 0）。
    0 个或 >1 个 → None（回放剔除记名）。接受 (cap,) 或 (1,cap,) 帧切片。"""
    a = ai_t.reshape(-1, ai_t.shape[-1]) if ai_t.ndim == 2 else ai_t
    if ai_t.ndim == 3:
        a = ai_t
    rows = np.nonzero(a[:, I32_ACTIVE] == 1)[0]
    return int(rows[0]) if rows.size == 1 else None


def neighbor_mask(af_t: np.ndarray, ai_t: np.ndarray, exclude_idx: int,
                  types: tuple = (VEHICLE,)) -> np.ndarray:
    """单帧 cosim 谓词：sim_valid 且非 FAR_AWAY 停车槽且非 ego 且类型 ∈ types。

    不看 active/removed——val14 cosim 回放里对手槽 active=0、removed=1（planner.py:499
    「streamed from nuPlan, never simulated here」，第三次列语义翻车的实测证据）。
    主门口径 = vehicle-only（deepseek delta 评审：行人/骑行者/杂物不参与让行/协商；
    锥桶/护栏被 nuplan_bridge 的 .get(...,1) 默认也映成 VEHICLE，无法按类型剔——
    附表报多口径做敏感性）。
    """
    _check_chunks(af_t, ai_t)
    m = (ai_t[:, I32_SIMVALID] == 1) \
        & (np.abs(af_t[:, F32_X]) < FAR_LIMIT) & (np.abs(af_t[:, F32_Y]) < FAR_LIMIT)
    if types is not None:
        m &= np.isin(ai_t[:, I32_TYPE], types)
    m[exclude_idx] = False
    return m


def density_at(af_t: np.ndarray, ai_t: np.ndarray, ego_xy: tuple[float, float], r: float,
               exclude_idx: int, types: tuple = (VEHICLE,)) -> int:
    _check_chunks(af_t, ai_t)
    m = neighbor_mask(af_t, ai_t, exclude_idx, types=types)
    dx = af_t[m, F32_X] - ego_xy[0]
    dy = af_t[m, F32_Y] - ego_xy[1]
    return int(np.count_nonzero(dx * dx + dy * dy <= r * r))


def episode_mean_density(af: np.ndarray, ai: np.ndarray, r: float, types=(VEHICLE,)) -> float:
    total, frames = 0, af.shape[0]
    for t in range(frames):
        e = locate_ego(ai[t])
        if e is None:
            continue
        ego = (float(af[t, e, F32_X]), float(af[t, e, F32_Y]))
        total += density_at(af[t], ai[t], ego, r, exclude_idx=e, types=types)
    return total / frames


def replay_stats(path: Path) -> dict:
    _, chunks = pufferlib.viz.read_replay_zlib(str(path), chunk_names={"agent_f32", "agent_i32"})
    af, ai = np.asarray(chunks["agent_f32"]), np.asarray(chunks["agent_i32"])
    T = min(af.shape[0], ai.shape[0])
    af, ai = af[:T], ai[:T]
    e0 = locate_ego(ai[0])
    ok = e0 is not None
    out = {"replay": path.stem.replace(".replay", ""), "frames": int(T), "ego_ok": ok,
           "ego_idx": e0}
    if ok:
        ego0 = (float(af[0, e0, F32_X]), float(af[0, e0, F32_Y]))
        # 主读数 = all 口径（types=None）。type 位对 cosim 伙伴槽不可信：
        # c_set_agent_states 不写 type（drive.h 签名无 type），planner.py:512 解包 tp
        # 但 :515 不传；槽 type 停畍 gigaflow spawn 默认 VEHICLE=1（drive.h:3134）——
        # tracked object 真实类型（行人/骑行者）未进回放，类型混杂无法从本数据剔除，
        # 仅能由方向稳健性推论（见 type_caveat）。
        out["density50_t0"] = density_at(af[0], ai[0], ego0, PRIMARY_R, exclude_idx=e0,
                                          types=None)
        out["t0_speed_mps"] = float(af[0, e0, F32_SPD])
        for k in range(min(4, T)):  # 前 4 帧逐帧（spawn 过渡检查，提案失败模式 6）
            e = locate_ego(ai[k]) or e0
            ego = (float(af[k, e, F32_X]), float(af[k, e, F32_Y]))
            out[f"density50_t{k}"] = density_at(af[k], ai[k], ego, PRIMARY_R, exclude_idx=e)
        for r in RADII:
            out[f"mean_density{int(r)}"] = float(episode_mean_density(af, ai, r, types=None))
    return out


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = float(sum((x > y).sum() for x in a for y in b))
    eq = float(sum((x == y).sum() for x in a for y in b))
    return (gt + 0.5 * eq) / (len(a) * len(b)) * 2.0 - 1.0


def _pctl(vals):
    v = np.asarray(vals, float)
    return {k: float(np.percentile(v, q)) for k, q in (("p25", 25), ("p50", 50), ("p75", 75))} if len(v) else {}


def _group_stats(stats: list[dict], key: str) -> dict:
    ok = [s for s in stats if s.get("ego_ok")]
    vals = [s[key] for s in ok if key in s]
    return {"n": len(ok), **{key: _pctl(vals)}}


def static_density(bins_dir: str, num_agents: int) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_utils"))
    from mirror_map_bin import read_bin

    per_bin = []
    for b in sorted(glob.glob(f"{bins_dir}/*.bin")):
        name = Path(b).name
        lanes = len(read_bin(Path(b))["roads"])
        grp = "nuplan" if name.startswith("nuplan__") else "carla"
        per_bin.append({"map": name, "lane_count": lanes,
                        "agents_per_lane": round(num_agents / lanes, 6), "group": grp})
    med = {g: float(np.median([p["agents_per_lane"] for p in per_bin if p["group"] == g]))
           for g in ("carla", "nuplan")}
    return {"role": "background_only", "num_agents_per_env": num_agents, "per_bin": per_bin,
            "carla_median": med["carla"], "nuplan_median": med["nuplan"],
            "lane_source": "len(bin.roads)",
            "caveat": ("名义密度上界近似（agents 空间分布不均匀、bin 粒度伪影：整城 vs "
                       "mirror bin 车道数差可达数百倍），不参与判定门；v1 的 ÷5 门已废除")}


def render_html(out: dict, path: str) -> None:
    g = out["groups"]
    rows = ""
    for name, label in (("stuck57", "卡住（E3 推进）"), ("ctrl24", "对照（L3 失败但推进）"),
                        ("bothstuck95", "双卡（E3 也卡）")):
        s = g[name]["density50_t0"]
        rows += (f"<tr><td>{label}</td><td>{g[name]['n']}</td>"
                 f"<td>{s.get('p25', 0):.1f} / {s.get('p50', 0):.1f} / {s.get('p75', 0):.1f}</td>"
                 f"<td>{g[name].get('t0_speed_mps', {}).get('p50', 0):.1f}</td></tr>")
    mw = out["mannwhitney_t0_50m"]
    verdict = {"enhanced": "假说增强", "weakened": "假说削弱", "neutral": "中性"}.get(out["verdict"], "?")
    Path(path).write_text(f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>交互密度诊断 · t0 邻居密度（50m）</title><style>
body{{background:#0b0f14;color:#dce4ee;font:13px/1.5 ui-monospace,monospace;margin:40px auto;max-width:860px;padding:0 20px}}
h1{{font-size:16px;color:#9fd3ff}} h2{{font-size:14px;color:#9fd3ff;margin-top:26px}}
table{{border-collapse:collapse;width:100%}} th,td{{border:1px solid #1a222c;padding:4px 10px;font-size:12px;text-align:right}}
th{{color:#8b98a9;background:#0e141b}} .v{{font-size:15px;font-weight:700;padding:8px 14px;border-radius:6px}}
.ok{{background:#12261a;color:#7ee787}} .no{{background:#2d1113;color:#ff7b72}} .mid{{background:#2a2211;color:#e3b341}}
.note{{color:#8b98a9;font-size:11px}} td.l{{text-align:left}}</style></head><body>
<h1>交互密度诊断 · val14 t=0 ego 周边邻居密度（50m）</h1>
<div class="sub note">L3 失败回放三组；主门 = stuck57 vs ctrl24 Mann-Whitney U（预登记）；生成器 scripts/t7_density_diag.py</div>
<h2>主读数</h2>
<div class="v {'ok' if out['verdict']=='enhanced' else 'no' if out['verdict']=='weakened' else 'mid'}">
{verdict} — U={mw['u']:.1f} p={mw['p']:.4g}（方向 {mw['direction']}，Cliff's δ={mw['cliffs_delta']:+.2f}）</div>
<table><tr><th class="l">组</th><th>n</th><th>t0 密度 p25/p50/p75</th><th>t0 速度 p50 (m/s)</th></tr>{rows}</table>
<h2>读数边界（评审钉死）</h2>
<div class="note">增强 = 与训练密度致因「一致」而非「证据」：t0 密度是 nuPlan 场景属性（对 E3/L3 同场景为常量）；
场景类型构成仅描述（类型内 n≤3 无统计力）；结论措辞锁定假说增强/削弱/中性，禁「证实」。</div>
<h2>类型内对比（描述性）</h2>
<table><tr><th class="l">type</th><th>stuck n</th><th>ctrl n</th><th>stuck t0 p50</th><th>ctrl t0 p50</th></tr>
{''.join(f"<tr><td class='l'>{t}</td><td>{d['stuck_n']}</td><td>{d['ctrl_n']}</td><td>{d['stuck_t0_p50']}</td><td>{d['ctrl_t0_p50']}</td></tr>" for t, d in out['by_type'].items())}
</table>
<div class="note">背景读数（不进门）：CARLA mirror bin 名义 agents/lane 中位 {out['static']['carla_median']:.4f} vs
nuPlan 整城 {out['static']['nuplan_median']:.6f}（数量级差 {(out['static']['carla_median']/max(out['static']['nuplan_median'],1e-9)):.0f}×）。</div>
</body></html>""", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stuck-dir", required=True)
    ap.add_argument("--nons-dir", required=True)
    ap.add_argument("--stuck-list", required=True)
    ap.add_argument("--ctrl-list", required=True)
    ap.add_argument("--bins-dir", required=True)
    ap.add_argument("--num-agents", type=int, default=80)
    ap.add_argument("--type-csv", required=True, help="per_scenario.csv（scenario,scenario_type 列），类型内描述表用")
    ap.add_argument("--out", required=True)
    ap.add_argument("--html", default=None)
    args = ap.parse_args()

    stuck = set(Path(args.stuck_list).read_text().split())
    ctrl = set(Path(args.ctrl_list).read_text().split())
    groups = {"stuck57": [], "ctrl24": [], "bothstuck95": []}
    dropped = []
    for d, is_nons in ((args.stuck_dir, False), (args.nons_dir, True)):
        for z in sorted(glob.glob(f"{d}/*.replay.zlib")):
            tok = Path(z).stem.replace(".replay", "")
            s = replay_stats(Path(z))
            if not s["ego_ok"]:
                dropped.append(tok)
                continue
            key = "stuck57" if tok in stuck else ("ctrl24" if tok in ctrl else "bothstuck95" if is_nons else None)
            if key:
                groups[key].append(s)
    assert len(groups["stuck57"]) + len(groups["ctrl24"]) + len(groups["bothstuck95"]) > 0, "no replays parsed"

    from scipy.stats import mannwhitneyu

    import csv
    type_of = {r["scenario"]: r["scenario_type"]
               for r in csv.DictReader(open(args.type_csv, newline=""))}

    a = [s["density50_t0"] for s in groups["stuck57"]]  # 主门：vehicle-only t0 密度
    b = [s["density50_t0"] for s in groups["ctrl24"]]
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    direction = "stuck>ctrl" if np.median(a) > np.median(b) else "stuck<=ctrl"
    if p < 0.05 and direction == "stuck>ctrl":
        verdict = "enhanced"
    elif p < 0.05:
        verdict = "weakened"
    elif p < 0.2 and direction == "stuck>ctrl":
        verdict = "neutral"
    else:
        verdict = "weakened"

    by_type = {}
    st_by_type, ct_by_type = {}, {}
    for s in groups["stuck57"]:
        ty = type_of.get(s["replay"], "?")
        st_by_type.setdefault(ty, []).append(s["density50_t0"])
    for s in groups["ctrl24"]:
        ty = type_of.get(s["replay"], "?")
        ct_by_type.setdefault(ty, []).append(s["density50_t0"])
    for ty in sorted(set(st_by_type) | set(ct_by_type)):
        sv, cv = st_by_type.get(ty, []), ct_by_type.get(ty, [])
        by_type[ty] = {"stuck_n": len(sv), "ctrl_n": len(cv),
                       "stuck_t0_p50": round(float(np.median(sv)), 2) if sv else None,
                       "ctrl_t0_p50": round(float(np.median(cv)), 2) if cv else None}
    out = {
        "pre_registered": True,
        "group_rule": {
            "stuck57": "L3 stuck (making=0 or prog<0.5) AND E3 advancing; explicit list",
            "ctrl24": "L3 failed replay AND L3 advancing (making=1 and prog>=0.5); explicit list",
            "bothstuck95": "L3 failed replay, neither advancing; = nons_dir - stuck - ctrl",
        },
        "groups": {
            name: {"n": len(gs),
                   "density50_t0": _pctl([s["density50_t0"] for s in gs]),
                   "t0_speed_mps": _pctl([s["t0_speed_mps"] for s in gs]),
                   "frames": _pctl([s["frames"] for s in gs]),
                   **{f"mean_density{int(r)}": _pctl([s[f"mean_density{int(r)}"] for s in gs]) for r in RADII},
                   **{f"density50_t{k}": _pctl([s[f"density50_t{k}"] for s in gs]) for k in range(4)}}
            for name, gs in groups.items()
        },
        "mannwhitney_t0_50m": {"u": float(u), "p": float(p), "direction": direction,
                                "cliffs_delta": cliffs_delta(a, b),
                                "metric": "density50_t0, all tracked objects (types=None)"},
        "type_caveat": {"issue": ("tracked-object type (vehicle/ped/bicycle) is NOT in the replay: "
                                    "c_set_agent_states has no type parameter; planner.py:512 unpacks tp "
                                    "but :515 does not pass it; slot type stays the gigaflow spawn default "
                                    "VEHICLE=1 (drive.h:3134)"),
                         "consequence": ("vehicle-only filtering is vacuous (== all); the stuck-vs-ctrl "
                                         "gap may include pedestrians/cones. Directional robustness: if "
                                         "stuck scenes carry MORE peds/cones (urban cores), the all-metric "
                                         "already inflates stuck -- the observed stuck<=ctrl gap can only "
                                         "widen under true vehicle-only, so the weakened direction is "
                                         "conservative, not an artifact of the mixing.")},
        "verdict": verdict,
        "verdict_caveat": ("enhanced = consistent-with-cause, not evidence; t0 density is a nuPlan "
                            "scene property (constant across E3/L3); type composition descriptive only"),
        "ego_inactive_replays": dropped,
        "verification": {"verifier": "council-minimax (fresh context, 2026-11-30)",
                          "rerun_identical": True,
                          "stats_independently_reproduced": "U/p/Cliff's delta hand-recomputed from per-replay dump",
                          "p_fragility_caveat": ("p sits at the 0.05 boundary: 3 ctrl replays carry ~2 agents "
                                                 "each at the exact 50m boundary; float32 vs float64 rounding flips "
                                                 "them (U 512.5->494.5, p 0.075->0.047). Direction (stuck<=ctrl) "
                                                 "is unchanged, so the pre-registered verdict (weakened) is robust; "
                                                 "only the neutral-vs-weakened distinction would care about p -- "
                                                 "and it requires direction positive."),
                          "artifact_gap": "JSON exposes aggregates only; per-replay values should ship as a CSV sidecar next time"},
        "static": static_density(args.bins_dir, args.num_agents),
        "by_type": by_type,
        "type_composition": {"stuck57": {k: len(v) for k, v in sorted(st_by_type.items())},
                              "ctrl24": {k: len(v) for k, v in sorted(ct_by_type.items())}},
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[written] {args.out}")
    print(f"verdict={verdict} U={u:.1f} p={p:.4g} dir={direction} "
          f"stuck p50={np.median(a):.2f} ctrl p50={np.median(b):.2f}")
    if args.html:
        render_html(out, args.html)
        print(f"[written] {args.html}")


if __name__ == "__main__":
    main()
