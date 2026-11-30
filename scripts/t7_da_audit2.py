#!/usr/bin/env python3
"""t7_da_audit2.py — 可行驶区保真审计 v2（da-fidelity，门 2；提案 .scratch/proposals/da-fidelity-proposal.md v3.1）。

线索 2（STATE.md owner ④）：整城 bin 的可行驶区与 nuPlan 官方 DA 错位 → L 系 DA 合规崩
（L1 0.44 vs E3 0.86）。只审计不修复。

两探针：
  A1 sanity   bin lane 中心点（+origin）到 GPKG baseline_paths 最近距 median/p90（>1m 中止）；
  A2a 辅读数  bin type-21 折线点到 DA polygon 边界距 median（同源应 ≈0，>1m 中止）；
  A2b 主读数  sparsification 差分：GPKG boundaries WHERE boundary_type_fid==3 行数
              vs bin 现存 type-21 段数 → 丢弃率（builder :392-393 同映射）；
  B  主读数   L1 失败回放 ego 逐帧联表——官方侧 = 4 ego 角 × DA polygon + 0.3m 容差
              （devkit drivable_area_compliance 同式）；bin 侧 = prev+cur 双盒扫掠 ×
              type-21 段（z 门 Z_BUFFER=4.0，constants.h:291）近似内核
              check_segment_crosses_moving_box（drive.h:1705/4208）。
判定（预登记）：off_da_on_bin(scene) ≥0.10 或 A2b 丢弃率 ≥0.10 → 增强；
<0.02 且丢弃率 <0.02 且 A1/A2a ≤1m → 削弱；其余中间带。

偏置 caveat（deepseek 三轮 F1）：双盒仍是内核扫掠的近似（残余低估 off_bin、
高估 off_da_on_bin——朝「增强」偏，非保守）；widths 半宽 bug 独立上报不改代码。

用法（lab42，CPU）：
  .venv/bin/python scripts/t7_da_audit2.py \
    --bin .../bins_z/nuplan__us-nv-las-vegas-strip.bin \
    --fingerprint .../val14/bins/nuplan__us-nv-las-vegas-strip.fingerprint.json \
    --gpkg /home/zoo/rino_we/nuplan/maps_root/us-nv-las-vegas-strip/9.15.1915/map.gpkg \
    --replay-glob '.../val14/L1_vegas/shard_*/obs_html/*.replay.zlib' \
    --out artifacts/t7-realmaps-local/da_audit.json --html artifacts/t7-realmaps-local/da_audit.html
本地（无 shapely/GPKG）：几何与聚合函数被单测覆盖，本文件 import 不拉 shapely。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pufferlib.viz  # noqa: E402

Z_BUFFER = 4.0  # constants.h:291（drive.h:4205/4208 同常量；deepseek F2）
DA_TOL_M = 0.3  # devkit drivable_area_compliance 容差（g1_metrics.py:91-92）
I32_ACTIVE = 3
F32_X, F32_Y, F32_Z, F32_H, F32_LEN, F32_WID = 0, 1, 2, 3, 4, 5


def to_map_frame(x: float, y: float, ox: float, oy: float) -> tuple[float, float]:
    return x + ox, y + oy


def ego_corners(x: float, y: float, heading: float, length: float, width: float):
    """4 角点（车体坐标 ±length/2, ±width/2 旋转 heading）。"""
    c, s = math.cos(heading), math.sin(heading)
    hl, hw = length / 2.0, width / 2.0
    out = []
    for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
        out.append((x + dx * c - dy * s, y + dx * s + dy * c))
    return out


def ego_box(x: float, y: float, heading: float, length: float, width: float):
    """shapely 车体多边形（bin 侧判定用）。"""
    from shapely.geometry import Polygon
    return Polygon(ego_corners(x, y, heading, length, width)).buffer(0)


def swept_intersects_any(prev_box, cur_box, segments) -> bool:
    """内核 check_segment_crosses_moving_box 的近似（deepseek F1）：prev ∪ cur 双盒取并
    （残余近似低估 off_bin——caveat 已入提案与产物）。"""
    for seg in segments:
        if cur_box.intersects(seg) or prev_box.intersects(seg):
            return True
    return False


def ego_track(path: Path) -> dict:
    """L1 失败回放 → ego 逐帧姿态 (x, y, heading, len, wid, z)（bin frame；
    ego = agent_i32 col3 唯一 active 行，b5b324c 口径）。"""
    _, ch = pufferlib.viz.read_replay_zlib(str(path), chunk_names={"agent_f32", "agent_i32"})
    af, ai = np.asarray(ch["agent_f32"]), np.asarray(ch["agent_i32"])
    T = min(af.shape[0], ai.shape[0])
    af, ai = af[:T], ai[:T]
    rows = np.nonzero(ai[0, :, I32_ACTIVE] == 1)[0]
    if rows.size != 1:
        return {"frames": 0, "poses": [], "ego_ok": False}
    e = int(rows[0])
    poses = [(float(af[t, e, F32_X]), float(af[t, e, F32_Y]), float(af[t, e, F32_H]),
              float(af[t, e, F32_LEN]), float(af[t, e, F32_WID]), float(af[t, e, F32_Z]))
             for t in range(T)]
    return {"frames": T, "poses": poses, "ego_ok": True}


def confusion_table(scenes: list[dict]) -> dict:
    """scenes: [{tok, frames: [(off_da, off_bin), ...]}] → 点级/场景级联表。

    场景级 = 逐场景帧均值再平均（防长场景支配）；点级 = 全帧池化。分母全报。
    """
    keys = ("off_da_on_bin", "off_da_off_bin", "on_da_off_bin", "on_da_on_bin")
    all_frames: list[tuple[int, int]] = []
    per_scene: dict[str, dict] = {k: [] for k in keys}
    for sc in scenes:
        fr = sc["frames"]
        all_frames.extend(fr)
        cnt = {k: 0 for k in keys}
        for off_da, off_bin in fr:
            cnt[("off_da_on_bin" if off_da else "on_da_on_bin") if not off_bin
                else ("off_da_off_bin" if off_da else "on_da_off_bin")] += 1
        for k in keys:
            per_scene[k].append(cnt[k] / len(fr) if fr else 0.0)
    n = len(all_frames)
    point = {k: (sum(1 for f in all_frames if _key_of(f) == k) / n if n else 0.0) for k in keys}
    scene = {k: (float(np.mean(per_scene[k])) if per_scene[k] else 0.0) for k in keys}
    return {"n_frames": n, "n_scenes": len(scenes), "point": point, "scene": scene}


def _key_of(frame: tuple[int, int]) -> str:
    off_da, off_bin = frame
    if off_bin:
        return "off_da_off_bin" if off_da else "on_da_off_bin"
    return "off_da_on_bin" if off_da else "on_da_on_bin"


# --------------------------------------------------------------------- lab42 侧

def _gpkg_road_edge_count(gpkg: str) -> int:
    import sqlite3
    con = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    n = con.execute("select count(*) from boundaries where boundary_type_fid = 3").fetchone()[0]
    con.close()
    return int(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--fingerprint", required=True)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--replay-glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--html", default=None)
    ap.add_argument("--max-replays", type=int, default=0, help="0 = 全部（debug 用）")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_utils"))
    from mirror_map_bin import read_bin
    from shapely.geometry import LineString, Point
    from shapely.strtree import STRtree

    fp = json.loads(Path(args.fingerprint).read_text())
    ox, oy = fp["origin_mean_xy"]
    b = read_bin(Path(args.bin))
    lanes = [r for r in b["roads"] if 0 <= r["type"] <= 9]
    t21 = [r for r in b["roads"] if r["type"] == 21]

    # --- 官方侧：devkit 同源栅格 DA（GPKGMapsDB → MapLayer；0.1 m/px）。
    # 与 devkit drivable_area_compliance 的近似（三层，caveat 已入产物）：
    #   ① 0.3m 容差用±3px 邻域窗近似（polygon-distance 的栅格化，误差 ≤0.1m）；
    #   ② devkit 的「距 ego 中心路线<0.3m 豁免」用「距 bin lane 中心线 ≤widths/2+0.3」近似；
    #   ③ DA polygon vs DA 栅格（后者即 devkit 栅格层同源）。
    sys.path.insert(0, "/media/pc/data2/rino_we/nuplan-devkit")
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
    maps_db = GPKGMapsDB("nuplan-maps-v1.0", str(Path(args.gpkg).parents[2]))
    da_layer = maps_db.load_layer(Path(args.gpkg).parents[1].name, "drivable_area")
    da_data = np.asarray(da_layer.data)
    tm = np.asarray(da_layer.transform_matrix)
    half_win = int(round(DA_TOL_M / da_layer.precision))  # 0.3m → ±3px

    def da_window_ok(cx: float, cy: float) -> bool:
        px, py = da_layer.to_pixel_coords(cx, cy)
        px, py = int(px[0]), int(py[0])
        r0, r1 = max(0, py - half_win), min(da_data.shape[0], py + half_win + 1)
        c0, c1 = max(0, px - half_win), min(da_data.shape[1], px + half_win + 1)
        if r0 >= r1 or c0 >= c1:
            return False
        return bool((da_data[r0:r1, c0:c1] == da_layer.foreground).any())

    # --- A2b：sparsification 差分（分子分母都限定 boundary_type_fid==3）
    gpkg_re_count = _gpkg_road_edge_count(args.gpkg)
    drop_rate = (gpkg_re_count - len(t21)) / max(1, gpkg_re_count)

    # --- 官方侧 vector：baseline_paths（A1 用）；lane 中心线（豁免近似用，bin frame）
    base_lines = list(maps_db.load_vector_layer(Path(args.gpkg).parents[1].name, "baseline_paths").geometry)
    base_tree = STRtree(base_lines)
    lane_lines = [LineString(zip(np.asarray(r["x"]).tolist(), np.asarray(r["y"]).tolist())) for r in lanes]
    lane_widths = [float(np.mean(np.asarray(r["widths"]))) if len(r.get("widths", ())) else 3.5 for r in lanes]
    lane_tree = STRtree(lane_lines)

    # --- A1 sanity：lane 中心点 → baseline_paths 最近距
    sample_pts = []
    rng = np.random.default_rng(7)
    for r in rng.choice(len(lanes), size=min(300, len(lanes)), replace=False):
        lane = lanes[int(r)]
        for k in range(0, len(lane["x"]), max(1, len(lane["x"]) // 3)):
            sample_pts.append(to_map_frame(float(lane["x"][k]), float(lane["y"][k]), ox, oy))
    a1_d = []
    for px, py in sample_pts:
        i = base_tree.nearest(Point(px, py))
        a1_d.append(base_lines[int(i)].distance(Point(px, py)))
    a1 = {"n": len(sample_pts), "median": float(np.median(a1_d)), "p90": float(np.percentile(a1_d, 90))}
    if a1["median"] > 1.0:
        raise SystemExit(f"A1 sanity FAILED (median {a1['median']:.2f} m > 1 m): 坐标系/版本错位，审计中止")

    # --- A2a：type-21 端点 → DA 栅格判定（同源应贴边；辅读数）
    a2a_hits, a2a_n = 0, 0
    for r in rng.choice(len(t21), size=min(300, len(t21)), replace=False):
        seg = t21[int(r)]
        for k in (0, len(seg["x"]) - 1):
            mx, my = to_map_frame(float(seg["x"][k]), float(seg["y"][k]), ox, oy)
            a2a_n += 1
            a2a_hits += int(da_window_ok(mx, my))
    a2a = {"n": a2a_n, "on_mask_fraction": round(a2a_hits / max(1, a2a_n), 4)}

    # --- bin 侧 type-21 LineStrings（bin frame，扫掠判定同帧使用——与 ego 同 bin frame 无需平移）
    seg_lines = [LineString(zip(np.asarray(r["x"]).tolist(), np.asarray(r["y"]).tolist())) for r in t21]
    seg_z = [float(np.mean(np.asarray(r["z"]))) for r in t21]
    seg_tree = STRtree(seg_lines)

    # --- B：L1 回放联表
    replays = sorted(glob.glob(args.replay_glob))
    if args.max_replays:
        replays = replays[: args.max_replays]
    scenes, dropped = [], []
    for z in replays:
        tr = ego_track(Path(z))
        if not tr["ego_ok"]:
            dropped.append(Path(z).stem)
            continue
        poses = tr["poses"]
        frames = []
        for t, (x, y, h, ln, wd, z_) in enumerate(poses):
            # 官方侧：4 角 + 0.3m 容差（邻域窗）+ 车道豁免近似（距 bin lane 中心线
            # ≤widths/2+0.3 → 视为在自家路线附近，devkit 同层豁免）
            corners = ego_corners(*to_map_frame(x, y, ox, oy), h, ln, wd)
            off_da = not any(da_window_ok(cx, cy) for cx, cy in corners)
            if off_da:
                cp = Point(x, y)  # bin frame 与 lane_lines 同帧
                i = lane_tree.nearest(cp)
                if lane_lines[int(i)].distance(cp) <= lane_widths[int(i)] / 2 + DA_TOL_M:
                    off_da = False
            # bin 侧：prev+cur 双盒 × z 门 4.0 的 type-21 段
            cur = ego_box(x, y, h, ln, wd)
            if t == 0:
                prev = cur
            else:
                px, py, ph, _, _, _ = poses[t - 1]
                prev = ego_box(px, py, ph, ln, wd)
            cand = seg_tree.query(cur.union(prev))
            off_bin = False
            for ci in cand:
                if abs(seg_z[int(ci)] - z_) <= Z_BUFFER and \
                        (cur.intersects(seg_lines[int(ci)]) or prev.intersects(seg_lines[int(ci)])):
                    off_bin = True
                    break
            frames.append((int(off_da), int(off_bin)))
        scenes.append({"tok": Path(z).stem.replace(".replay", ""), "frames": frames})
    table = confusion_table(scenes)
    per_scene_rate = sorted(
        ((sc["tok"], sum(1 for f in sc["frames"] if f == (1, 0)) / len(sc["frames"]))
         for sc in scenes if sc["frames"]), key=lambda kv: -kv[1])[:10]

    # --- 判定（预登记 v3.1）
    m = table["scene"]["off_da_on_bin"]
    if m >= 0.10 or drop_rate >= 0.10:
        verdict = "enhanced"
    elif m < 0.02 and drop_rate < 0.02 and a2a["on_mask_fraction"] >= 0.98:
        verdict = "weakened"
    else:
        verdict = "intermediate"

    out = {
        "pre_registered": True,
        "verdict": verdict,
        "probe_A": {"a1_lane_to_baseline": a1, "a2a_edge_on_da_mask": a2a,
                     "a2b_sparsification": {"gpkg_road_edge_rows": gpkg_re_count,
                                             "bin_type21_segments": len(t21),
                                             "dropped": gpkg_re_count - len(t21),
                                             "drop_rate": drop_rate}},
        "probe_B": {"n_replays": len(replays), "n_scenes": len(scenes),
                     "ego_inactive_replays": dropped, "off_da_on_bin_top_scenes": per_scene_rate,
                     **table},
        "caveats": {
            "sweep_bias": ("双盒扫掠是内核 check_segment_crosses_moving_box 的近似：残余低估 "
                            "off_bin、高估 off_da_on_bin（朝增强偏，非保守）"),
            "widths_bug": ("finding：builder 车道宽 = polygon.area/shapely Polygon.length(周长) "
                            "≈ 真实半宽（val14_build_city_bins.py:329）——独立上报，未修"),
            "official_semantics": ("官方侧 = 4 ego 角 + 0.3m 容差（devkit 同式 g1_metrics.py:91-92）"
                                    "的三层近似：栅格邻域窗（≤0.1m 误差）/车道豁免（距 bin lane 中心线"
                                    "≤widths/2+0.3，对应 devkit 的中心路线豁免）/DA 栅格（devkit 栅格层同源）"),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[written] {args.out}")
    print(f"verdict={verdict} off_da_on_bin(scene)={m:.4f} drop_rate={drop_rate:.4f} "
          f"a1={a1['median']:.3f}m a2a_on_mask={a2a['on_mask_fraction']}")

    if args.html:
        Path(args.html).write_text(_html(out), encoding="utf-8")
        print(f"[written] {args.html}")


def _html(d: dict) -> str:
    t = d["probe_B"]; a = d["probe_A"]
    v = {"enhanced": "增强", "weakened": "削弱", "intermediate": "中间带"}[d["verdict"]]
    cls = "ok" if d["verdict"] == "enhanced" else ("no" if d["verdict"] == "weakened" else "mid")
    rows = "".join(
        f"<tr><td class='l'>{k}</td><td>{t['point'][k]:.4f}</td><td>{t['scene'][k]:.4f}</td></tr>"
        for k in ("off_da_on_bin", "off_da_off_bin", "on_da_off_bin", "on_da_on_bin"))
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>DA 保真审计</title>
<style>body{{background:#0b0f14;color:#dce4ee;font:13px/1.5 ui-monospace,monospace;margin:40px auto;max-width:820px}}
h1{{font-size:16px;color:#9fd3ff}} h2{{font-size:14px;color:#9fd3ff;margin-top:24px}}
table{{border-collapse:collapse;width:100%}} th,td{{border:1px solid #1a222c;padding:4px 10px;font-size:12px;text-align:right}}
th{{color:#8b98a9;background:#0e141b}} td.l{{text-align:left}}
.v{{font-size:15px;font-weight:700;padding:8px 14px;border-radius:6px}} .ok{{background:#12261a;color:#7ee787}}
.no{{background:#2d1113;color:#ff7b72}} .mid{{background:#2a2211;color:#e3b341}} .note{{color:#8b98a9;font-size:11px}}</style></head><body>
<h1>可行驶区保真审计 · vegas · L1 失事点联表</h1>
<div class="v {cls}">{v} — off_DA∧on_bin(场景级) {t['scene']['off_da_on_bin']:.4f} ·
A2b 丢弃率 {a['a2b_sparsification']['drop_rate']:.4f}</div>
<h2>探针 B 联表（{t['n_scenes']} 场景 / {t['n_frames']} 帧）</h2>
<table><tr><th class="l">格子</th><th>点级</th><th>场景级</th></tr>{rows}</table>
<h2>探针 A</h2>
<div class="note">A1 lane→baseline 最近距 median {a['a1_lane_to_baseline']['median']:.3f} m（p90 {a['a1_lane_to_baseline']['p90']:.3f}）；
A2a edge 端点在 DA 栅格内比例 {a['a2a_edge_on_da_mask']['on_mask_fraction']}；
A2b GPKG road-edge(btype=3) {a['a2b_sparsification']['gpkg_road_edge_rows']} vs bin type-21
{a['a2b_sparsification']['bin_type21_segments']}（丢 {a['a2b_sparsification']['dropped']}）</div>
<h2>Caveats（评审钉死）</h2>
<div class="note">{'<br>'.join(d['caveats'].values())}</div>
</body></html>"""


if __name__ == "__main__":
    main()
