# 交接 · 2026-11-30 夜 · 可行驶区保真审计（三道门）+ L4 排练配比臂

## 问题 / 共识范围

线索 2（STATE.md owner ④：整城 bin 可行驶区与 nuPlan DA 错位 → L 系 DA 合规崩
L1 0.44 vs E3 0.86）。上仗（b5b324c）交互密度 weakened 后资源转此。提案
`.scratch/proposals/da-fidelity-proposal.md`（v1→v3.1 四轮评审）。

## 路线（实现者）+ 评审结论（评审者）

- v1 双 refine：deepseek（探针错层：内核 offroad = ego 盒跨 type-21 折线 drive.h:4202 非
  lane±width 管；widths=area/perimeter 半宽 bug；四角粗；API 派生层；阈值盲区——存档
  `da-fidelity-review-deepseek.md`）、glm（center 重言式：baseline_paths 逐字拷贝+纯平移+
  0.5m 注册守卫；欠度：失事点双判定才对 L1/E3 差分有解释力；可删项——存档
  `da-fidelity-review-glm.md`）。
- v2 双探针 → deepseek 二轮 refine（包络代理仍错层 + A2 近重言式对 sparsification 幸存者
  偏差盲 + 官方侧语义未对齐）→ v3（离线重放双盒扫掠 + sparsification 差分 + 4 角 0.3m 容差）
  → deepseek 三轮 refine（静态无扫掠偏置方向未披露 + z 门 2m≠Z_BUFFER 4.0 + A2b 分母须
  boundary_type_fid==3）→ v3.1 → **approve**（四轮收敛）。

## 实现与测试（红→绿路径）

- `scripts/t7_da_audit2.py` + `tests/unit_tests/test_t7_da_audit2.py`（6 测试先红后绿 +
  shapely importorskip；单测 443 全绿）。
- 实现要点：官方侧 = GPKGMapsDB 栅格 DA（devkit 同源，0.1m/px）+ 4 ego 角 ±0.3m 邻域窗 +
  车道豁免近似（三层近似入 caveat）；bin 侧 = prev+cur 双盒 × type-21 段（z 门 Z_BUFFER=4.0，
  check_segment_crosses_moving_box 的逐帧近似）。
- 跑在 lab42 daudit lane（vegas bin + fingerprint origin + GPKG 9.15.1915 + L1 失败回放 242）。

## 读数（分母与口径全报）

**探针 A（几何/抽稀——干净否定）**
- A1：bin lane 中心 → baseline_paths 最近距 median **0.00001 m**（坐标系完美对齐）；
- A2a：type-21 端点在 DA 栅格内比例 **1.0**（100%）；
- A2b：GPKG road-edge（btype==3）9391 = bin type-21 9391——**零丢弃**（v1 粗差分 22.3%
  是分母含非 road-edge 类的伪影，deepseek F3 修正后归零）。

**探针 B（L1 失事点联表，242 场景 / 36116 帧，ego 全有效）**
- **off_DA∧on_bin = 0.0790**（官方判出界、bin 未触路沿线）——中间带（预登记 0.02-0.10）；
- **off_DA∧off_bin = 0.0000（零）**——L1 从不在「bin 也判出界」处走；
- on_DA∧off_bin = 0.2326（贴 bin 边界线但官方判在 DA 内——DA 含路肩比 bin 路面宽）；
- on_DA∧on_bin = 0.6884。

**E3 对照组（验证者指出的最小补强，同口径 167 失败回放）**
- **E3 off_DA∧on_bin = 0.0036 vs L1 0.0790 = 22×**（两组同为失败集，选择偏差同构、差分干净）。
- 判读：L1 特异的「按 bin 世界观出界」真实且强——**L1 的越界不是执行失误（明知故走），
  是 bin 教的路面与官方 DA 的 7.9% 真实失配**（出界集中在「无 type-21 路沿线的开阔区」
  ——若路沿线都在 DA 内，出 DA 帧本应先触线落 off_bin 格，实测相反，与验证者 (b) 张力一致）。

## 验证者结论（原文要点，council-minimax，fresh）

- 算术/自洽/排序**未发现不一致**；verdict（intermediate）与读数自洽。
- 三处「声称 vs 实现」张力（已吸收）：
  (a) 「bin 可行驶区」实为路沿线接触测试（非路面多边形）；
  (b) 零格 + a2a=1.0 的组合 ⇒ 出 DA 帧在无路沿线区（路口/开阔区）——真发现；
  (c) 官方 DA 合规是「任一帧出界即 0」二值指标，8% 帧级足以打崩场景分；且缺 E3 对照时
  7.9% 无法归因——**E3 对照已补**（0.36%）。
- 「当赢」：判 bin 路沿几何同源性（A 探针）干净有效；「当输」：无多边形 bin + 二值指标 +
  失败子集分母下，联表单独无因果承载力——**差分后才有**。

## 判定与对 owner ④ 的输入

- 按预登记字面：verdict = **intermediate**（7.9% 在 0.02-0.10 带内；不挪门）。
- **差分证据（E3 22×）支持「增强」**：bin 路面在 DA 外的区域（~7.9% 的 L1 出界帧）真实
  存在且 L1 特异——但 A 探针否定「错位/抽稀」机理，失配形态 = **bin 路面 ⊄ DA 的局部**
  （车道/connector 在 DA 外的开口区，非平移/缩放错位）。修复方向（若 owner 立项）：
  bin 侧补 DA 裁剪（build 时用 DA polygon 约束车道可走区）而非重建坐标系。

## 平行线 A：L4 排练配比臂（GPU1）

- RM_mix_ft_n8（mix16n8 = 8 CARLA + 4 nuPlan + 4 dup、16x80、lr 2.5e-4、180M）训练完成
  （21:06→~21:40，ret −0.41/prog 0.134 vs L3S 同期更优迹象）；val14 首发撞
  `NUPLAN_VAL_DB_DIR` 默认值不含版本子串（val_good→devkit ValueError），已钉成 extracted
  实证路径重发（pid l4val14），表 ~01:35 落地——**读数未并入本交接，见下会话**。

## 与北向目标的关系（偏差审计三问）

1. 服务什么：owner ④ 两线索的裁决——线索 2 的「几何错位/抽稀」机理**否定**（A 全绿+零丢弃），
   「bin 路面超出 DA」的局部失配**确认**（L1 特异 22× 差分）。
2. 对北极星：val14 SOTA 路线的下一个处方候选浮出——bin 侧 DA 裁剪（训练面与官方判定
   对齐）+ L4 的 nuPlan 曝光数据（两路并行验证「数据侧 vs 几何侧」）。
3. 没做什么：E3 对照只跑了 vegas；未做修复臂（bin DA 裁剪重建）；L4 读数未收（在途）。
