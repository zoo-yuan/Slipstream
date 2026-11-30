# 门 1 提案 v2 · 交互密度假说诊断（2026-11-30 会战，双评审 refine 后修订）

> v1 评审：council-deepseek（refine：A∧B 套套逻辑 / 谓词口径 / 一侧门 / ego 动静混淆）、
> council-glm（refine：B 参照组错位 / 对照组名实不符 / INVALID 哨兵 / 门简化 / 真实回放 smoke）。
> v2 已全部吸收；v1 存 `.scratch/proposal-interaction-density.v1.md` 备查。

## 问题与共识范围（不变）

检验「L3 系微调 val14 行进缺口 = 训练对手密度太稀（让行/协商没学到）」假说。只诊断不修复；修复臂（AOI 簇 bin）立项 = 本读数 + owner ④。

## 分母（先量，实测 2026-11-30）

L3 失败回放 176 个（score<0.9 留档）分组：
- **stuck57**：L3 卡（making=0 或 prog<0.5）且 E3 推进——57 个 ✓（交互类 31：红绿灯×10、pickup/dropoff×7、near_multiple_vehicles×4 等）
- **ctrl24**：L3 失败**但推进**（making=1 且 prog≥0.5；失败因碰撞/出界）——24 个（交互类 13）
- **bothstuck95**：L3 卡且 E3 也卡——95 个（交互类 67；本就难的场景，单独描述不入检验）
- v1 的「非卡住 119」名实不符（glm ②），废除；ctrl/bothstuck membership 由 per_scenario 表可复算，规则写进产物 JSON `group_rule`。

## 量什么（v2）

**指标 A0（主读数）：t=0 邻居密度 density_50@t0**
- 定义：回放第 0 帧，ego（agent 索引 0）中心 50m 欧氏圆内满足谓词的 agent 计数。
- **为什么 t=0**（deepseek ④）：卡住组 ego 全程停在密集起点、ctrl ego 开出密集区，帧均值差被「是否移动」混杂；t=0 时 ego 未动，量的是**起点交互压力**，与 ego 后续行为无关。
- 谓词（v3，2026-11-30 门 2 实现中发现列语义模式翻转，第三次 obs 列语义翻车）：
  **val14 cosim 回放的对手槽不满足 gigaflow 语义**——实测 57 个回放全部：对手行（slots 1..）
  `sim_valid=1、active_agent=0、removed=1`（连 ego 也 removed=1）；C 源引证：
  `pufferlib/ocean/cosim/nuplan/planner.py:499`「background (slots 1..): streamed from nuPlan,
  never simulated here」+ `drive.h:196`（cosim_partner_slots = 外部仿真拥有的静态槽）+
  `env_binding.h` 转储（col2=sim_valid/col3=active/col5=removed）。
  **cosim 谓词（本脚本唯一数据源）**：非 FAR_AWAY 停车槽（`|agent_f32[t,j,0]|、|agent_f32[t,j,1]| < 9e5`，
  FAR_AWAY=1e6，`nuplan_bridge.py`）且 `agent_i32[t,j,2]==1`（sim_valid）且 j ≠ ego_idx。
  **ego 定位**：唯一 `agent_i32[t,*,3]==1` 的行（不假设索引 0——TT-2b col7 教训；cosim 只有
  policy agent 一个 active）；0 个或 >1 个 → 剔除记名。
  gigaflow 谓词（active==1 && removed==0 && 非未创建槽）保留为独立函数但本诊断不用（数据源
  是 val14 回放）。坐标/长度读 agent_f32，标志读 agent_i32，混 chunk 由形状断言拦截。

**指标 A1（副读数，附表）：episode 帧均值密度（r=30/50/80）**
- 同谓词；敏感性 + 描述用，不进门（glm ④ 简化）。

**指标 B（背景读数，撤出判定门——deepseek ①③ / glm ①）**
- 名义 agents/lane（read_bin 车道数）分 CARLA mirror bin 8 / nuPlan 整城 4 报，标注 `role: "background_only"`。v1 的 ÷5 门废除：B 是 bin 粒度伪影 + v1 参照组错位（E3 训练分布是 carla config num_agents 1024/每 env 1–150，非 80；两半都是 L3 自己的池）。
- **训练侧实际密度**（真正该量的）：需训练回放留档（训练不存回放）——记入「下一步」，不在本轮。

## 判定规则（v2，单一主门 + 三态真值表）

主门：**A0 的 stuck57 vs ctrl24，Mann-Whitney U 双侧检验**（检验单位 = episode）。
- **增强**：p < 0.05 且方向正（卡住组 t0 密度中位数 > 对照组）。**caveat（deepseek 确认评审建议 3，必须随读数输出）：增强 = 与训练密度致因「一致」，非「证据」；场景类型构成仅描述、类型内 n≤3 无统计力；t0 密度是 nuPlan 场景属性（对 E3/L3 同场景为常量），不可单独作因果。**
- **削弱**：p ≥ 0.05 或方向反。→ 线索 1 转弱，资源转线索 2（可行驶区保真审计）。
- **中性（附条件增强）**：0.05 ≤ p < 0.2 且方向正 → 报告但不立项，owner 裁决。
- 效应量报中位数比 + Cliff's delta（报告用，不进门）。预登记 `pre_registered: true`。
- 混杂控制（描述层）：两组 scenario_type 构成表 + 类型内卡住/对照密度对比表（红绿灯 10v2、pickup 7v3 等 n 小，只描述不检验）；ego t=0 速度分布两组对照（排除「卡住组起点本来就在堵死路口」的另一解释——若两组 t0 密度无差而卡住组 t0 速度低，假说转弱）。

## 产物（v2）

`scripts/t7_density_diag.py`：
- CLI：`--stuck-dir <dir> --ctrl-list <file> --all-dir <dir> --bins-dir <dir> --num-agents 80 --out <json>`（全参数化；ctrl 由清单显式给出，不用「目录剩下的」隐式定义——glm ②）。
- 输出 `artifacts/t7-realmaps-local/density_diag.json`：
```
{pre_registered: true, group_rule: {...},
 groups: {stuck57: {n, density50_t0: {p25,p50,p75}, density_ep_mean: {...×3r}, t0_speed: {...}, frames: {...}},
          ctrl24: {...}, bothstuck95: {...}},
 mannwhitney_t0_50m: {u, p, direction, cliffs_delta},
 by_type: {type: {stuck_n, ctrl_n, stuck_t0_p50, ctrl_t0_p50}},
 type_composition: {stuck57: {...}, ctrl24: {...}},
 static: {role: "background_only", per_bin: [...], caveat: "名义密度上界近似，不参与判定"},
 ego_inactive_replays: [...]}
```
- 测试 `tests/unit_tests/test_t7_density_diag.py`（先红后绿）：
  1. 合成：2 非 ego（50m 内/外各 1）+ 1 个未创建槽（0,0,len=0）+ ego → density_50 == 1.0，density_30 == 0.0；**误用 i32 坐标（把标志 chunk 当坐标读）时必须 fail**（deepseek 确认评审必须项）；
  2. 近处 agent removed（col5=1）→ 不计；
  3. 近处 agent active=0 → 不计；
  4. ego 索引 0 自身不计；
  5. episode 均值：帧 [1,0] → 0.5；
  6. **真实回放 smoke**（glm ⑤）：取 stuck57 里一个红绿灯起步场景回放，断言 density_50@t0 > 0（防列语义错位——本仓 obs 列语义已翻车两次）。

## 失败模式（v2 更新）

1. 跨 agent 聚合陷阱：只以 ego 为圆心，测试 4 钉死（不变）。
2. 选择偏置：三组同在 L3 失败集内；ctrl 限定「推进」消除构造性密度差的主渠道；类型构成表 + 类型内描述控制残余混杂（deepseek ① 吸收后 A0@t0 的构造性来源只剩「类型分布」，已透明化）。
3. 半径敏感性：主门只用 50m@t0；30/80 入附表（glm ④）。
4. 因果跳跃：A0 支持 ≠ 证明「训练密度致因」（训练侧实际密度缺测）；结论措辞锁定「假说增强/削弱/中性」，禁「证实」。
5. ego 识别：首帧非 active 剔除记名（不变）。
6. **t0 特有**：第 0 帧可能是 spawn 过渡帧（agent 尚未入 sim）——附表报 t∈{0,1,2,3} 前四帧密度，若 t0 与 t1-3 差异大则以 t1 为主读数重判（预登记的备用规则）。

## 前置条件（不变 + 更新）

57 卡住 ✓、119 失败回放已固化 `artifacts/val14-scn-gallery/replays_nons/` ✓（ctrl24/bothstuck95 由 per_scenario 表从 119 中复算）、bin read_bin ✓。

## 修复臂（可行性陈述，不变）

AOI 簇 bin（cluster_bags 先例）；提 num_agents VRAM 不可行。立项待 owner ④。
