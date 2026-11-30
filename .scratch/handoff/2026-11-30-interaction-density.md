# 交接 · 2026-11-30 · 交互密度假说诊断（三道门）

## 问题 / 共识范围

L3 系微调的 val14 行进缺口与训练剂量无关（L3S 四臂卡住集 97% 重合，a0c1b27）；STATE.md owner ④
线索 1 =「整城 bin 训练对手太稀 → 让行/协商没学到」。本轮只做假说检验（诊断），修复臂立项留给
owner ④ 裁决。提案：`.scratch/proposals/interaction-density-proposal.md`。

## 路线（实现者）+ 评审结论（评审者）

- 门 1 v1 双 refine：council-deepseek（A∧B 套套逻辑 / 谓词口径 / 一侧门 / ego 动静混淆，存档
  `.scratch/proposals/interaction-density-review-deepseek.md`）、council-glm（B 参照组错位 /
  ctrl 名实不符 / INVALID 哨兵 / 门简化 / 真实回放 smoke，存档 `-review-glm.md`）。
- v2 处置：ctrl 重定义（L3 失败但推进，24 个）+ 主读数 t=0 + B 撤出判定门 + 三态真值表 →
  deepseek 确认 **approve**（1 必须：谓词 chunk 来源写明；2 建议已落）。
- 门 2 中的 delta 评审（谓词 v3）：deepseek **refine**（类型混杂）→ 实测发现 type 位对 cosim
  伙伴不可信（`c_set_agent_states` 无 type 参数、planner.py:512 解包 tp 但 :515 不传、槽 type 停留
  spawn 默认 VEHICLE=1，drive.h:3134）→ 诚实降级为 all 口径 + type_caveat（方向稳健性推论）。

## 实现与测试（红→绿路径）

- `scripts/t7_density_diag.py` + `tests/unit_tests/test_t7_density_diag.py`（8 测试，先红
  [模块不存在] 后绿；单测 437 全绿）。
- 实现中 smoke 测试抓住**第三次 obs 列语义翻车**：val14 cosim 回放对手槽 active=0/removed=1
  （planner.py:499「never simulated here」），谓词 v3 = sim_valid + 非 FAR_AWAY(1e6) + 非 ego；
  ego = 唯一 active 行（不假设索引 0）。
- 产物：`artifacts/t7-realmaps-local/density_diag.json`（预登记判定 + 分母 + 分组规则 +
  verification 附录）+ `density_diag.html`（可视化）。

## 验证者结论（原文要点，council-minimax，fresh context）

- 重跑产物与留档 **逐字节一致**；U/p/Cliff's δ 从 per-replay dump 手工独立复算吻合
  （scipy 连续性校正 + 平局校正的 p=0.074 得以复现）。
- 独立发现（已落产物 verification.p_fragility_caveat）：p 在 0.05 边界脆弱——3 个 ctrl 回放
  各有 ~2 个 agent 恰在 50m 精确边界，float32/float64 舍入翻动它们（U 512.5→494.5，
  p 0.075→0.047）；**方向（stuck≤ctrl）不变，预登记判定 weakened 稳健**（中性档需要方向正，
  不受 p 摆动影响）。
- 批评（接受）：JSON 只暴露聚合、无 per-replay 明细——下版应随附 CSV（本次原始 dump 在
  /tmp/density_verify_dump.csv，已过易失期不入档）。

## 读数与结论（带分母与口径）

- 主读数 t=0 ego 50m 邻居数（all tracked objects，检验单位 = episode）：
  **stuck57 p50=39.0（p25/75 20/58）< ctrl24 p50=45.5（35/63）**；bothstuck95 p50=39.0；
  U=512.5，p=0.075，方向 stuck≤ctrl，Cliff's δ=−0.25；t0 速度 stuck 5.2 vs ctrl 6.8 m/s。
- 类型内（描述性，n≤10）方向一致：红绿灯起步 26.0 vs 38.5、pickup/dropoff 34 vs 45、
  high_magnitude_speed 47 vs 41.5（唯二 ctrl 对照的类型里只有一个反向）。
- **verdict = 假说削弱（weakened）**：「卡住 = 起点交互压力更高」在评测侧不成立且方向反；
  卡住的红绿灯场景起点反而更空旷（26 vs 38.5）。措辞边界：t0 密度是 nuPlan 场景属性（对
  E3/L3 同场景为常量），削弱 ≠ 证明训练密度无关——它只否定了「卡住场景高密度压住」这条
  机制；「训练分布错位 → 整体保守化」（t0 速度更低 + 上轮安全三项反超）仍是活假说。

## 与北向目标的关系（偏差审计三问）

1. 这一步服务什么：owner ④ 两条线索的优先级排序——线索 1（交互密度）按预登记门**转弱**，
   资源应转线索 2（整城 bin 可行驶区保真审计）或「保守化」（奖励/熵轴）假设。
2. 对北极星的影响：val14 SOTA 路线上，「修 L3 行进」的处方从「提密度/簇 bin」转向——
   下一候选是可行驶区审计（owner ④ 线索 2）或直接对保守化下药（progress/熵剂量在 L3S 已试，
   无效；需要结构性手段）。
3. 没做什么：未量训练侧实际密度（训练不留回放）；未做修复臂（AOI 簇 bin 可行性只在提案
   里陈述）；TT-2b --guard-fail skip 仍在 owner 门。
