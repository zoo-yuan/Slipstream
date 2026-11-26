# ADR-0012: G1 临沂零样本评测的七个管线缺陷与「保守瘫痪」裁决撤销

状态：已裁决（2026-11-27；一手来源 = E3v7 replay 逐帧分析、单 env 直接实测、修复后重测 + 独立验证）

## 背景

2026-11-19/21 的 G1 读数「E3 在临沂 ego 近冻结、route_progress≈0.10」被裁为「域外 obs → 保守瘫痪」，
并据此启动 IL-BC 战役、得出「需要 124+ 袋真实数据」的结论。2026-11-26 夜对该读数做三门复核，发现
**读数本身由评测管线的缺陷产生**，裁决不成立。

## 缺陷清单（全部一手实测，修复见 `scripts/g1_eval.py` v8 / `scripts/g1_eval_run.py` / `scripts/g1_metrics.py`）

| # | 缺陷 | 证据 | 处置 |
|---|---|---|---|
| ① | ego 初速没从 log 种入（6/7 袋 ≈0，log 4–9.5 m/s） | 单 env 零动作首步位移 0.038m（应 1.9m@dt=0.3） | reset 后 `set_agent_states(idx=0)` + `recompute_observations()`；内核侧根因另立票 |
| ② | 后车按 log 不减速 → 5–8 步内追尾 → `collision_behavior=stop` 锁死 | 3046：t=5 OBB 重叠，速度恒 0，`episode_metrics.csv` collision_rate=1.0 | `collision/offroad_behavior=ignore`，碰撞由后处理按 devkit 规则判有责 |
| ③ | 退化路线（2 点、0–1m）的 ego 第 1 步被内核退役 | drive.h `generate_new_goals_from_route`：剩余 ≤ goal_radius 即退役 | 判 `degenerate_route` 无效、单列计数；不进驾驶指标分母 |
| ④ | dt=0.0667（benchmark 顶层默认）≠ log 0.1s/帧 | resolved_benchmark.yaml:57；200 步只仿真 13.3s | `env.dt=0.1` |
| ⑤ | progress = 弧长比，重生传送计入（3016=345.07） | g1_eval.py 旧 `evaluate_replay` | 改为 devkit「沿专家路线进度」 |
| ⑥ | 「无碰撞」读的是 replay 逐帧 reward 分解（自带记账缺口） | 与 episode_metrics.csv 矛盾 | 权威记录 = 内核 episode 级账本 |
| ⑦ | Apollo 车辆与 ego 全被写成 UNKNOWN(0)（内核 VEHICLE=1） | 独立验证者：类型直方图 {0,2,3} 无 1 | `g1_bag_to_scenario.py` 类型修正；v9 场景=v7 只改类型 |

## 裁决

1. **撤销**「E3 在临沂保守瘫痪 = OOD obs」及「IL/微调必要性 +1」「需 124+ 袋才能起步」的结论——它们建立在被
   ①–⑦ 污染的读数上。v1–v7 全部 G1 结果文件已在 `artifacts/g1/VOID.json` 标 void。
2. 修复后的读数（E3，10 袋、7 有效、3 退化路线）：沿专家路线进度 **0.84**、行进 1.0、限速 1.0、方向 1.0、
   可行驶区 1.0（offroad 帧 0）、有责碰撞无事件、舒适 0.857（6/7）。5/7 袋 ego 在第 44–90 帧**提前到达**
   log 终点 10m 内被内核退役。**E3 在临沂把安全员的路线开完了。**
3. 口径注脚（写进每个读数）：TTC 无法从 replay 契约精确移植（恒 None）→ G1 **不出综合分**；3002 袋 ego 中途
   驶离路线 31.85m 而投影进度仍 0.913（投影式进度的固有局限）→ 7 个有效袋里 6 个真沿线；策略在非原生
   dt（0.1，训练 0.3）下运行，与 CARLA 门禁（0.0667）同一约定。
4. 独立验证（evidence-auditor，fresh context，自写重算脚本）：重跑 10/10 逐袋零差异、replay 逐字节相同；
   首步闸门/进度/碰撞 7/7 与公开表相等；另 5 项指标未独立重算（部分一致）。

## 影响

- IL-BC 战役的前提（「策略在临沂瘫痪」）不成立；其「标签 73.5% 单一动作类」结论独立成立。
- G1 读数的分母口径：先报 n_valid/n_total 与无效类计数，再报指标；样本 ≤7 袋时只报逐袋。
- 后续任何「域差距」主张必须先过 harness 闸门（resolved dt / 行为 / 初速位移比 / 类型直方图）。
