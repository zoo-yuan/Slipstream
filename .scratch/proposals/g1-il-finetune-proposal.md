# 提案：G1 Apollo IL 微调（北极星②破局第一步）

状态：Gate 1（提案，只读调研完成）
作者：agent（自主裁决权内，2026-11-20）
动机锚点：冻结袋诊断闭环（2026-11-19）——CARLA policy 零样本在真实临沂路保守瘫痪（route_progress 0.08-0.10，5/10 袋冻结；真因=OOD obs，非路线/非碰撞恐惧）。owner 验收红线「保守瘫痪不可接受」。

## 路线裁决（为什么是 IL-first）

1. **奖励微调不可行**：真实路 reward 信号来自 Apollo 回放，无法闭环试错（非反应式环境）；RL-on-logs 无探索语义。
2. **BC/IL 是域移标准解**：G1 bins 的 log_trajectory（安全员真实驾驶）天然监督信号，move_expert 通道原生支持 replay 训练（drive.h SIMULATION_MODE_REPLAY）。
3. **FAQ Q3 裁决沿用**：Apollo 测试优先、IL 本就 deferred——现在是解冻时刻（域移证据在案）。

## 方案（最小可行）

- **数据**：现有 10 袋 typed bins（143车+31骑+4人+216锥桶/袋 语义已正源化）；后续扩 124 袋。
- **训练**：E3 v5 基座 ckpt 起，behavior cloning（监督 = bin log_trajectory 的 move_expert 动作），小 LR（1e-5 级）短程（防灾难遗忘）。冻结 backbone 末层微调 vs 全网低 LR，两臂对比。
- **回归防线**：每步检查点同步跑 CARLA clean/mix face（n200）——**mix face 不低于 E3 基线 −5%** 才算通过（防真实路学会的同时仿真域退化）。
- **验收读数**：G1 10 袋 route_progress（基线 E3 0.091）目标 ≥0.3；冻结袋 5→≤2。

## 风险与对策

| 风险 | 对策 |
|---|---|
| 10 袋数据量不足过拟合 | 强正则+早停；124 袋扩容在案 |
| 仿真域灾难遗忘 | mix face 门禁（上表）|
| Apollo 安全员行为含接管噪声 | 停车袋（3 个）已甄别剔除选项 |

## 三门计划

Gate 1（本文）→ Gate 2：council-deepseek/glm 评审（重点：BC 目标函数形式/MRP 动作离散空间对齐/回归门禁阈值）→ Gate 3：worktree 实现（scripts/il_finetune.py + t3_sweep 集成 arm）+ 红绿测试 + minimax 新鲜语境验证。
