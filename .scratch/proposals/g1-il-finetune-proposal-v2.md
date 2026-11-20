# IL 微调 v2（终稿，吸收 deepseek B1-B6 + glm S1/S5 + A/B 判决）

状态：Gate 2 已过（双评审修正全吸收；S1 零训练假设已被 A/B 否决：mode 0.102 vs mean 0.091，冻结未解冻，表征 OOD 确证）

## 设计（v1→v2 变化标注）

1. **打标器（新建，B1/P3 吸收）**：G1 bin log_trajectory 200 帧@10Hz 位姿 → Savitzky-Golay（窗 11, 阶 3）平滑 → 三阶差分连续 jerk（纵/横）→ **软标签**：12 类 jerk 网格（JERK_LONG{-15,-4,0,4}×JERK_LAT{-2,0,2}，constants.h:142-146，glm P2 修正）按最近两档距离加权（S5 的 snapping 偏差缓解）。
2. **BC 循环（新建，B6 吸收）**：scripts/il_bc_train.py——不走 pufferl PPO loss；从 replay 模式 env 逐帧采 obs（与 G1 评测同分布），policy(obs) → soft-CE。ego 帧只（约 2000 样本）。
3. **单臂（S4 吸收）**：全网 LR 1e-5（砍冻 backbone 臂——2000 样本无统计力分臂；冻结表征=保留病灶先验判死）。
4. **门禁（B4 吸收）**：CARLA clean n200 每 100 step 快检 + 终检 mix n200；**绝对阈值 mix ≥ 4.38**（E3 4.61−5%）；两门冲突风险已知（BC 窄化 vs CARLA 保持）——若撞墙以「G1 解冻但 CARLA 跌破」为有效结论记录，不视为实验失败。
5. **验收**：G1 10 袋 route_progress（mode 解码）≥0.2；冻结袋 ≤3。

## 明确承认的局限（v3 备忘）
- teacher-forced obs 无 DAgger（B5）：闭环偏移未修，v2 只验证「表征可修复」
- 2000 样本过拟合风险：强早停（门禁驱动）
- CARLA obs 流形对照缺失（capture 配置泥潭×2 止损）：IL 后若解冻即间接证明可修复性

## 产物
- scripts/il_bc_train.py + tests/unit_tests/test_il_labeler.py（红→绿）
- artifacts/g1/il_bc/{labeler_stats.json, train_log.csv, ckpt/}
- G1 重评（mode）+ CARLA 门禁 JSON
