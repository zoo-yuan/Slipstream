# 评审 · council-glm（v1，2026-11-30）

裁决：**refine**

核验记录：卡住组 57 回放实在 `artifacts/val14-scn-gallery/replays/`（数了 57 ✓）、非卡住组 /tmp/nons_replays 共 119 ✓；指标 A 列语义属实（agent_f32 col0/1 = sim_x/y、agent_i32 col3 = active_agent，`pufferlib/ocean/drive/constants.h:428-431`；EGO_IDX=0 见 :161）。

## 逐条（原文要点）

**① 量什么-指标 B + 判定规则 B 子句——参照组错位（最重）。**
「CARLA 8 城」不是「E3 训练分布」：E3 是 carla binaries + config 默认 `num_agents: 1024`、每 env 1–150（pufferlib/config/puffer_drive.yaml:43-46, 262-264）；12×80 的 bins_mix12 是 L3 微调自己的池（t3_sweep.py:287-294）。÷5 门比较的是 L3 池的两半（同为 80/env），从未量「E3 原始曝光」。改法：B 加第三组 = E3 真实配置名义密度（carla bins lane_count + E3 实际 num_agents，实现前先钉死），判定参照换 E3；否则把 B 降级为背景读数、撤出门。

**② 指标 A 分母行——「非卡住组」名实不符。**
「非『纯丢行进』者」含 95 个 both-stuck（L3 卡、基线也卡；L3 卡住 152 = 纯丢 57 + 双卡 95）。含双卡抬高对照组密度，可制造假「假说削弱」。改法：对照组钉死「L3 失败且 making=1 且 progress≥0.5」，双卡单独计数不入组；membership 规则写进 JSON（CLI 只给 --stuck-list，非卡住组靠「目录剩下的」隐式定义，不可复算）。

**③ 指标 A INVALID 过滤——哨兵值写错。**
INVALID_POSITION = -10000.0f（constants.h:160）。|x|<9999 碰巧滤得掉 -10000 但会静默裁掉 |x|≥9999 的合法远 agent。改：逐轴 `x > -9999`，引 constants.h。

**④ 判定规则——门槛自由度过剩。**
三半径 × 2-of-3 × 1.5× × U 检验四重条件不可解释。简化：预登记主半径 50m + U 检验 p<0.05 作门；30/80 附表；1.5× 降为效应量报告。

**⑤ 产物-测试——合成测试钉不住真实列语义。**
全手搓数组只防内部 bug，防不了真实 replay 列语义错位（本仓「obs 列语义第二次翻车」教训）。补真实回放 smoke 断言（红绿灯起步场景 density_50 > 0）。

可删：2-of-3 半径规则、1.5× 门、原 ÷5 门（被①替换）。

## 最可能「看似合理但错」的一点

B 拿 L3 自己微调池的 CARLA 半边充当「E3 训练分布」参照——÷5 门测的是两半池子的地图大小差，不是「微调曝光 ≪ E3 原始曝光」这个遗忘因果量。
