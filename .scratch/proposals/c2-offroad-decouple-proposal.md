# 提案 v2 · C2：offroad_behavior 解耦（训练语义对齐官方打分语义）

日期：2026-12-01（夜） · 状态：v2（吸收 glm 4 条 + minimax 11 条；双评审 refine 必修全落）
v1→v2 变更：reward_offroad 更正 U(2,3) 均值 2.5（非 3.0）；判定树重构（互斥三档 +
同池锚统一 + DA 门 0.92）；§0 去夸大（DA 边已在 C1 obs+reward，C2 delta = 仅 latch）；
新增机理段（mask 删除 = 保守化机理）与对齐论证（官方 255 本就 ignore 执法）；无害门
评测语义对称化（双面 CLI override）；蹭栏监控仪器改回放 per-frame off_bin（二值
offroad_rate 欠分辨废弃）；门③审计降条件项；归因表述诚实化（C2 只分解 latch 轴）。

## 0. 问题 / 单变量的真实内容（v2 去夸大）

C1 大结果（ADR-0015）：DA 裁剪机制全过但 making 0.6863（L 系最差）。C2 = **仅改
`env.offroad_behavior: stop → ignore`**（臂定义 1 键 diff；bin/池/评测口径全不变）。
准确表述：DA 边（type-21 栅栏）**已在 C1 的 obs 与 reward 里**——C2 的实际 delta 只有
latch（stopped=1 → 运动清零 → rollout mask=0 → 优势 masked_fill 三连击，minimax #4）。
**对齐论证（C2 的真正卖点）**：官方 255 路径本就 ignore 执法 + devkit 后处理判责
（`cosim/nuplan/planner.py:331-333` "Enforcement off (flags still fire)"；ADR-0012）——
C2 让训练语义与打分语义对齐，有先例背书而非盲赌。全仓训练域 ignore **无先例读数**
（eval 路径四处 ignore；训练臂从未用过）——C2 填空白，亦无可引对照（风险自认）。

## 1. 机理（minimax #4/#10，预登记的因果预期）

- latch 三连击：`stopped=1`（drive.h:670-676）→ 运动清零（:6291-6295）→ mask=0（:6557）
  → 优势 masked_fill（pufferl.py:942-955）⇒ **越界后的帧被从 batch 物理删除**：策略只学
  到「别靠近」，学不到「怎么回来」；另有 terminal=1（:6870-6874）、early-reset（:6880+）、
  seconds_stopped obs（:5797/5969）同一 latch 下游（glm 机制清单补项）。
- ignore 保留越界后帧的梯度 → 「恢复机动」成为可学目标——这是 making 恢复的机理预期。
- **代价不对称（预登记算术，minimax #10）**：离线 progress 归零（drive.h:5509-5512
  LANE_ANGLE_IDX=0）+ 逐帧罚 α~U(2,3) 均值 2.5 ⇒ 贴栏 k 帧净 −2.5k，回本需省 ≈610 帧
  绕路（×dt 0.3 = 每蹭一帧省 183 s）⇒ **「撞栏流」不是合理失败模式**；真实风险 = making
  只部分恢复（保守化还来自被 mask 掉的数据分布）。
- 表面错配不在本轮变量内：内核扫掠盒无容差（比官方角级 0.3 m 更严，g1_metrics.py:92）
  + 栅栏 DA+0.5 m；若 DA 门 miss，主因假设 = 表面错配 → C3 = margin/距离信号
  （ADR-0015 §3 第二支），**不是 reward_offroad 加档**（minimax #7）。

## 2. 实现（单变量，1 键 diff）

- `t3_sweep.py` 新臂 `RM_mix_ft_n8_da_ig`：与 `RM_mix_ft_n8_da` 逐键相同，唯一差异
  `"env.offroad_behavior": "ignore"`（键位 yaml env 段；drive.py:387-389,396 逐键独立）。
- **评测语义对称（minimax #8 必修）**：in-sim 面被 benchmark.yaml:5 的 stop 覆盖
  checkpoint（层级 t3_eval_ckpt.py:14-16）⇒ C2 的主无害读数用**链内手动 eval +
  CLI `env.offroad_behavior=ignore`**（与训练语义匹配；C1 的 stop 评测与其训练语义
  匹配——各臂「自身语义下的能力」对比）；t3_sweep 自动 eval（stop）留作次级参考。
- 官方 255：`t9_val14_run_da.sh`（CITY_BIN_DIR=bins_da）——官方路径本就 ignore，无改。
- 链 `t9_c2_chain.sh`：训练 → 手动双面 eval（ignore 语义）→ 官方 255 → 审计（条件）。

## 3. 判定规则 v2（互斥三档，glm 必修：锚统一同池 + 蹭栏优先判）

读数基线（全部同池 L4@DA = 0.6210 / 0.7804 / 0.9294；E3 锚 0.6561 / 0.9176）：

- **门 G1 蹭栏检查（最先判，glm 互斥必修）**：官方 DA < **0.92**（= L4@DA 0.9294 −
  0.0094 ≈ 1σ 内的下沿）⇒ 归因 = 表面错配或真撞栏 → C3 = margin/距离信号支，
  making 读数失去解读权（不再判恢复门）。
- **门 G2 恢复门（DA ≥0.92 时判）**：making ≥ **0.7804**（L4@DA 同池平价）AND
  score ≥ **0.6210**（L4@DA 同池平价）AND DA ≥ **0.92**。
  「DA 增益保留」≥0.94 单列为读数（C1 0.9490 水平），不作门。
- **门 G3 大结果门**：score ≥ **0.6361**（E3 锚−0.02）AND making ≥ **0.8176**（E3 锚
  −0.10）。
- 无害门（CARLA，ignore 语义对称面）：puffer_score ≥ **0.7135**（L4 0.7511−5%；来源
  lab42 `eval-clean-RM_mix_ft_n8/RM_mix_ft_n8/carla_fast/clean_n200/episode_metrics.csv`
  puffer_score 均值 0.7511）。
- **失败判读（互斥，顺序即优先级）**：
  - G1 miss → 表面错配支（C3 = margin/距离信号）；making 不解读；
  - G1 过、G2 不过 → latch **非唯一**主承载（不能证伪 latch 有贡献）；保守化残余主归因
    = 训练分布（nuPlan 图难度先例：L4 无栅栏 dnf 0.6-0.83，lessons:59）+ mask 数据过滤
    残余 → 下一变量 = 异质 sim-agent 升主线评估（owner 裁决）；
  - G2 过、G3 不过 → latch 归因成立、配方收益部分兑现 → C3 候选 = 奖励语义再平衡。
- **机理读数（非门）**：C1 vs C2 训练曲线（metrics.csv：offroad_rate 二值口径局限已知
  ——用 dnf_rate/episode_return/num_goals_reached 作「未冻结」证据）+ 门③审计（条件项，
  仅 G1 miss 时跑，为 C3 分叉分类；off_bin 帧数 = 蹭栏持续度仪器，per-frame 口径）。

## 4. 失败模式（v2 修正后剩余）

1. **评测语义残留**：臂自动 eval（stop）与手动 eval（ignore）并存——主读数以 ignore 面
   为准，stop 面单列参考（ C2 策略在 stop 下会被冻，属机理预期非回归）。
2. **OmegaConf 枚举写入**：`"ignore"` 字符串经 yaml 往返的解析——臂定义落盘后先
   `grep offroad_behavior` 核实再开训（防枚举/字符串静默错位）。
3. **σ 估算依赖场景独立假设**（glm：255 独立场景可能高估有效样本）：门距 ≥1σ 的原则
   已按 σ(making)≈0.026 执行（G2 的 making 门距锚 0；此门本身是「平价恢复」语义，
   无需 ≥1σ——平价即命题）；G3 距锚 0.08-0.10 ≫1σ ✓。
4. **单 run 噪声**：180M 单臂单 run，恢复门过 = 方向性结论；量化幅度需重复（本轮不重复，
   记入局限）。

## 5. 前置条件（全部已满足，零几何改动）

- [x] bins_da 池 + val bin（门①②③全过且本轮不动——字节级同一资产）
- [x] 官方 255 生产可用 + 六跑对照全在档
- [x] `env.offroad_behavior` 键位/独立解析确认（drive.py:387-389,396 实读）
- [x] reward 口径更正：U(2,3) 均值 2.5（t3_sweep.py:339 + yaml:227 reward_randomization）
- [x] 0.0041/0.7511 来源钉死：lab42 `RM_mix_ft_n8_da/eval-{mix,clean}-…/episode_metrics.csv`
  均值（offroad 0.0041 / clean puffer 0.7511）

## 6. 产物清单

- 代码：t3_sweep 新臂（1 键）、`t9_c2_chain.sh`（含 ignore 语义手动 eval）
- 读数：C2_da_180M 官方 255 表 + ignore 语义双面 eval + 训练曲线对比 + （条件）审计
- 可视化：`t9_da_clip_report.py` 扩 C2 行 + 双门判定行 + 导航刷新
- 时间线：评审确认 → T0+10min 训练（~35 min）→ T0+50min 官方 255（~20 min）→
  T0+75min 报告。
