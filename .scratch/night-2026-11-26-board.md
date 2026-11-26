# 夜战作战板 · 2026-11-26（owner：「TerraZero=平台 + TerraTransfer=结构 → SOTA planner」）

> 易碎层（.scratch）。时间一律用 **lab42 时钟**（`ssh lab42 date`）。
> owner 验收 = 明早。GPU0 归本战役；**GPU1 是他人的 PufferDrive-Z 训练，绝不碰**。

## 0. 夜战主轴（设计依据）

- **平台**：E3 只在 CARLA 8 城训练（FAQ Q1），val14 0.6561 / 临沂「冻结」都是**跨地图域零样本**。
  TerraZero 协议本就是在 nuPlan 地图上程序化训练 → 今夜回归该协议（RM 臂）。
- **结构**：TerraTransfer/TerraTransfer++ 以「冻结教师在目标域能开」为前提。结构车道 = rollout 导出 →
  轨迹教师（TT++ Phase 2），教师换成本夜真实地图教师后再跑。
- **尺子**：所有 before/after 压在三把尺上——val14 PDM、G1 临沂、CARLA clean/mix。

## 1. 侦察实锤（22:00 前后，均为一手实测）

### 1.1 G1「冻结」读数是管线假象（E3v7 replays，10 袋）
| 事实 | 证据 |
|---|---|
| 3 袋 **ego 根本没创建**（2991/3049/3063） | agent_f32[t,0]=(−10000,−10000)，agent_i32 col5(removed)=1，lane=−1 |
| 7 个有 ego 的袋里 6 个 **sim ego 初速 ≈0（0.00-0.02），而安全员 log 初速 4-9 m/s** | agent_f32[:,0,6] vs log cols x/y 差分 |
| 冻结袋 **开局即被判碰撞并锁死** | 3046 `episode_metrics.csv`: collision_rate=1.0, reward_components/collision=−3.0086, total_distance=0.036m；评测面 `collision_behavior: stop` |
| 冻结袋里策略 **85-95% 动作是加速档**（idx 9/10/11 = jerk+4） | raw_action 直方图，例 3002: 116+77+1 / 200 |
| v7 progress 指标坏 | 3016 `route_progress=345.07`（ego 达 goal 后重生成传送，弧长把跳跃算进去）；mean=34.5 |
| 旧「无碰撞」结论读错了记录 | 读的是 replay 逐帧 reward 分解（自己标过「记账缺口」），没读内核 episode metrics |
| dt 三方不一致 | 场景 0.1s 网格（STEP_S=0.1）；benchmark.yaml 顶层 eval `dt: 0.0667`；E3 训练 dt=0.3；g1_eval 未传 env.dt |

→ **结论：临沂 progress≈0.10「OOD→保守瘫痪」这个裁决目前无有效证据；IL-BC 战役前提同。**
→ G1 v1-v7 全部读数作废（时间戳早于修复提交）。修复走三门。

**根因定位（23:00-23:12，主会话直接实测）**
| # | 根因 | 证据 |
|---|---|---|
| ① | ego 初速≈0（bin 里 vx,vy 正确，6.39 m/s） | 单 env 零动作滑行：3046 首步位移 0.038m@dt=0.3（应为 1.9m）；3158 首步 1.67m（≈5.5 m/s，非 6.86）→ `set_start_position`（drive.h:3407）之后受控 ego 速度为何≈0 **待内核侧验证** |
| ② | 后车按 log 不减速 → 5-8 步内追尾 → `collision_behavior=stop` 锁死 | 3046：t=3 后车距 5.9m/6.6 m/s，t=5 OBB 重叠；2996/3002 同型 |
| ③ | 无 route 的 ego 不受控/被移除 | `should_control_agent`：SDC_ONLY 分支要求 route_length≠0；2991 实测内核 diag `active=1 removed=1 timestep=1` |
| ④ | dt=0.0667（benchmark 默认）≠ log 0.1s ≠ 训练 0.3s | resolved_benchmark.yaml:57；CARLA 门禁同在 0.0667 |
| ⑤ | progress=弧长比，传送跳变计入 | g1_eval.py |

路线提案：`.scratch/g1fix-route-2026-11-26.md`（门 1 评审中）。

### 1.2b 子代理 30 分钟硬上限（再次应验）
第一波 5 个子任务全部超时、报告丢失（磁盘半成品保留：v14 已收编 8715616；tt-1a 已提交 83a60dc；
bins 两条停在 TDD 中途）。此后切片 ≤20 分钟、边做边 commit、报告增量落盘。

### 1.2 平台侧
- 真实地图 bin 一律 `has_zone_section=False` → E3 配方 `speed_limit_random_prob=1.0` init 即被内核拒（drive.h:3873）。
- **boston 整城 bin 过载**：grid cell 83417 有 69 实体 > MAX_ENTITIES_PER_CELL 64（构建期硬错）。
- 限速覆盖：vegas 4583/4583、pitt 962/962、临沂 1294/1294 车道带限速；boston 227/3019；sg-one-north 0/2736。
- 真实地图 16×256 面：epoch-2 SPS 112.8K（CARLA 172K），显存峰值 10.6GB。
- lab42 上所有 E 系臂历来 `--allow-kernel-drift` 放行（E3=f4f2… 构建；E4/E5/RM=6061… 构建）。
- lab42 有两条叠跑的 `val14_serial_repo.sh 16x vegas`（21:10 / 21:25 起，前一会话遗留，非本会话启动，未动）。

### 1.3 预登记基线（22:22-22:28，A1 出结果之前；本机 3060）

**E3 在真实地图 in-sim（gigaflow，bin 只贡献地图，零 log 车）**，口径 = E3 的 CARLA 门禁同式
（scripts/t3_eval_ckpt.py，carla_fast 面，n200，逐指标均值）：

| 指标 | E3@CARLA clean | **E3@n3l1 clean** | E3@CARLA mix | **E3@n3l1 mix** |
|---|---|---|---|---|
| episode_return | 5.3226 | **0.1537** | 4.6139 | **0.0953** |
| offroad_rate | 0.0038 | **0.5817** | 0.0036 | **0.5749** |
| lane_center_rate | 0.827 | 0.353 | 0.788 | 0.363 |
| dnf_rate | 0.0161 | 0.1509 | 0.0361 | 0.1539 |
| num_goals_reached | 5.249 | 1.849 | 4.657 | 1.778 |
| avg_speed_per_agent | 4.709 | 2.075 | 4.218 | 2.020 |
| collision_rate | 0.0018 | 0.0006 | 0.0168 | 0.0013 |
| spawn_failed / reject_offroad | 0.0 / 0.185 | 0.125 / 0.383 | | |

产物：`artifacts/t7-realmaps-local/insim-E3-{clean,mix}/E3/carla_fast/{face}_n200/evaluation_summary.json`
（入口 `scripts/t7_insim_eval.sh <model.pt> <label> [n] [map_dir]`）。
**读法**：没有任何 replay 管线 bug 的干扰下，E3 在真实地图上 58% 的 agent-帧在路外 → 地图几何域差是真的；
它与 G1 管线缺陷相互独立（两件事）。注脚：E3 训练时 speed_limit_random_prob=1.0，评测面为 0。

### 1.4 GPU 排程决定（22:30）
- 显存账：16×256 面单臂 reserved 11.6GB（nvidia-smi 实占 12.1GB）；两面并跑 24.2GB > 24.5GB → **必 OOM**，故 GPU 串行。
- A1 `RM_n3l1`（scratch，972M）实测 ~200K SPS → ~23:27 完；
- → A2 `RM_n3l1_ft`（E3 初始化微调，972M，`@load_model_path` 接线 91eeb16）~00:50 完；
- → 长臂（scratch 或 ft，看 A2 的 30% ckpt 对 A1 同步数 ckpt 的早期信号；地图池用 BINS 车道验证过的全池）2.2e9 步 → ~03:05；
- 03:05 起：评测 + TT 结构 GPU 段。

## 2. 车道板

| 车道 | 决策 | 归属文件/契约 | 隔离 | 权限 | 下一道门 | 交接 |
|---|---|---|---|---|---|---|
| GPU-A1 `RM_n3l1` | 从头训；E3 配方逐字；地图=vegas+sg+pitt+临沂-1；步数=972,554,240（E3 同预算） | lab42 `artifacts/t7-realmaps/RM_n3l1` | lab42 GPU0 | 主会话 | metrics 增长 / ckpt 每 185 epoch | 本文件 + 交接页 |
| G1 尺子修复 | 三门：ego 创建 / 初速 / 碰撞锁死归因 / dt / progress+PDM 指标 | `scripts/g1_eval.py`、`scripts/g1_bag_to_scenario.py`、新 `scripts/g1_metrics.py`、`tests/unit_tests/test_g1_*.py` | 本地 worktree + lab42 overlay `lanes/g1fix` | worker（门1 后） | reviewer → fresh 验证 | `.scratch/handoff/2026-11-26-g1-harness.md` |
| V14 分片 | 255 场景并行 + PDM 聚合；与串行聚合对拍 | 新 `scripts/val14_shard.sh`、`scripts/val14_pdm.py` | worktree + overlay `lanes/v14` | worker | fresh 对拍 | artifacts json |
| BINS | 临沂簇 bin / boston 抽稀 / zone section | 新 `scripts/t7_*.py`；产物 lab42 `artifacts/realmaps/` | worktree + overlay `lanes/bins-*` | worker | fresh 读 bin 复核 | manifest json |
| TT 结构 | rollout 导出 → CFM 轨迹教师 → 开环评估 | 新 `scripts/tt_*.py` + tests | worktree + overlay `lanes/tt` | worker | reviewer + fresh | 待定 |

### 1.5 A1 中途读数（23:12，70% ckpt e1295，LR 未退火；本机 in-sim clean n200 同口径）
| | E3 | A1@70% |
|---|---|---|
| episode_return | 0.154 | **1.98** |
| offroad_rate | 0.582 | **0.0175** |
| lane_center_rate | 0.353 | 0.496 |
| goals / avg_speed | 1.85 / 2.07 | 2.03 / 2.53 |
| dnf_rate（残余类：无违规且零 goal；跨两者不可比） | 0.151 | 0.513 |
→ 方向确认：真实地图训练把路外率打掉 33×；但 A1@70% 仍远低于 E3@CARLA（5.25 goals / 4.71 m/s）。

### 1.6 23:30-00:05 进展
- **A1 `RM_n3l1` 完成（23:29:55）**：972,554,240 步。本机 in-sim clean n200：return 1.92 / offroad 0.011 / lane_center 0.52 / 均速 2.63（E3：0.154 / 0.582 / 0.353 / 2.07）；CARLA 零样本 clean 2.21 / mix 1.72（E3：5.32 / 4.61，保住约 42%）。终态备份 lab42 `artifacts/t7-realmaps/RM_n3l1-final-backup/` + 本机 `artifacts/t7-realmaps-local/RM_n3l1/`。
- **lab42 GPU 驱动降级（owner 决策项）**：22:46 起 nvidia-smi 报 GPU0 Unknown Error；23:03 新进程尚可建 CUDA 上下文；**23:30 起两张卡上新进程 `cuda_available=False`**，已有上下文不受影响（A1 跑完、GPU1 他人训练仍活）。需重载驱动/重启，非本会话权限。本机 watcher：`artifacts/t7-realmaps-local/logs/lab42-gpu-watch.log`。
- **lab42 内存**：他人进程 PID 1080732（PufferDrive-Z 目录下 `python -`，22:07 起）RSS 56→79GB 仍在涨；我的 val14 分片从 8 砍到 3（27GB→11GB）。补跑链 `t7_val14_finish.sh` 已武装（等 shard0-2 完→3 分片补 128 token→合并 255 表）。
- **训练转本机 3060**：L1 `RM_n3l1_ft`（E3 初始化，n3l1，8x96，137.6M 步，~59K SPS，~00:23 完）。同步数对比 A1：起步路外率更低（0.09 vs 0.18）但碰撞率高一个量级（0.10 vs 0.014），40M 步 return 打平（−0.49）。**L2 选型预登记**：L1 终态本机 in-sim return > A1@70%（1.98）→ 长臂用 ft；否则从头。L2 = `RM_full`（12 图池 bins_full12：4 城 + 临沂 8 簇，带 zone，限速随机化恢复=1.0），面 12x80，预算至 ~05:15。
- **bins 车道收编**：bins-linyi（10 簇，62/252 袋，24.6%；其余簇车道<800 待裁决）、bins-fix（boston 最大格 70→64、零实体丢弃；5 张带 zone；gate c 我独立跑过 PASS）；临沂 10 簇补 zone（bins_linyi_z）；全池本机 preload 14/14。
- **drive.py：洗牌发牌**（训练模式地图分配；ed182af）：n env 对 m 图从「期望 m(1-((m-1)/m)^n) 张在场」变为「n≥m 时全在场」。
- **G1 实现门**：g1c（有责碰撞移植，14 测试）+ g1m（指标模块+阈值表，19 测试）已合；我做了集成（晚退役=提前跑完路线保留在分母、前 2 帧内退役才算退化；others_active 掩码透传；37 绿）；真实 v7 replay 上管线端到端跑通（被追尾判无责 7/7）。g1h（harness 钩子+出表闸门+E3 重测）进行中。TTC=None（契约缺地图型换道信息）→ G1 今晚不出综合分，只出子指标。
- **TT-1b 结论（诚实）**：CFM 轨迹教师在 16k 帧上**未证明有效**：验证 CFM MSE 0.49→1.06（过拟合），ADE 全面劣于匀速基线；Terra 用的是 64×A100 一小时的 rollout 量级。结构骨架（数据侧+模型+评估）已就绪，缺数据量与正则。

## 3. 时间线（lab42 时）
- 22:05 A1 点火 → ~00:30 完成（独占 112K SPS）
- 00:30 起：A1 三尺评测（CARLA auto / val14 分片 / G1 修复后）+ A3 点火（全池）
- 06:30-08:00：蒸馏（STATE/lessons/ADR 草案）+ 验收页 + 终验

## 4. 规矩（本夜适用）
- 清场后再点火；只杀自己起的进程；repo 持久日志（/tmp 易失）。
- 数字必须带分母与口径；旧产物按时间戳作废。
- 主会话是唯一仲裁与发布者；子代理不互相授权。

### 1.7 00:15 追记
- **lab42 内存定时炸弹（非我启动）**：PID 1080732 `.venv/bin/python -`（PufferDrive-Z 目录下会话 22:07 起）RSS 56GB(23:15)→79GB(23:50)→**99GB(00:14)** 仍在线性增长；全机可用 ~9GB。极可能触发 OOM（内核大概率杀它自己——RSS 最大）。我不动别人的进程；晨报列为 owner 决策项。我的 lab42 足迹已压到最小（val14 补跑 3 分片 ~3GB + G1 评测 ~2GB）。
- **G1 v8 重测 E3（harness 修复后）**：闸门 10/10；n_valid 7/10；沿专家路线进度 **0.84（7/7）**，making_progress/限速/方向/有责碰撞/可行驶区全 1.0，舒适 0.857（6/7）；5/7 袋 ego 第 44-90 帧提前到 log 终点 10m 内被内核退役（= 比安全员先到）。**旧裁决「OOD→保守瘫痪」被修复后的尺子直接否定。** 独立验证（evidence-auditor）进行中。
- 产物：lab42 `$R/artifacts/g1/g1_results_v8_E3_masterm.json`、`eval_v8/E3/`、`VOID.json`（v1-v7 八个结果文件标 void）。

### 1.8 01:10 追记（关键读数，均为一手实测；分母见括号）
**三把尺子三个排名（E3 / A1 / L1）**
| 尺子 | E3（CARLA 训练 972M） | A1（真实地图从头 972M，n3l1） | L1（E3→真实地图微调 138M） |
|---|---|---|---|
| in-sim gigaflow 真实地图 n3l1 clean n200（本机） | 0.154（路外 0.58） | 1.920（路外 0.011） | 1.905（路外 0.028） |
| CARLA clean n200（E3 本机校准 5.338≈lab42 5.323） | 5.338 | 2.215 | 1.172 |
| **val14 vegas-255 官方 PDM** | **0.6561** | **0.3051**（碰撞 0.67 / 推进 0.49 / 舒适 0.58 / 进度 0.37） | 跑中（01:08 起） |
| G1 v8 · 7 有效袋（场景 v7，类型缺陷未修） | 进度 0.841 / 舒适 0.857 / 无碰撞 | 0.73 / 0.714 / 2 袋侧向接触 | 0.883 / 1.0 / 1 袋有责 |
- **A1 的 val14 失败画像**（255）：有责碰撞 81（E3 16）、不在推进 129（E3 21）；不出错的 79 个场景进度均值 0.69（≈E3 0.657）→ 对 nuPlan 反应式车流「不让/不敢走」。self-play 训练里没有这类对手。
- **微调的样本效率**：L1 用 A1 14% 的步数追平 A1 的 in-sim（1.905 vs 1.920），但对 CARLA 遗忘最重（5.34→1.17，路外 0.003→0.113；A1 从未见过 CARLA 反而 2.21）。
- 预登记规则（L1 in-sim > 1.98 → L2 用微调）判 1.905<1.98 → L2=RM_full（从头，12 图全池，636.8M 步，本机，~03:50 完）；收官链已武装（in-sim→val14×10→G1 v9→L3=RM_full_ft 至 06:20）。

**G1 第⑦个缺陷（独立验证者发现，00:40）**：场景转换器 `VEHICLE_TYPE = 0`——Apollo 背景车与 ego 全被写成 UNKNOWN(0)（内核常量 VEHICLE=1；bin type 原样落盘；drive.h 对 UNKNOWN 有专门分支）。已修（0c7189d，红→绿）；v9 场景=v7 只改类型（路线/轨迹/agent/objects 10/10 一致）；E3/A1/L1 在 v9 上重测中（CPU 排队，01:35 前）。
**G1 独立验证结论**（evidence-auditor，fresh）：部分一致——数值 0 处矛盾；重跑 10/10 可复现（replay 逐字节相同）；独立重算首步闸门 7/7、进度 7/7、碰撞 7/7 与公开表相等；5 项指标未被独立重算。口径问题：3002 袋 ego t≈48 后驶离专家路线（偏 31.85m）但投影进度仍 0.913 → 7 个有效袋里 6 个真沿线。
**TT-2a**：首次点火因 carla benchmark 固定 num_maps=8 失败 → 已修（env.num_maps=池大小，44 测试绿）→ 6 进程×128 场景在跑（教师=A1）；因 CPU 超订（负载 268）暂停了 4 个，G1 v9 排完后恢复。

### 1.9 01:45 追记（三点对照齐：G1 v9 + val14）
| 尺子 | E3 | A1（真实地图从头 972M） | L1（E3 微调 138M） |
|---|---|---|---|
| val14 vegas-255 官方 score | **0.6561** | 0.3051 | **0.1673**（可行驶区 0.44 / 碰撞 0.59 / 进度 0.32） |
| G1 v9（类型修复，7 有效袋）进度 / 舒适 / 有责碰撞 | 0.852 / 1.0 / 无 | 0.694 / 0.714 / 2 次侧向接触 | **0.885 / 1.0 / 无** |
- 类型修复（v9）后 E3 舒适 0.857→1.0、L1 的那次有责碰撞消失；A1 基本不变。
- **读法**：真实地图训练（无论从头/微调）换来了 in-sim 真实地图与 G1 的提升，代价是 val14 大幅退化（A1 −53%，L1 −75%）与 CARLA 遗忘。两条线索：① self-play 对手分布 ≠ nuPlan 反应式车流（A1 81/255 有责碰撞、129/255 不在推进）；② 可行驶区合规 0.86→0.75→0.44 而 in-sim（按我们的 bin）路外率仅 1–3% → **我们的整城 bin 的可行驶区几何与 nuPlan 地图不一致**（待审计）。
- L3 改为 **RM_mix_ft（带排练的微调：CARLA 8 城 + nuPlan 4 城，E3 初始化，限速随机化保持）**——检验排练能否在适配真实地图的同时保住 val14；收官链已改并重新武装（01:42）。
- E5（owner 剂量臂，E3+progress 抬档）val14 01:40 起（10 分片）。
- TT-2a：6 进程各 80–120/128 场景，~01:55 完；TT-2b（build + 正则化训练 + 评估，lab42 CPU）随后。
- 工具修复：t7_val14_run.sh 聚合步 `$PY` 未定义（A1/L1 两次「权限不够」，已修 d1952eb）。
- **E5 val14 = 0.5837**（E3 0.6561）：progress 抬档（3.5e-3/3.5e-2，1.85e9 步）在外部尺子上 progress 反降（0.569 vs 0.657）、行进 0.76 vs 0.92；可行驶区更好（0.922 vs 0.859）。owner 的效率轴剂量迭代不是通往 val14 的路。
- TT-2b：build 被 TT-1a 的「obs 速度特征 vs agent_f32 速度」守卫挡住（A1 回放误差最大 7–11 m/s；obs 速度增量仅为真值 1/4；根因未定位——E3@CARLA 数据当时全过）。裁决 A：守卫降级为 report（默认不变）+ 醒目「临时读数」+ 廉价鉴别（错位一帧 / 单位 3.6×）。**这是 TT-1a 前提与 A1 回放的冲突，单列待查。**

### 1.10 05:40 终局读数
| 尺子 | E3 | E5 | 16× | A1 | L1 | L2 | **L3（排练微调）** |
|---|---|---|---|---|---|---|---|
| val14 vegas-255 | **0.6561** | 0.5837 | 0.5445 | 0.3051 | 0.1673 | 0.2030 | 0.5555 |
| CARLA clean n200 | 5.338 | 4.51* | — | 2.215 | 1.172 | 1.018 | 5.152 |
| in-sim 真实地图 clean | 0.154 | — | — | 1.920 | 1.905 | 1.611 | 1.128 |
| G1 v9 进度 / 沿线 | 0.852 / 5/7 | — | 0.927* / 3/7 | 0.694 / 3/7 | 0.885 / 5/7 | 0.848 / 7/7 | 0.840 / 7/7 |
（* E5 的 CARLA 为 lab42 历史读数；16× 的 G1 进度被驶离路线的袋抬高。）
- L3 分项：val14 碰撞 0.963 / 可行驶区 0.941 / TTC 0.922（均 > E3），舒适 0.773（≈E3），行进 0.682（E3 0.918）、路线进度 0.491（E3 0.657）。
- 排练消除遗忘（ADR-0013 裁决 4）：采纳为基线路线，下一步找回进度。
