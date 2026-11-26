# 夜战交接 · 2026-11-26/27 · 平台（TerraZero 协议上真实地图）+ 结构（TerraTransfer++ Phase 2）

> 易碎层交接页。owner 命令：「TerraZero=平台 + TerraTransfer=结构 → SOTA planner；自行持续设计、实现、独立验证；明早验收」。
> 作战板（逐小时事实流）：`.scratch/night-2026-11-26-board.md`。验收页：`artifacts/2026-11-27-NIGHT-REPORT.html`（`scripts/t7_night_report.py` 生成）。
> 裁决真值：`docs/adr/0012`（G1 尺子）、`docs/adr/0013`（真实地图训练首轮）。

## 1. 先看这里（验收顺序；全部读数 05:35 到齐）

1. **G1 尺子重建并经独立验证**：七个管线缺陷（ADR-0012）；E3 在临沂 7 个有效袋上沿专家路线进度 0.852、舒适 1.0、无有责碰撞。旧「保守瘫痪=OOD」裁决撤销，v1–v7 读数 VOID。
2. **三把尺子三个排名**（§3 表）：纯真实地图训练（从头 A1/L2、微调 L1）在 in-sim 与 G1 上变好，在 val14 上大幅变差（0.17–0.31 vs E3 0.6561）——系统性错位。
   **带排练的微调（L3：E3 → CARLA 8 城 + nuPlan 4 城，360M）是唯一「适配真实地图 + 保住外部尺子」的路线**：val14 0.5555（E3 的 85%，安全三项反超 E3），CARLA 保留 96–98%，G1 沿线 7/7；代价是行进 0.68（E3 0.92）。
   **今晚没有拿到 val14 SOTA（E3 0.6561 仍最高；E5 0.5837 / 16× 0.5445 也更低）；拿到的是尺子重建 + 一条可继续的路线 + 三条待验证线索。**
3. 结构（TT）：数据侧 + 模型 + 评估骨架就绪（测试绿）；首个轨迹教师未证明有效；20× 数据复验见 §5。
4. 基础设施：lab42 GPU 驱动降级（需 owner）、他人进程 OOM 事件、训练转本机 3060。

## 2. G1 评测尺子（三门全过）

- 门 1 路线：`.scratch/g1fix-route-2026-11-26.md`（实现者=主会话）→ 评审 refine（R1–R5 全采纳，含根因③更正）。
- 门 2 实现：`scripts/g1_eval.py` v8 + `scripts/g1_eval_run.py`（ego 初态种入钩子 + 出表闸门）、`scripts/g1_metrics.py` + `scripts/g1_pdm_thresholds.json`（devkit v1.2 阈值表，43 项带 file:line）、`scripts/g1_collision.py`（有责碰撞移植；TTC=None）、`scripts/g1_bag_to_scenario.py`（类型修正 0c7189d）。测试 79+ 绿。
- 门 3 验证：evidence-auditor（fresh，自写脚本 `g1verify_indep.py`）——重跑 10/10 逐袋零差异、replay 逐字节相同；独立重算首步闸门/进度/碰撞 7/7 相等；5 项未独立重算（部分一致）。日志：`.scratch/g1verify_indep.log`。
- 产物：lab42 `$R/artifacts/g1/eval_v8/E3/`、`g1_results_v8_E3_masterm.json`、`VOID.json`；v9（类型修复）场景 `$R/.../lanes/g1fix/artifacts/g1/scenarios_v9/` 与结果 `.../artifacts/g1/v9/g1_results_v9_{E3,A1,L1}.json`（本地缓存 `artifacts/t7-realmaps-local/cache/g1_v9_*.json`）。
- 复跑：overlay `lanes/g1fix`，`G1_CPU=1 OMP_NUM_THREADS=8 $PY scripts/g1_eval.py --run-evals --scenarios <scenarios_v9> --models LABEL=<ckpt> --out <json>`（CPU 模式务必限线程，否则每进程吃 40 核）。

## 3. 读数矩阵（分母与口径见验收页 §1–2；「待补」= 06:30 前补入）

| 尺子 | E3 | A1 从头 n3l1 972M | L1 E3→n3l1 138M | L2 从头全池 637M | L3 E3→排练池 | 16× 冠军 | E5（owner 剂量臂） |
|---|---|---|---|---|---|---|---|
| in-sim 真实地图 n3l1 clean n200 | 0.154 | 1.920 | 1.905 | 1.611 | 1.128 | — | — |
| CARLA clean n200 | 5.338 | 2.215 | 1.172 | 1.018 | **5.152** | — | 4.51（历史，lab42） |
| val14 vegas-255 官方 | **0.6561** | 0.3051 | 0.1673 | 0.2030 | **0.5555** | 0.5445 | 0.5837 |
| G1 v9 进度 / 舒适 / 沿线袋数（7 袋） | 0.852 / 1.0 / 5/7 | 0.694 / 0.714 / 3/7 | 0.885 / 1.0 / 5/7 | 0.848 / 1.0 / 7/7 | 0.840 / 0.714 / 7/7 | 0.927* / 0.571 / 3/7 | — |

\* 投影式进度被「驶离路线」抬高（16× 四袋偏 20–40 m 仍 ≈1.0）——进度必须与沿线袋数一起读。

val14 官方口径全表（vegas-255）：E3 0.6561 > E5 0.5837 > L3 0.5555 > 16× 0.5445 > A1 0.3051 > L2 0.2030 > L1 0.1673。本地缓存 `artifacts/t7-realmaps-local/cache/val14_*.json`（table.json）与 `g1_v9_*.json`。

读法与线索：
- **self-play 对手分布**：A1 对 nuPlan 反应式车流 81/255 有责碰撞、129/255 不在推进；不出错的 79 个场景进度均值 0.69（≈E3）。训练里的对手是它自己。
- **可行驶区几何不一致（假说，未证实）**：val14 drivable_area 0.86（E3）→ 0.75（A1）→ 0.44（L1），而 in-sim（按我们的 bin）路外率 1–3%。代理审计 `scripts/t7_val14_da_audit.py`（内核 offroad 标志 vs nuPlan 判定）**结论不确定**：两方向都不一致，该标志不是好的判别量。待做：按 nuPlan 地图 API 的四角 vs 中心逐点审计（`scripts/val14_build_city_bins.py` 的抽稀/步幅/回退车道宽/路口连接器）。
- **遗忘**：微调对 CARLA/val14 的破坏比从头更大；L3 = 带排练的微调（CARLA 8 城 + nuPlan 4 城）检验能否保住。
- **训练得更好 ≠ val14 更好**：L2 训练曲线远健康于 A1（同步数 return −0.04 vs −0.58）、G1 沿线 7/7，val14 却 0.2030（可行驶区 0.447：141/255 违规）。**三个真实地图臂在各自训练过的 nuPlan 城市上集体崩 → 系统性错位。**
- **交互密度线索**：整城 bin（vegas 4583 车道）上 80–256 agent 的邻居密度远低于 CARLA 小镇（124–694 车道），训练碰撞率 0.08 vs E3 0.17 → 没学会让行/协商。
- E3 的 val14 0.6561 仍是本仓最高的官方口径读数；E5 的 val14 待补（owner 的效率轴剂量迭代是否在外部尺子上有效）。

## 4. 训练资产（本机 + lab42）

| 臂 | 初始化 | 地图池 | 步数 | 权重 |
|---|---|---|---|---|
| A1 `RM_n3l1` | — | vegas+sg+pitt+临沂-1（无限速随机化） | 972,554,240 | lab42 `artifacts/t7-realmaps/RM_n3l1-final-backup/models/`；本机 `artifacts/t7-realmaps-local/RM_n3l1/models/` |
| L1 `RM_n3l1_ft` | E3 | 同上 | 137,625,600 | 本机 `artifacts/t7-realmaps-local/RM_n3l1_ft-final/models/model_puffer_drive_001400.pt`；lab42 `artifacts/t7-realmaps/RM_n3l1_ft-final/` |
| L2 `RM_full` | — | 12 图全池（4 城 + 临沂 8 簇，带 zone） | 636,764,160 | 本机 `artifacts/t7-realmaps-local/RM_full-final/models/model_puffer_drive_005182.pt`；lab42 `artifacts/t7-realmaps/RM_full-final/` |
| L3 `RM_mix_ft` | E3 | CARLA 8 城 + nuPlan 4 城 | 359,915,520 | 本机 `artifacts/t7-realmaps-local/RM_mix_ft-final/models/model_puffer_drive_002929.pt`；lab42 `artifacts/t7-realmaps/RM_mix_ft-final/` |
地图池：本机 `artifacts/realmaps/{bins_n3l1,bins_full,bins_full12,bins_mix12}/`；lab42 `artifacts/realmaps/{bins_n3l1,bins_z,bins_linyi,bins_linyi_z}/`（manifest 各在目录内）。内核：lab42 binding 6061…（--allow-kernel-drift），本机自建；CARLA 评测跨机一致（E3 clean 5.338 vs 5.323）。

## 5. 结构（TerraTransfer++ Phase 2）

- TT-1a `scripts/tt_rollout_export.py`（run/build；`--device cpu`、`--scenario-offset`、`env.num_maps=池大小`）、TT-1b `scripts/tt_traj_teacher.py`（CFM 轨迹教师 + 动作辅助头）、`scripts/tt_eval.py`（开环 ADE/FDE 按视界 + 匀速/零位移基线）。测试 44 绿。
- TT-1b 读数（E3@CARLA，16k 训练帧）：验证 CFM MSE 0.49→1.06（过拟合），ADE 四个视界全面劣于匀速基线；动作一致率 33%。**未证明有效。**
- TT-2a：教师 = A1，真实地图 n3l1，768 场景（6×128）已导出：lab42 `artifacts/t7-realmaps/tt/rollouts_a1/`（`scripts/tt_rollout_parallel.sh`，CPU）。
- **TT-2b：未回答**（无 ADE/FDE）。build 被 TT-1a 的完整性守卫挡住，三个未解前提（ADR-0013 §影响、`lanes/tt/logs/tt2b_*.log`）：
  ① 速度守卫（obs col0×60 vs agent_f32 速度）在 ~70% 的 A1 回放上失败（最大误差 p50 3.5–4.8 / p90≈10 / max 14 m/s；非错位一帧、非单位）；
  ② 部分整段回放里 agent 索引 0 是**已移除**的 agent（col7=−1、sim_valid=0、removed=1）——「ego=索引 0」在多智能体 gigaflow 回放里不成立；
  ③ 教师对齐守卫每 run 1–4 个 replay 失败。已确认：按槽位解码的 obs 再前向与 raw_action 一致率 0.883（解码无误）→ **obs col0 在这些回放上不是速度特征**（TT-1a 的列语义假设对真实地图回放不成立；TT-1b 剔除的 3 个 replay 疑为同病）。
  工具：`tt_rollout_export.py build --speed-guard {abort,report}`、`--guard-fail {abort,skip}`（默认 abort 不变；**skip 未经批准使用**）、`scripts/tt2b_guard_audit.py`；测试 49 绿。
  **下一步**：ego 取「active 且有槽位」的 agent；obs 列语义按 replay header 的 `obs_layout` 取；修完再跑 build → 训练 → 评估（训练/评估 CLI 已就绪）。

## 6. owner 决策项 / 阻塞

1. **lab42 GPU 驱动**：22:46 起 nvidia-smi Unknown Error；23:30 起两张卡新进程 `cuda_available=False`。需重载驱动或重启（会中断 GPU1 上他人的训练）。
2. **lab42 内存**：他人会话的 PID 1080732（PufferDrive-Z 目录 `python -`）涨到 109GB，00:28 被 OOM 杀；期间 ssh 失联 ~20 分钟。
3. **push origin**：本地领先 origin 数十提交（未推；发布权在 owner）。
4. **IL-BC / 124 袋计划**：其前提（「E3 在临沂瘫痪」）已撤销，需重新定位（G1 v9 上 E3/L1 已能沿线开完）。
5. **内核票**（不动热路径前提下的两处根因）：① 受控 ego 在 `set_start_position` 之后速度≈0 的确切环节；② `drive.h` 对 UNKNOWN 类型的分支 + 转换器类型常量的统一参照。
6. **主轴建议**（供裁决）：self-play 对手分布（异质/反应式对手，v4/SPACeR 线）与整城 bin 可行驶区保真审计，优先于继续堆真实地图训练。
7. 临沂簇 bin 覆盖：10 簇覆盖 62/252 袋（24.6%），其余 86 簇车道数 <800（阈值待裁决）。

## 7. 工具与教训

新增脚本：`t7_deploy.sh`（lab42 车道 overlay 部署/执行）、`t7_insim_eval.sh`、`t7_val14_run.sh`、`t7_val14_finish.sh`、`t7_night_report.py`、`t7_local_chain_{a1,l2,l3}.sh`、`t7_ckpt_grab.sh`、`t7_lab42_gpu_watch.sh`、`t7_lab42_sched.sh`；`drive.py` 洗牌发牌（训练地图分配）。教训 +11 见 `docs/lessons.md`（子代理上限、自匹配 kill、相对日期、内存/CPU 超订、GPU 降级形态、in-sim vs 外部对手尺子、枚举常量参照、权威账本、resolved 配置）。
