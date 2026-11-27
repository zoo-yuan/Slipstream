# STATE

As-of: 4c73972（夜战 2026-11-26/27 终局：G1「保守瘫痪」裁决撤销（ADR-0012，七缺陷 + 独立验证）；真实地图零演示训练首轮（ADR-0013）纯真实地图臂 val14 全崩 0.17–0.31 vs E3 0.6561，**带排练的微调 L3 = 0.5555 保住 85% 且安全项反超**；E5 0.5837 / 16× 0.5445 也低于 E3 → **E3 仍是 val14 最高读数**；结构 TT 骨架就绪、首个轨迹教师未证明有效、TT-2b 被数据完整性守卫挡住）
（2026-11-27 凌晨：**三把尺子三个排名**——in-sim gigaflow 真实地图 A1/L1 ≫ E3（1.92 vs 0.15），val14 官方 E3 ≫ 排练微调 L3 ≫ 纯真实地图臂，G1 v9 沿线率 L2/L3 7/7 > E3 5/7 > A1 3/7。纯真实地图训练在各自训练过的 nuPlan 城市上集体崩 → 系统性错位；线索 = 交互密度 / 整城 bin 可行驶区保真（后者仅假说）。lab42 GPU 驱动降级，训练转本机 3060。）
（2026-11-26 夜：A1 `RM_n3l1` 22:05–23:30 训满 972M（训练曲线与 E3 同 epoch 重合）；lab42 内存被他人 109GB 进程耗尽（00:28 OOM）；子代理首波 5/5 撞 30 分钟上限后改 ≤20 分钟切片。）
（2026-11-21 夜：vegas 255 场景官方口径首读 E3 0.6561；IL-BC 10 袋关轴；route 折返修复；冻结诊断链补 obs 反量化 bug。）
约定：AGENTS.md 是放置规则权威；strata 分层自 2026-11-03 启用；TerraZero 复刻 effort 活图在 `.wayfinder/map.md`（已完成）。**裁决真值在 `docs/adr/0001-0013`**（基底/配方 v1/执法/运行时独立/奖励区间旋钮谱系/保守吸引子/熵破解 v3/步数硬通货/规模轴 16× 收官/效率轴+SPACeR 双采纳/SPACeR 关闭/G1 尺子七缺陷/真实地图训练首轮）。

## Where（现状）

- **G1 评测尺子已重建并独立验证**（ADR-0012）：`scripts/g1_eval.py` v8（ego 初态种入钩子 + dt=0.1 + 碰撞/出界不锁死 + 出表闸门）、`scripts/g1_metrics.py`（devkit v1.2 阈值表 43 项带 file:line；TTC=None → **G1 不出综合分**）、`scripts/g1_collision.py`（有责碰撞移植）、场景 v9（车辆类型 VEHICLE(1)；此前全写成 UNKNOWN）。E3 在临沂 7 有效袋：沿专家路线进度 0.852、舒适 1.0、无有责碰撞。v1–v7 全部 G1 结果 VOID（`artifacts/g1/VOID.json`）。**IL-BC / 124 袋计划的前提已撤销。**
- **真实地图训练资产**（ADR-0013）：地图池（本机 `artifacts/realmaps/{bins_n3l1,bins_full,bins_full12,bins_mix12}`；lab42 `artifacts/realmaps/{bins_n3l1,bins_z,bins_linyi,bins_linyi_z}`，带 zone 的 14 张真实图 + 临沂 10 簇）；臂定义 `RM_n3l1 / RM_n3l1_ft / RM_full / RM_full_ft / RM_mix_ft`（`scripts/t3_sweep.py`）；`drive.py` 训练模式洗牌发牌（每图必在场）；`t7_rebuild_bins.py`（boston 过载格抽稀 + zone section）、`t7_build_linyi_bins.py`（临沂簇 bin，10 簇覆盖 62/252 袋）。
- **权重**：A1 lab42 `artifacts/t7-realmaps/RM_n3l1-final-backup/models/` + 本机 `artifacts/t7-realmaps-local/RM_n3l1/`；L1 本机 `artifacts/t7-realmaps-local/RM_n3l1_ft-final/` + lab42 同名；L2 本机 `artifacts/t7-realmaps-local/RM_full-final/` + lab42 `artifacts/t7-realmaps/RM_full-final/`；L3 本机 `artifacts/t7-realmaps-local/RM_mix_ft-final/` + lab42 `artifacts/t7-realmaps/RM_mix_ft-final/`；E3 本机 `artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1/`（md5 与 4x-champ 一致）。
- **评测工具**：`scripts/val14_shard.sh` + `scripts/val14_pdm.py`（分片并行 + 官方口径表，与 devkit final_score 行逐位同式；`scripts/t7_val14_run.sh <ckpt> <label> [N]` 一键在 lab42 起）、`scripts/t7_insim_eval.sh`（真实地图 in-sim，E3 门禁同式）、`scripts/t7_night_report.py`（验收页生成）。本机与 lab42 的 CARLA 评测一致（E3 clean 5.338 vs 5.323）。
- **结构（TerraTransfer++ Phase 2）**：`scripts/tt_rollout_export.py`（run/build；`--speed-guard {abort,report}`、`--guard-fail {abort,skip}` 默认 abort）、`tt_rollout_parallel.sh`、`tt_traj_teacher.py`（CFM 轨迹教师）、`tt_eval.py`（开环 ADE/FDE + 匀速基线）、`tt2b_guard_audit.py`；测试 49 绿。首个教师（E3@CARLA，16k 帧）未证明有效；TT-2a 数据（教师 = A1，768 场景）已导出 lab42 `artifacts/t7-realmaps/tt/rollouts_a1/`；**TT-2b 未回答**：A1 的多智能体 gigaflow 回放触发 TT-1a 三道完整性守卫（agent 索引 0 可能是已移除的 agent；obs col0 在这些回放上不是速度特征；少量 replay 教师对齐失败）。
- **lab42 现状**：GPU 驱动降级（22:46 起 Unknown Error；23:30 起新进程建不了 CUDA 上下文；**需 owner 重载驱动/重启**）；内存已恢复（OOM 杀掉他人 109GB 进程）；GPU1 他人训练存活。所有长链一律 repo 内持久 + PID 文件。
- master 基线 = 上游 PufferDrive `3.0` @ `2c1ca3e4`；`upstream` 只读；lab42 `zoo@192.168.202.42:/home/zoo/rino_we/808-Scale-AD/Slipstream`（工作树停在 45e8a08 + 未提交改动；车道用 overlay `artifacts/t7-realmaps/lanes/<lane>/` 部署，见 `scripts/t7_deploy.sh`）。

## Docs 台账

- `docs/adr/0012-g1-harness-defects-and-paralysis-verdict-revoked.md`、`docs/adr/0013-real-map-zero-demo-training-first-round.md`（2026-11-27）；`docs/FAQ.md` Q6 改写（旧「近冻结」口径作废）。
- `docs/lessons.md` +14（2026-11-27：权威账本 / resolved 配置 / 枚举常量参照 / in-sim vs 外部对手尺子 / 子代理上限 / **自匹配 kill 已升格为结构 `scripts/pidfile.sh`**（PID 文件启停，禁模式匹配）/ 相对日期 / 内存与 CPU 超订 / GPU 降级形态 / obs 列语义取自 header（第二次，结构待建）/ `map_cache_preload` 累计返回）。`.wayfinder/map.md` TerraTransfer 条目加注 owner 11-26 指令（结构车道在范围内）。
- `.scratch/handoff/2026-11-27-night-platform-structure.md`（夜战交接，含复跑命令与 owner 决策项）；`.scratch/night-2026-11-26-board.md`（逐小时事实流）；`artifacts/2026-11-27-NIGHT-REPORT.html`（验收页，`scripts/t7_night_report.py` 生成，读 `artifacts/t7-realmaps-local/cache/`）；`artifacts/g1/galleries/V9/index.html`（E3/A1/L1 临沂回放）。
- 历史台账：`docs/2026-11-03-Terra系列全景与PufferDrive落地路线.md`、`2026-11-12-量级改进路径提案.md`、`2026-11-13-北极星对齐与数据轴裁决输入.md`、`2026-11-13-SOTA模型规格与ONNX导出及评测方法.md`（冻结）；`.wayfinder/research/`；`docs/FAQ.md`（活文档，Q1–Q6；**Q6 的「ego 近冻结」口径已被 ADR-0012 推翻，待改**）。

## Next（下一步）

- **待 owner**：① lab42 GPU 驱动重载/重启（22:46 起 Unknown Error；23:30 起新进程建不了 CUDA 上下文）；② push origin（本地领先 ~120 提交）；③ 主轴裁决（ADR-0013）：**排练微调（L3）作为「真实地图适配 + 外部尺子保持」的基线继续调进度**（行进 0.68 → ≥ E3 的 0.92：更低 LR / 更短步数 / progress 权重回调，以 val14 行进+进度为门）；纯真实地图训练（从头/微调）不采纳；④ 两条待验证线索是否立项：交互密度（整城 bin 上对手太稀 → 让行/协商没学到；候选：提密度 / ~1000 车道 AOI 簇 bin / 反应式或日志回放对手混训）与整城 bin 可行驶区保真（代理审计不确定；候选：按 nuPlan 地图 API 的四角 vs 中心逐点审计）；⑤ IL-BC / 124 袋计划重定位（前提已撤销）；⑥ 内核票两处（受控 ego 初速≈0 的环节、UNKNOWN 类型分支）；⑦ 临沂簇 bin 覆盖阈值（<800 车道的 187 袋）。
- **代理可继续**：TT 数据侧三处前提修复（ego 取 active 且有槽位的 agent；obs 列语义按 replay header 的 `obs_layout` 取；修完重跑 build → 训练 → 评估）；val14 失败场景的可行驶区审计（地图 API 版）；E3 vs L3 的 val14 分场景对照（哪些场景 L3 不推进）；L3 的进度回调小扫（LR / 步数）；E5 的 in-sim 真实地图；16× 的 in-sim。
- 雾区序不变：异质 sim-agent（与 v4 合流）；外部验收；log→map；E1a/E1b。

## Long-term（长期不变量）

- **双目标**：①复现 TerraZero；②可部署、真实运营 log SOTA 的 planner。**验收口径（owner）**：安全+效率并重（物流/载人），速度贴车道限速顶格，瘫痪型保守不合格。
- 方法论铁律：全量+eval 双面判读（探针读瞬态）；内核钉死+热路径零 malloc；上游只读；**模型优劣以带外部对手的尺子为准（ADR-0013）；「冻结/无碰撞」类判读读内核 episode 级账本（ADR-0012）**。
