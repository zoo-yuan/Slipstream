# STATE

As-of: 8aa2900（2026-12-02/03 C3 双臂终局：**分布假设的几何/任务成分均否定**——C3a（goal 尺度 200→80）making 0.6863 = C1 四位小数同值（零效应）、C3b（AOI 簇 2×2km×4 城）making 0.6353 但 **DA 0.9647 全场历史最高**（E3→C3b +28−1）⇒ 按预登记决策树行进缺口主假设收敛到**对手质量（成分 #3，v4/SPACeR 升主线建议，ADR-0017，owner 裁决）**。2026-12-02 TT-2b 解锁（owner 批 --guard-fail skip）：build 6/6、教师 **ADE 2.456-2.82 vs 匀速 4.66（首证有效，v4 大预算仍改进）**；push origin 完成（153 commits）。此前 2026-12-02 C2 大结果：**offroad 解耦崩溃**——C2_da_ig_255 官方 255 score 0.2246/making 0.3451/collision 0.7941（G1 miss，互斥第一档触发）；训练曲线 collision 0.3611（C1 0.1363 的 2.7×）⇒ **stop-latch 兼具密集 self-play 的隔离功能**（minimax 代价算术成立但二阶代价=越界车变移动危害源）；C1(stop)+C2(ignore) 双语义失败 ⇒ **训练分布假设升主假设**（ADR-0016：异质 sim-agent/AOI 课程候选待 owner）。C1 负结果与官方 255 恢复、DA 机制资产（0.0%×4/8/8 gates/0.008%/E3 锚 0.6561 复现）不变；deepseek 余额故障缺席已记档。2026-12-01 组合臂 C1 大结果：**官方 255 口径恢复**——val 库被 retry-3 补齐 108/108 库，E3@旧bin 重跑 0.6561 与历史四位小数精确复现（同环境锚）；ADR-0014 处方执行完毕出 2×2+2 六跑矩阵——**机制三门全 PASS**（栅栏连续性 0.0%×4、内核 gates 8/8、C1 失败回放 off_DA∧on_bin 0.008% = L1 7.9% 千倍级消灭、E3→C1 DA 翻转 +25−2、C1 DA 合规 0.9490 全场最高），**大结果门 FAIL**（C1 score 0.5682 / making 0.6863——offroad_behavior:stop 的 latch 语义把新执法面转嫁为保守化，训练效应 −0.04~−0.05、bin 单换 −0.009）→ 裁决入 ADR-0015：DA 裁剪机制成立、下一变量 = offroad_behavior 解耦（C2 待 owner）。deepseek 评审位因 provider 余额故障缺席（minimax 顶替，已记档）。汇报纪律：artifacts/da-clip/index.html + 导航 171 入口。）
约定：AGENTS.md 是放置规则权威；strata 分层自 2026-11-03 启用；TerraZero 复刻 effort 活图在 `.wayfinder/map.md`（已完成）。**裁决真值在 `docs/adr/0001-0017`**。

## Where（现状）

- **官方 255 恢复生产可用**：`NUPLAN_VAL_DB_DIR=…/nuplan-v1.1-val-extracted-retry-3/…/cache/val` + 108 好库 log_names（`lanes/v14/val14_vegas255_log_names.txt`）；`t9_val255_coverage.py` 分母先量（102 子集时代结束）。
- **C3 双臂读数**（分布假设终局）：C3a（goal 尺度 80m）making 0.6863 = C1 同值（零效应）；C3b（AOI 簇）making 0.6353 但 **DA 0.9647 全场最高**（E3→C3b +28−1）→ 双败 ⇒ 根因收敛对手质量（ADR-0017，v4 升主线建议待 owner）。簇 bin 资产：`val14/bins_aoi/` + `realmaps/bins_z_aoi/` + 池 `bins_mix16c4/`（门① 0.0%×4）。
- **TT-2b 已证有效并完成大预算复跑**（owner 批 --guard-fail skip）：build 6/6；教师 ADE **2.456**（a1）/2.65（small）vs 匀速基线 4.659（好 43-47%）；`tt/tt2b_v3`（默认 8k 步）+ `tt2b_v4`（40k 步，随预算仍改进）。遗留：教师输出接回训练管线（下一役候选）。
- **C1/C2 双负结果资产**：`val14/{C1_da_180M,C1_old_bin,C2_da_ig_255}/` + 训练曲线对比（`lanes/l4mix/logs/c2_train_curve.txt`：C2 训练 collision 0.3611 vs C1 0.1363）——「训练语义轴（stop/ignore）」探索关闭，主假设=训练分布（ADR-0016）。
- **DA 裁剪资产**：`val14/bins_da/`（4 城内核真值 thin 后）、`realmaps/bins_z_da/` + lane `bins_mix16n8_da/` 池；builder 补丁 `--da-clip {off,full}`（字节回归 md5 全等；测试 12 例 lab42 全绿 + 本地 447 绿）。
- **读数矩阵**（lab42 `val14/{E3_oldbin_255,E3_da_bin,L4_oldbin_255,L4_dabin_255b,C1_da_180M,C1_old_bin}/`；本地拷贝 `artifacts/da-clip/`）：E3 0.6561 仍最高；C1 DA 0.9490/无责碰撞/TTC 全场最高、making 0.6863 L 系最差；L4@旧 255 全量首读 0.6296。
- **审计**：`lanes/l4mix/artifacts/l4mix/da_audit_{C1,L4old}.json`（C1 泄漏 0.008% / L4@旧中心口径全零 ⇒ 剩余官方 DA 失败 = 角级小越界，另一机理）。
- **链条**：`t9_{c1_chain,val14_queue_a,val14_queue_b,val14_run_da,rebuild_da_chain,build_da_bins,fence_all}.sh`（跑动中改脚本断裂教训已入 lessons——队列 B 曾手动补发）。

- lab42：GPU 空闲；内核/基线/车道 overlay 约定不变（AGENTS.md）。master 基线 = 上游 PufferDrive `3.0` @ `2c1ca3e4`；本地领先 origin 未 push（发布权 owner）。

## Docs 台账

- `docs/adr/0015-da-clip-mechanism-confirmed-stop-latch-tradeoff.md`（2026-12-01）+ `docs/adr/0016-c2-offroad-decouple-verdict-distribution-hypothesis.md`（2026-12-02）。
- `docs/lessons.md` +4（12-01：跑动中改脚本、val bin 内核真值 thin、对照基线同 override、几何工具坐标系/粒度声明）。
- handoff：`.scratch/handoff/2026-12-01-da-clip-c1.md`（三道门全程：提案 v2.1 双评审存 `.scratch/proposals/`）。
- 可视化：`artifacts/da-clip/index.html`（六跑矩阵 + DA 翻转 + 机制面板 + 审计）→ `artifacts/index.html`（171 入口）。

## Next（下一步）

- **待 owner**：① **v4/SPACeR 立项评审**（ADR-0017：C1/C2/C3a/C3b 四臂清算后行进缺口主假设=对手质量；wayfinder 侦察在案）；② 次选优先级：异质 sim-agent 分布支 / margin-距离信号支（ADR-0015 §3）；③ 官方 255 与资产已恢复+push 完成（147+5 commits 上 origin）。
- **代理可继续**：C2 失败回放的 per-frame off_bin 蹭栏持续度分析（G1 miss 归因：表面错配 vs 真撞栏）；C1 vs L4 vs C2 卡住集对比（保守化/崩溃形态分布）；P8 回放 spawn 适配探针（欠项）。
- 雾区序不变：异质 sim-agent（与 v4 合流）；外部验收；log→map；E1a/E1b。

## Long-term（长期不变量）

- **双目标**：①复现 TerraZero；②可部署、真实运营 log SOTA 的 planner。**验收口径（owner）**：安全+效率并重（物流/载人），速度贴车道限速顶格，瘫痪型保守不合格。
- 方法论铁律：全量+eval 双面判读（探针读瞬态）；内核钉死+热路径零 malloc；上游只读；**模型优劣以带外部对手的尺子为准（ADR-0013）；「冻结/无碰撞」类判读读内核 episode 级账本（ADR-0012）；数据/指标类结论走三道门（提案-双评审-fresh 验证，存 `.scratch/proposals/` 三件套）**；bin 上评测前分母先量 + 内核真值 thin（ADR-0015）。
