# STATE

As-of: cd798b2（2026-12-01 组合臂 C1 大结果：**官方 255 口径恢复**——val 库被 retry-3 补齐 108/108 库，E3@旧bin 重跑 0.6561 与历史四位小数精确复现（同环境锚）；ADR-0014 处方执行完毕出 2×2+2 六跑矩阵——**机制三门全 PASS**（栅栏连续性 0.0%×4、内核 gates 8/8、C1 失败回放 off_DA∧on_bin 0.008% = L1 7.9% 千倍级消灭、E3→C1 DA 翻转 +25−2、C1 DA 合规 0.9490 全场最高），**大结果门 FAIL**（C1 score 0.5682 / making 0.6863——offroad_behavior:stop 的 latch 语义把新执法面转嫁为保守化，训练效应 −0.04~−0.05、bin 单换 −0.009）→ 裁决入 ADR-0015：DA 裁剪机制成立、下一变量 = offroad_behavior 解耦（C2 待 owner）。deepseek 评审位因 provider 余额故障缺席（minimax 顶替，已记档）。汇报纪律：artifacts/da-clip/index.html + 导航 171 入口。）
约定：AGENTS.md 是放置规则权威；strata 分层自 2026-11-03 启用；TerraZero 复刻 effort 活图在 `.wayfinder/map.md`（已完成）。**裁决真值在 `docs/adr/0001-0015`**。

## Where（现状）

- **官方 255 恢复生产可用**：`NUPLAN_VAL_DB_DIR=…/nuplan-v1.1-val-extracted-retry-3/…/cache/val` + 108 好库 log_names（`lanes/v14/val14_vegas255_log_names.txt`）；`t9_val255_coverage.py` 分母先量（102 子集时代结束）。
- **DA 裁剪资产**：`val14/bins_da/`（4 城内核真值 thin 后）、`realmaps/bins_z_da/` + lane `bins_mix16n8_da/` 池；builder 补丁 `--da-clip {off,full}`（字节回归 md5 全等；测试 12 例 lab42 全绿 + 本地 447 绿）。
- **读数矩阵**（lab42 `val14/{E3_oldbin_255,E3_da_bin,L4_oldbin_255,L4_dabin_255b,C1_da_180M,C1_old_bin}/`；本地拷贝 `artifacts/da-clip/`）：E3 0.6561 仍最高；C1 DA 0.9490/无责碰撞/TTC 全场最高、making 0.6863 L 系最差；L4@旧 255 全量首读 0.6296。
- **审计**：`lanes/l4mix/artifacts/l4mix/da_audit_{C1,L4old}.json`（C1 泄漏 0.008% / L4@旧中心口径全零 ⇒ 剩余官方 DA 失败 = 角级小越界，另一机理）。
- **链条**：`t9_{c1_chain,val14_queue_a,val14_queue_b,val14_run_da,rebuild_da_chain,build_da_bins,fence_all}.sh`（跑动中改脚本断裂教训已入 lessons——队列 B 曾手动补发）。
- TT-2b：`--guard-fail skip` 仍待 owner 批（本轮未动）。
- lab42：GPU 空闲；内核/基线/车道 overlay 约定不变（AGENTS.md）。master 基线 = 上游 PufferDrive `3.0` @ `2c1ca3e4`；本地领先 origin 未 push（发布权 owner）。

## Docs 台账

- `docs/adr/0015-da-clip-mechanism-confirmed-stop-latch-tradeoff.md`（2026-12-01）。
- `docs/lessons.md` +4（12-01：跑动中改脚本、val bin 内核真值 thin、对照基线同 override、几何工具坐标系/粒度声明）。
- handoff：`.scratch/handoff/2026-12-01-da-clip-c1.md`（三道门全程：提案 v2.1 双评审存 `.scratch/proposals/`）。
- 可视化：`artifacts/da-clip/index.html`（六跑矩阵 + DA 翻转 + 机制面板 + 审计）→ `artifacts/index.html`（171 入口）。

## Next（下一步）

- **待 owner**：① C2 立项（offroad_behavior 解耦：DA 边进 obs+reward、去 stop-latch 硬冻结——ADR-0015 §3；单变量带对照）；② push origin（本地多提交）；③ TT-2b `--guard-fail skip`；④ 主轴下一步裁决（C1 负结果后：C2 vs 异质 sim-agent 的优先级）。
- **代理可继续**：C2 预研（offroad_behavior=ignore 的 reward 通道核查——offroad_rate 指标与 reward_offroad 分量的分离读法）；P8 回放 spawn 适配探针（提案欠项）；C1 vs L4 卡住集对比（保守化形态：红绿灯起步/汇入场景分布）。
- 雾区序不变：异质 sim-agent（与 v4 合流）；外部验收；log→map；E1a/E1b。

## Long-term（长期不变量）

- **双目标**：①复现 TerraZero；②可部署、真实运营 log SOTA 的 planner。**验收口径（owner）**：安全+效率并重（物流/载人），速度贴车道限速顶格，瘫痪型保守不合格。
- 方法论铁律：全量+eval 双面判读（探针读瞬态）；内核钉死+热路径零 malloc；上游只读；**模型优劣以带外部对手的尺子为准（ADR-0013）；「冻结/无碰撞」类判读读内核 episode 级账本（ADR-0012）；数据/指标类结论走三道门（提案-双评审-fresh 验证，存 `.scratch/proposals/` 三件套）**；bin 上评测前分母先量 + 内核真值 thin（ADR-0015）。
