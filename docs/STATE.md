# STATE

As-of: dae302d（2026-11-27→12-01 三仗解剖行进缺口：L3S 剂量四臂 lr5=0.6154 全仓第二但行进 0.51–0.56 与剂量无关、卡住集 97% 重合；交互密度假说三道门 **weakened**（b5b324c，卡住场景起点密度反而更低）；DA 保真审计 four-gate **intermediate+22× 差分**（55a90a4，几何错位/抽稀干净否定、L1 特异 7.9% off_DA∧on_bin vs E3 0.36%、bin 路面局部超出 DA）；L4 排练配比臂 102 子集与 E3 打平 0.6783/0.6791、making 0.843 L 系最高——**处方 = bin DA 裁剪 × nuPlan 曝光**（ADR-0014）。val 库三源外部损毁（extracted 删 204 db/val_good 空壳/13 malformed+61 缺失），官方 255 口径暂不可复现。汇报纪律生效：每次汇报带可视化产物，实验入口 artifacts/index.html。）
约定：AGENTS.md 是放置规则权威；strata 分层自 2026-11-03 启用；TerraZero 复刻 effort 活图在 `.wayfinder/map.md`（已完成）。**裁决真值在 `docs/adr/0001-0014`**。

## Where（现状）

- **L3S 四臂 + L4 读数**（ADR-0014）：lab42 `val14/L3S_*` 表 + 本地缓存 `cache/val14_scn/`；L4 run 在 `lanes/l4mix/artifacts/l4mix/`。lr5 剂量 = L3 系标准配置；RM_mix_ft_n8 臂定义在 `t3_sweep.py`。
- **诊断工具**（全部带测试）：`t7_val14_scenario_cmp.py`（分场景对照）、`t7_val14_cmp_report.py`（交互主页 + 57 卡住回放画廊 `artifacts/val14-scn-gallery/`）、`t7_density_diag.py`、`t7_da_audit2.py`（跑 lab42 daudit lane：GPKGMapsDB 栅格 DA + 双盒扫掠）、`t7_artifacts_index.py`（导航页，实验收尾必重跑）。
- **TT-2b（结构线）**：数据侧根因已修（agent_i32 col7 非槽位映射——经验解析 `_resolve_ego_and_slot`，b895c4a；run_0 128/128 全过 speed guard）；剩余每 run ~1 教师对齐失败挡在默认 abort——`--guard-fail skip` 仍待 owner 批。
- **val 库状态（lab42）**：extracted 缺 61/108（同机外部删 204）、val_good 为 129 字节空壳、13 个 malformed；`scenario_filter.log_names` 108 好库名单在 `lanes/v14/val14_vegas255_log_names.txt`（`l3s_val14_run.sh` 自动带）。
- **lab42**：GPU0/1 均可用（4090）；`NUPLAN_VAL_DB_DIR` 已钉 extracted 路径；queue 的 LANE 已改自推导（023386f——硬编码曾调到旧 lane 脚本）。内核/基线/车道 overlay 约定不变（AGENTS.md）。
- master 基线 = 上游 PufferDrive `3.0` @ `2c1ca3e4`；本地领先 origin 多个提交未 push（发布权 owner）。

## Docs 台账

- `docs/adr/0014-progress-gap-anatomy-dose-density-da-exposure.md`（2026-12-01）。
- `docs/lessons.md` +4（12-01：单引号 bash -c 嵌套截断、queue 跨 lane 硬编码、cosim 回放标志位第三次翻车（已部分结构化）、共享数据基设防）。
- handoff：`.scratch/handoff/2026-11-30-interaction-density.md`、`2026-11-30-da-fidelity.md`（三道门全程：提案/双评审/验证存档在 `.scratch/proposals/`）。
- 可视化入口：`artifacts/index.html`（170 入口）→ val14 对照画廊 / density_diag / da_audit / 各实验 run。

## Next（下一步）

- **待 owner**：① ADR-0014 组合臂立项（bin DA 裁剪 × nuPlan 曝光——builder 以 DA polygon 约束可走区 + mix16n8 池）；② val 库修复（与同机用户协调：删 204 db / 空壳 / malformed 三源）后补 L4 官方 255 读数；③ TT-2b `--guard-fail skip`（~4/768）；④ push origin；⑤ 主轴裁决（ADR-0013/0014 输入齐）。
- **代理可继续**：组合臂 bin 构建可行性（DA 裁剪进 `val14_build_city_bins.py` 的 patch 层）；102 子集口径的 E3/L4 深挖（哪些 token making 差）；TT 数据侧 build→训→评（skip 批后）。
- 雾区序不变：异质 sim-agent（与 v4 合流）；外部验收；log→map；E1a/E1b。

## Long-term（长期不变量）

- **双目标**：①复现 TerraZero；②可部署、真实运营 log SOTA 的 planner。**验收口径（owner）**：安全+效率并重（物流/载人），速度贴车道限速顶格，瘫痪型保守不合格。
- 方法论铁律：全量+eval 双面判读（探针读瞬态）；内核钉死+热路径零 malloc；上游只读；**模型优劣以带外部对手的尺子为准（ADR-0013）；「冻结/无碰撞」类判读读内核 episode 级账本（ADR-0012）**；数据/指标类结论走三道门（提案-双评审-fresh 验证，存 `.scratch/proposals/` 三件套）。
