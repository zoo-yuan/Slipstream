# 提案 v2 · C3：分布假设双臂——C3a goal 尺度（零几何）+ C3b AOI 簇（几何粒度）

日期：2026-12-02 · 状态：v2（吸收 glm R1-R7 + minimax #1-#8；双臂拆分 = minimax #1 的
正交臂建议 + glm 修复版簇臂；锚统一为匹配对照 C1@DA）
v1→v2 关键变更：①锚错层修正——恢复门锚 = **L4@DA 同池平价**（0.6210/0.7804/0.92），大结果门 = E3 锚派生
（0.6361/0.8176），**C1@DA = 匹配对照与密度门基线**（0.5682/0.6863/0.9490），L4@old 降为
外部参考；②新增
**C3a goal 尺度臂**（`env.max_goal_spacing: 200→80`，零几何零密度，minimax #1：goal_source=map
下 ROUTE_TARGET_DISTANCE 是死代码，真旋钮 = 航点间距）；③C3b 过滤语义定为「DA 四源层
按保留 lane 足迹（buffer 5 m）过滤」+ 出框 exits 显式剪除（glm R1/R2 + minimax #5 的
KeyError/矩形墙/开口泄漏三难解法）；④密度门（minimax #4/D：collision_rate ≤1.5×C1
训练值，超则 making 不解读）；⑤goal-in-cell 覆盖率 + in/out 分割 making 预登记（glm R3）；
⑥选址指标 = 内核真值 5m cell load + spawn 烟测前置（minimax #7/#8）；⑦判定树补洞
（making ∈ [0.78, 0.83) 区间 = 「部分恢复」读数，不归因）。

## 0. 假设与双臂（分布假设的两个正交成分）

主假设（ADR-0016）：whole-city nuPlan bin × 密集同策略 self-play 的训练分布对行进不利。
拆两个正交成分，各一个单变量臂：

- **C3a goal 尺度臂（先跑，零几何）**：同 DA 池同语义，唯一变量 `env.max_goal_spacing:
  200→80`。假设：goal_source=map 在 whole-city 上产生城市尺度漫游链（小图上同配置
  天然街尺——E3 的 CARLA 镇就是小图），街尺 hop 课程对齐官方 255 的 maneuver 尺度。
- **C3b AOI 簇臂（几何粒度）**：mix16n8 池 nuPlan 部分 whole-city → **DA 裁剪簇 bin**
  （每城最密 2×2 km cell ×1，4 城 4 簇），其余全同 L4 配方（stop）。假设：街尺地图
  几何本身（lane 密度/路线结构）是保守化载体。

对照锚：**C1@DA = 0.5682 / 0.6863 / 0.9490**（匹配对照）。外部参考：E3 锚 0.6561/0.9176、
L4@old 0.6296/0.7922/0.9412（跨池，只作里程碑刻度不作门分母）。

## 1. 量什么

- 主读数 = 官方 255（retry-3 + 108 名单；eval 用 whole-city DA vegas bin 不变——两臂
  都只动训练侧）。
- **goal-in-cell 覆盖率（C3b，glm R3）**：per_scenario 的 expert route 与所选 cell 的
  交集比例分布 + in/out 分割 making（零成本：per_scenario.csv 已在产）。
- **密度门读数（两臂，minimax #4）**：训练 collision_rate ≤ **1.5× C1@DA 训练值 0.1363
  = 0.2045**，超则 making 不解读（C2 死因通道：密度↑→collision-latch 洪流）。
- **蹭栏/帧边仪器（C3b，minimax #5）**：审计 off_bin 总量 + 帧边 band（bbox 外 3 m 内）
  的 off_bin 占比单列。
- 两池差异表（glm R5，预登记防事后解释）：每 bin lane 数、finite_pair_fraction、内核
  真值 max cell load、agents/lane、MC 路线长 p50/p90（lane-graph 随机游走 N≥1000、
  死端即断——drive.h:1196 语义的近似，注明近似）。

## 2. 实现

### C3a（1 键）
`t3_sweep.py` 新臂 `RM_mix_ft_n8_da_gs80`：= `RM_mix_ft_n8_da` + `"env.max_goal_spacing":
80.0`。落盘后 grep 核实（C2 教训）。

### C3b（glm R1/R2 修复版）
1. builder `--aoi x0,y0,x1,y1`：
   - 保留集 = 与 bbox 相交的 baseline_paths 行（整条保留，不裁剪——glm R1）；
   - exits 剪除：connector 的 exit/entry 落在保留集外 → 显式剪（防 KeyError/死端悬挂，
     minimax #5）；no-exit 比例用 `lanes_no_exit` 字段记录（先例 t7_build_linyi_bins:273），
     兜底 = 死端 lane 降级为普通路（不做门）；
   - **DA 四源层按「与任一保留 lane 几何 buffer(5 m) 相交」过滤**（不按 bbox——glm R2：
     防接缝栅栏横切保留 lane 中段）；接缝只出现在所有保留 lane 之外；
   - DA 裁剪（full）/zone/thin 全继承。
2. 测试（红→绿，追加 `test_t9_da_clip.py`）：①保留 lane 中心线采样 ⊆ 过滤后 DA 并集；
   ②无 da_clip_edge 横穿任何保留 lane 中心线（glm R1 的两个可判不变量）；③exits 剪除
   后无悬空引用；④--aoi 后 lane 数 = bbox 内行数。
3. 簇选址：vegas 2 km 网格 × lane 密度，**内核真值 5m cell load ≤64 为硬约束**
   （minimax #7），取最密且互距 ≥4 km 的 1 cell/城；fingerprint 记录 lane 数/密度/
   MC 路线长（N≥1000 死端即断，近似声明）。
4. 构建：4 城 `--aoi` + `--da-clip full` → **gigaflow spawn 烟测**（Linyi 先例
   t7_build_linyi_bins:22）→ t7_rebuild（preload 门）→ `bins_mix16c4`（8 CARLA + 4 簇
   + 4 dup）。
5. 臂 `RM_mix_ft_n8_da_c4`（= C1 臂，唯一变量 map_dir）。

## 3. 判定规则（预登记；执行顺序 C3a → C3b）

- **G_a（C3a 恢复门）**：C3a@255 making ≥ **0.7804** AND DA ≥ **0.92** AND score ≥
  **0.6210**——全部 = **L4@DA 同池平价**（无 DA 池训练的 making 水平；锚出处 ADR-0015 表）。
- **G_b（C3b 恢复门）**：同阈值（vs **C1@DA 匹配对照**——同 DA 池同语义，唯一变量=簇池）。
- **G3 大结果门（任一臂）**：score ≥ **0.6361** AND making ≥ **0.8176**。
- **密度门（先于 G_a/G_b）**：训练 collision_rate > 0.2045 ⇒ making 不解读（C2 通道）。
- **判定顺序（互斥决策表，glm 确认轮补「部分恢复」行）**：
  - 密度门触发 → 本轮 making 作废（仅记训练健康度），C3b 改小 cell 或降 agent 数后再试
    （单变量保持）；
  - G_a/G_b 过而 G3 未过（making ∈ [0.7804, 0.8176)）⇒ **部分恢复，不归因**（既不宣布
    「主承载成立」也不宣布「被否定」——量级问题留给重复 run/课程化）；
  - G_a 过（且 G3 亦过或后续判定）→ goal 尺度是主承载候选；C4 = spacing 课程化 + C3b
    是否仍需另判；
  - C3a 败、C3b 过 → 地图粒度是主承载候选；C4 = 簇课程化；
  - 双败 → 分布假设的两个几何/任务成分均被否定 → 根因收敛到**对手质量（成分 #3）**
    ——v4/SPACeR 升主线建议（owner 裁决）。
- 单 run 局限：过门 = 方向性结论（C1/C2 同例，已入档）。

## 4. 失败模式

1. **C3a 剂量不足**：80 m hop 仍城市尺度（finite regen 链式漫游不止）→ G_a 不过的
   解读限定为「该剂量的 goal 尺度不是主承载」，非全盘否定（v2 新增限定，防过度归纳）。
2. **C3b 密度反噬**：cell 密度 5-15× ⇒ collision 洪流（C2 通道）——密度门前置拦截。
3. **goal-in-cell 低覆盖**：255 的 route 多在所选 cell 外 → in/out 分割 making 必读
   （out-of-cell 场景的 making 低是「没见过地图」而非「保守化」——glm R3）。
4. **AOI 边界伪影**：帧边开口/矩形墙/死端——三重仪器（帧边 off_bin band、no-exit
   字段、exits 剪除断言）。
5. **臂间可比性**：C3a/C3b 与 C1 的差异分别为 1 键/1 目录——diff 逐键审查（C2 教训）。

## 5. 前置条件

- [x] bins_da/官方 255/六跑对照在档；评测零改动
- [x] builder DA 裁剪/zone/thin 管线过门（本轮只加 AOI 层）
- [x] stop 语义 = 已证稳定点（C1）；ignore 已证崩溃（C2，不再试）
- [ ] AOI 测试红→绿 + spawn 烟测（实现门产出）

## 6. 产物清单

- 代码：builder `--aoi` + 测试、t3_sweep 两臂、`t9_c3_chain.sh`（C3a→C3b 顺序执行）、
  簇选址脚本（含内核 cell load 硬约束 + 选址图 PNG）
- 读数：C3a/C3b 官方 255 表 + in-sim 双面 + 差异表 + goal-in-cell 覆盖率 + 训练曲线
- 可视化：汇报页扩 C3a/C3b 行 + 三档判定 + 选址图；导航刷新
- 时间线：评审确认 → T0+20min C3a 开训（35 min）→ T0+1h C3a 官方 255（20 min）→
  并行实现 C3b → T0+2h C3b 构建+开训 → T0+3h C3b 官方 255 → T0+3.5h 报告。
