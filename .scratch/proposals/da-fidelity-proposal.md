# 门 1 提案 v3 · 可行驶区保真审计（da-fidelity，2026-11-30 夜 · 线索 2）

> v1 双 refine（deepseek：探针错层/widths 半宽 bug/四角粗/API 语义/阈值盲区；glm：center
> 重言式/欠度/可删项/三态门洞）→ v2 双探针 → deepseek 二轮 refine（探针 B 的包络代理
> 仍错层 + A2 近重言式且对 sparsification 幸存者偏差盲 + 官方侧语义未对齐）→ 本 v3。
> 分母先量（2026-11-30 22:15）：GPKG boundaries 全量 12092 行 vs bin type-21 现存 9391
> 段（差 2701；精确 road-edge 类差分待实现时按 builder 同一类型映射数）；bin lanes
> 4583 = baseline_paths 全量；L1 失败回放 242 个；官方 DA compliance = 4 ego 角 +
> 0.3 m 容差（g1_metrics.py:91-92 注，drivable_area_compliance.py:68-85）。

## 问题与共识范围（不变）

检验「整城 bin 的可行驶区与 nuPlan 官方 DA 几何错位 → L 系 DA 合规崩（L1 0.44 vs E3 0.86）」。
只审计不修复。

## 量什么（v3：两探针，deepseek 二轮全部吸收）

**探针 A（几何错位 + sparsification 差分，连续量）**
- A1 sanity（不变）：bin lane 中心点（+origin → GPKG frame）到 baseline_paths 折线最近
  距 median/p90（>1 m = 坐标系/版本错，中止）。
- A2a 几何错位（v2 的 A2 降级为辅读数，deepseek：近重言式——type-21 是 boundaries
  逐字拷贝、DA 同源，距离恒≈0，仅作验证）：bin type-21 折线点到 DA polygon 边界的
  距离 median（预期 ≤0.5 m；>1 m = 版本/坐标系错，与 A1 同中止条件）。
- **A2b sparsification 差分（新增主读数；deepseek 三轮 F3）**：GPKG 侧分子分母**都限定
  boundary_type_fid==3（road-edge 类，builder :392-395 映 type-21；其余 boundary 映
  ROAD_LINE_UNKNOWN(10) 不入分母）**的行数 vs bin 现存 type-21 段数 → 丢弃率。
  粗差分 2701/12092（22.3%）分母含非 road-edge 类，仅作预览；实现按 F3 收窄。丢弃率
  直接量化「内核路面上被挖出的边界缺口」。

**探针 B（差分判别器，主读数；bin 侧换离线重放跨界判定——deepseek 二轮必须项）**
- 样本：L1 失败回放 242 个的 ego 逐帧姿态（x,y,heading,len,wid 均在回放 agent_f32
  col0/1/3/4/5；ego = agent_i32 col3 唯一 active 行，b5b324c 已钉死）。
- 官方侧（对齐被解释指标）：**4 ego 角点 × DA polygon，0.3 m 容差**
  （与 devkit drivable_area_compliance 同式：任一角在 DA 外超容差 = off_DA）。
- bin 侧（内核同层近似）：**ego 静态盒 × bin 现存 type-21 折线段相交**（等价
  drive.h:4208 check_segment_crosses_moving_box 的逐帧静态近似，带 z 门 |Δz| < Z_BUFFER=4.0（constants.h:291，drive.h:4208 同常量）；
  **扫掠近似（deepseek 三轮 F1）**：对 prev 与 cur 两个姿态盒各做一次 shapely
  intersects（取并）近似 check_segment_crosses_moving_box 的运动扫掠（drive.h:1705
  sweep ⊇ cur 静态；残余近似**低估 off_bin、高估 off_DA∧on_bin**（朝增强偏，非保守）——
  写进 caveat）。
  **自然测到 A2b 的缺口**：缺口区的边界被丢，盒不交任何段 → on_bin（bin 认为没出界）。
- 车道包络（v2 方案）降级为附注列（对照用）。
- 联表：off_DA∧on_bin（主）、off_DA∧off_bin、on_DA∧off_bin、on_DA∧on_bin；
  点级 + 场景级均值两口径，分母全报。

## 判定规则（v3，预登记）

- **线索 2 增强**：B 的 off_DA∧on_bin ≥ 0.10 **或** A2b 丢弃率 ≥ 0.10（边界缺口 ≥10%
  ——训练时内核路面缺边界 → offroad 罚的覆盖面系统性缺失）。
- **线索 2 削弱**：B 的 off_DA∧on_bin < 0.02 **且** A2b 丢弃率 < 0.02 **且** A1/A2a
  ≤ 1 m（错位与缺口都不成立 → L1 越界主因在执行侧 → 资源转保守化假说）。
- **中间带**：其余情形，描述性上报，owner 裁决。
- 官方/官方侧语义差已消除（同式同容差）；预登记 `pre_registered: true`。

## 产物（v2，砍到最小）

`scripts/t7_da_audit2.py`（跑 lab42，CPU）：
- CLI：`--bin <bin> --fingerprint <json> --gpkg <map.gpkg> --replay-glob <glob> --out <json>`
  （全参数化，无写死路径）。
- 输出 JSON：A1/A2 距离分位数；B 联表四格比例（点级 + 场景级两口径）+ 分母；off_DA∧on_bin
  样例 10 条（token/帧/坐标/距最近 lane）；`widths_bug`（finding：area/perimeter 半宽，
  val14_build_city_bins.py:329，独立上报不改代码）；`proxy_caveat`（bin 侧双层代理的局限）。
- 可视化：并入 `artifacts/index.html` 导航的 JSON 摘要（不做独立大页，glm 可删项）。

测试 `tests/unit_tests/test_t7_da_audit2.py`（本地，不依赖 devkit/geopandas——几何部分注入
假判定函数）：
1. 车道包络判定：直线 lane（width 4）包络内/外点各 1；
2. 联表聚合：合成 3 点（on/on、off/on、off/off）→ 四格数；
3. 场景级聚合：长场景 100 点 1 越界 vs 短场景 10 点 5 越界 → 场景均值不被长场景支配；
4. 坐标平移：bin+origin 断言；
5. 真实 smoke：一个 L1 回放读 ego 轨迹（bin frame）帧数 > 10（拉一个回放到本地）。

## 失败模式（v2 更新）

1. **坐标/版本错位**：A1 连续量守卫（>1 m 中止）；GPKG 版本一致性（9.15.1915 现场唯一）。
2. **bin 侧代理失真**（deepseek①）：车道包络 ≠ 内核 offroad（运动盒跨界 + 路肩不在车道）。
   防御：双层代理（包络 + road-edge 距离）+ 产物 caveat；结论措辞绑「包络」不绑「内核」。
3. **边界语义**：DA polygon 用 shapely `contains`（strict）——轨迹点恰在边界（UTM 66 万米
   量级 float64 精度 ~1e-10 ✓ 无虞；shapely 用 prepared geometry）。
4. **样本偏置**：L1 回放 = score<0.9 失败集（非随机轨迹）——**这正是我们要的失事点**
   （glm：在失事点做判定）；但「off_DA 率」不可与全体场景比，联表内部比例自足。
5. **widths 半宽 bug**：包络用 widths/2 会偏窄 → off_bin 偏高 → off_DA∧on_bin 是**保守
   低估**（方向上对我们不利——增强结论若成立则更实锤；写进 caveat）。

## 前置条件（已核）

- GPKG ✓（maps_root/<city>/9.15.1915/map.gpkg，drivable_area 32214 faces）；
- bin/fingerprint origin ✓（val14/bins，训练=评测 bin 同源已验）；
- L1 失败回放 242 ✓（lab42 val14/L1_vegas/shard_*/obs_html）；
- shapely 2.2.0 ✓（lab42 venv）；跑在 lab42（新建 daudit lane）。
