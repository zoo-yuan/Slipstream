# 评审 · council-deepseek（v1，2026-11-30 夜）

裁决：**refine**（准予进入实现，但探测几何必须先改）

## 逐条（原文要点）

**① 测的是错的几何量（必须改）**：内核 offroad 判定不是 lane polygon 包含，而是自车运动盒
跨越 ROAD_EDGE_BOUNDARY 折线（drive.h:4202-4214 `is_road_edge(element->type)` →
`check_segment_crosses_moving_box`；nuplan_bridge.py:34 ROAD_EDGE_BOUNDARY=21）。内核
「可行驶区」= boundary type-3 折线围成的路面。改法：主探针 = bin 的 ROAD_EDGE_BOUNDARY
折线点到 nuPlan DA 边界的距离分布（boundary-ε 距离而非包含）。

**② widths 语义算错且方向反**：val14_build_city_bins.py:329 `area / geometry.length`——
shapely Polygon.length 是周长不是中线长 → width ≈ 真实宽度一半（3.5m 车道算出 ~1.7m）；
connector 借入口车道宽（:345）。bin 车道偏窄非偏宽；「宽度过宽」分支测反。改法：删该分支
或逐站位比对官方宽（polygon.area/中线弧长）；单独上报 area/perimeter bug。

**③ 四角太粗**：首末 4 点测不到弯曲车道中部与 connector 扇形面。改法：全站点 ±width/2；
lane 与 lane_connector 分开报。

**④ API 语义未钉死**：points_in_layer 未必存在（9.6 常用 is_in_layer）；drivable_area 是
派生层，builder 只加载 baseline_paths/lanes_polygons/lane_connectors/boundaries/
stop_polygons/crosswalks。须钉死 contains-vs-intersects；20 万点 contains 需 unary_union +
STRtree。

**⑤ 阈值盲区**：<0.90 中心阈值与 5m sanity 测不出亚米级平移。改法：sanity 改连续量
（最近距 median/p90）；corner ε≈0.05m（UTM 664740 的 float32 ULP≈0.06m）。

已核实链条（无需改）：纯平移无旋转（:230-233）；origin=decimate 前全 lane 点均值进
fingerprint（:509-510,:536）；cell cap 只删非 lane；4583=baseline_paths 全量。

## 最可能翻转结论的一句话

现方案测 lane-polygon 包含而内核可行驶区由 ROAD_EDGE_BOUNDARY 折线界定（drive.h:4202），
「center/corner 保真 ≥0.98 → DA 不是崩因」的结论在换成 road-edge-vs-DA-边界探针之前不成立。
