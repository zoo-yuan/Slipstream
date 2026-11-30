# 评审 · council-glm（v1，2026-11-30 夜）

裁决：**refine**（问题值得做；量法在错误对象上过度配置、差分证据上欠度）

## 逐条（原文要点）

**center 指标近乎重言式**：bin 车道 = 同一 GPKG baseline_paths 逐字拷贝（gpkg_lanes 直读、
decimate 只减顶点、cell cap 明文不删 lane、坐标纯平移）→ lane_center_fidelity 实测 (a)
审计自身帧换算 (b) nuPlan DA 是否覆盖自家 baseline（全体 val14 智能体共享属性，对 L1/E3
差分无解释力）。坐标分支已有结构守卫（planner 注册 origin 残差 <0.5m 硬停），提案 5m sanity
比现存守卫松 10 倍。

**欠度**：模型训练学的是内核对象（5m 网格 lanes+type-21 edges + 边界驱动 offroad 几何），
提案全程不看 road edge。唯一有差分意义的是 corner/宽度（bin 宽度=面元 area/length 均值宽、
connector 借入口车道宽）。

**可删**：点级双率、HTML 摘要页、每车道明细、前 20 样例表、4 城扩测。
分母 type∈[0,9] 已核安全（nuplan_bridge.py:32-34：lane=2? 实为 [0,9] 纯 lane 集，
4583 与 README 基线 2039+2544 吻合）。

**三态门有洞**：center∈[0.90,0.95) 且 corner 不触发宽度缺陷时落不进任何态；center<0.90
若过 5m sanity 后触发，第一嫌疑是审计自身帧错而非 bin 错位，却会点燃修复臂。

**vs IoU**：不建议（DA ⊇ 车道+路肩设计使然，IoU 被路肩语义支配）。正确族 = 在失事点做
包含判定——141 个违规场景逐违规点问「该点在 bin 车道±width 包络内 / 内核路网格上 /
两者之外」（与旧 t7_val14_da_audit.py 的区别：两侧都用几何量，不用已证伪的内核 offroad 标志）。

## 最简等价量法

两个数：① 20 车道最近距 sanity（≤1m 对齐 0.5m 注册守卫）② corner 入 DA 率（首末+中点
采样）；预登记双过线即「线索 2 削弱」；真正的差分判别器是失事点双判定。
