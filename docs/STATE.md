# STATE

As-of: 98abd1b（夜班双卡战役：E3@4×=v5 最强 ret 5.32/速度 4.71(+88%)/coll 0.0018；16× N=2 闭环 → ADR-0009；效率轴+SPACeR 双采纳 → ADR-0010）
（2026-11-21 夜战：**E3 vegas 255 场景官方口径首读** score 0.6561（PDM 类：progress 0.657/comfort 0.776 弱项，speed 0.999/direction 0.986 强项）；**IL-BC 10 袋关轴**（标签 73.5% 单类退化实锤，BC 对基座无害 clean +0.18 → BC-as-regularizer 备选）；**route 折返 bug 修复**（方向过滤+禁 re-entry，3046 曾 6 折返）；冻结诊断链补 obs int16 反量化 bug 修复；E5 剂量臂+vegas serial 因 GPU 故障两度中断（GPU1 Unknown Error 复发+整机重启循环）；lab42 不稳定期 watchdog 监听）
（2026-11-19 晚：**G1 类型化落地**——Apollo perception 按类入 bin（2979 袋=143车+31骑行+4行人+216锥桶静态 objects，TRAFFICCONE 实为最大类）；viewer 三形分绘+导航绿线终通（五连环坑：zlib打包/锚失配/pyc/索引误用/变换外绘制——viz 交付立新门：playwright 截图+像素计数）；G1 冻结判读：3016 走通 0.945 / 3 停车袋合理 / 5 袋真冻结（3016 vs 3046 对照对在案）；S 链完（S1 4.42 低于 E3 基座 5.33 碰撞升10x，锚定疑过度收缩，S4 对照未跑）；val14 190 chunk 缺口三源全灭等 owner 源头；FAQ.md Q1-Q6 活文档启用）
（2026-11-18 晚：**val14 零样本链路全通+首分在手**——16× 冠军 32 vegas 场景全计分（drivable 1.0/coll 0.9375/TTC 0.9375/舒适与进度 0.63-0.66 弱项）；两级 bin 抽稀+uint32 缓存（golden 双实证护航）；bag 审计三门闭环 99.30%；cap2048 关闭（等步数+6%不敌 16×）；mix-1600 终口径 2.796；MAX_ENTITIES=64 系训练语义（512 双机破 golden 实证）。P4 全量差 190 chunk（owner 侧）
（2026-11-17：owner 立项物流效率口径；v4 自博弈与 v5 效率轴均代码就绪等 GPU；SPACeR KL 锚定已采纳待提案；lab42 内核已重建同步）
约定：AGENTS.md 是放置规则权威；strata 分层自 2026-11-03 启用；TerraZero 复刻 effort 活图在 `.wayfinder/map.md`（已完成）。**裁决真值在 `docs/adr/0001-0010`**（基底/配方v1/执法/运行时独立/奖励区间旋钮谱系/保守吸引子/熵破解配方v3/步数硬通货/规模轴16×收官/效率轴+SPACeR 双采纳）。

## Where（现状）

- **规模轴 III 完成（2026-11-12/13 夜，owner 授权窗口）**：R 配方 s42 @16x256 face，**16× = 新双面冠军 ret 2.978/2.792（400 场景大样本，coll 0.0000/0.0023，dnf 0.0005/0.0182，goals 2.89，速度 2.83）**；规模曲线 1.20→1.33→2.11→2.42→**2.98（16×）**→**2.49（32× 回落）**——**步数硬通货汇率在 16× 拐头**，32× 后期训练 ret 波动提示超长程 lr 不退火不稳。权重：lab42 `artifacts/t3-f16-16x/`（16×s43 复现断点在盘 76% 停）；32× `artifacts/t3-f16-32x/`；8× `artifacts/t3-f16-8x/`。交接页 `.scratch/handoff/2026-11-13-night-scale-III.md`。
- master 基线 = 上游 PufferDrive `3.0` @ `2c1ca3e4`；`upstream` 只读；**lab42 双机线**：`zoo@192.168.202.42:/home/zoo/rino_we/808-Scale-AD/Slipstream`（2×RTX4090，同步走 `git push lab42` + `scripts/sync_lab42.sh`；父目录有他人项目勿动；192 核）。
- **配方 v3 双冠军 N=2（ADR-0008）**：R@4× s42（8×128）**2.113/1.825**、s43（16×256）**2.100/1.909**；碰撞 0.0004-0.0015、dnf 0.011-0.021。规模曲线未饱和（1.20→1.33→2.11）；**总步数=硬通货，面轴=墙钟优化（+20%）**，双卡并跑另有 SPS 争用（87K→45K）。8×（1.95e9）断点在盘等卡（artifacts/t3-f16-8x，323M/1946M）。冠军权重本地+lab42 双份（含 config.yaml）。
- 渲染验收在位：`artifacts/2026-11-11-NIGHT-REPORT.html` v3 + 冠军回放画廊 render-CHAMP{,2}（同 8 场景 vs B 基线）。
- **GPU 现状（11-12 晚）**：lab42 两卡均已让出（1 号→strata 服务，0 号→高优任务），本地 3060 已让；全部战役进程消零。
- **夜间链与断点**：`scripts/night_chain.sh`（8×→16×→cap2048→16xs43，硬停 10:15）；**cap2048 容量臂 CUDA OOM×2 DEAD**（backbone 2048 与 strata 共卡无 headroom；重试需独占卡或 backbone 1536 折中）；夜间战役过程 `.scratch/night-2026-11-11.md`；复现（R@1× 三种子 0.86-1.28 安全带紧密；R@2× N=2；S@s43 紧密）。
- 内核旋钮谱系：T1 progress → T6 offroad → T7 collision（默认位级=legacy；本树 sha `02786a05…`，lab42 自建 sha 不同——跨机相对比较成立，锚点重定仍待 owner）。
- 评测资产：`t3_eval_ckpt`（carla_fast 双面）+ `t4-16x-bigeval`（16× 冠军 400 场景大样本）；v2 弧线证据（t2-*）在案（ADR-0006）。本地 CPU eval 不可行（13.6min/场景）。
- **侦察定论（.wayfinder/research/）**：`val14-data-recon.md`（路径① = 数据工程日：val split/地图/carl_nuplan 三缺口，公开镜像全查无 val，AWS 需注册；nuPlan train 1.5TB 在 lab42 `/media/pc/data2/rino_we/nuplan`）；`selfplay-v4-findings.md`（提案②修正：训练实为同策略 naive self-play（非 IDM），真实缺口 = 群体同质化，v4 = SPACeR 参考锚定快照池，pufferl Python 层改造 1-2 天）。

## Docs 台账

- `docs/2026-11-03-Terra系列全景与PufferDrive落地路线.md`（冻结）；`.wayfinder/research/` 六份。
- `docs/2026-11-12-量级改进路径提案.md`（冻结提案，待 owner 评审；决策点 5 项；夜间执行后两处修正见 research notes）。
- `docs/2026-11-13-北极星对齐与数据轴裁决输入.md`（冻结：两星距离评估 + val14 四问 + Apollo bag 格式要求/owner 清单；北极星距离条首条存档）。
- `docs/2026-11-13-SOTA模型规格与ONNX导出及评测方法.md`（实证：obs 821 布局/12 类动作/7.6M 参数；ONNX 导出脚本 `scripts/export_onnx.py` + ORT 对拍 8.6e-6；评测面构造与指标计算逻辑）。
- `.wayfinder/research/selfplay-v4-findings.md` + `val14-data-recon.md`（2026-11-13，路径②①实况修正）。
- 夜间战役过程叙事在 `.scratch/night-2026-11-11.md`（易碎层）。
- `docs/FAQ.md`（活文档，2026-11-18 启用：架构/数据口径问答，Q1-Q5 首版——训练地图/无 IL/Apollo 测试先行/资产口径/val14 现状）。
- `docs/adr/0009-scale-axis-closure-16x-n2.md` + `docs/adr/0010-efficiency-axis-and-spacer-adoption.md`（2026-11-18 蒸馏：规模轴收官 + owner 双采纳；E3 基座 pending）。

## Next（下一步）

- **待 owner**：①E3@4× 基座封定（lane_limit 任务下 S 系 α 重标与后续剂量迭代部坐此）；②数据双缺口：Apollo 采样 bag+HD 地图（log→map G1 点火件）、nuPlan val14 三件套（AWS 注册或上游搬）；③push origin（本地领先 95+）。
- **在途自动收**：cap2048-v2（1 卡 ~13:20 完，容量轴第三试）；mix-1600 重跑（t3_eval_ckpt 全套 hazard 面 ~15:00 完）。
- **代理可继续**：E3@4× 顶格率 replay（v5 验收门首个正式读数）；E3 vs 冠军画廊已交付（render-E3-4x）；S 系首跑等基座裁决；Y/Z 对照与 16×s43 N=2 已收。
- 增益轴排序（晨班后）：E 系剂量/步数迭代（若基座封 E3）> S 系 SPACeR 首跑 > 容量（cap2048-v2 判读）> v4 Z 半混合对照；规模轴已收官（ADR-0009）。
- 代码就绪件：v4 SelfplayMixer + v5 goal_speed_mode + SPACeR 锚定 + 顶格率管线（全部三门闭环，tests 226+ 绿）；已知缺口见 handoff 2026-11-17 §3（smoke 层无伙伴来源断言/Y-Z 与 v3 SPS 不可直比/快照池 epoch<interval 退化）。
- 已知缺口（验证者发现，见 handoff §3）：smoke 层伙伴来源无断言；Y/Z 与 v3 SPS 不可直比（compile 分裂+probe 不含自博弈）；臂 epoch<interval(50) 时快照池退化。
- 增益轴排序不变：容量（OOM 待解）> 自博弈 v4（代码就绪）> 超长程 lr 退火 > 堆规模（已过峰）；**新增：v5 效率轴（goal_speed）待裁决**。
- 「顶格率」指标待建；v3/16× 外部基准验证（val14）数据未到位。
- 雾区序不变：异质 sim-agent（与 v4 合流）；外部验收；log→map；E1a/E1b。

## Long-term（长期不变量）

- **双目标**：①复现 TerraZero；②可部署、真实运营 log SOTA 的 planner。**验收口径（owner）**：安全+效率并重（物流/载人），速度贴车道限速顶格，瘫痪型保守不合格。
- 方法论铁律：全量+eval 双面判读（探针读瞬态）；内核钉死+热路径零 malloc；上游只读。
