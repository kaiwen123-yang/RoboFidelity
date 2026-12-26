# 历史资料与证据索引

[回到首页](../../README.md) · [当前研究定位](../../RESEARCH.md) · [决策依据](../research.md) · [当前执行计划](../plan.md) · [复现入口](../reproduce.md)

**此页只供追溯。** 早期资料中的“下一步”“当前队列”和预计小时数均对应当时的实验，不能用于恢复 D54。现行任务范围只查[当前计划](../plan.md)，现场回执只按[接续步骤](../handoff.md)核实。

[从建仓前的 18 次 P08 开发和 11 个发布读起](origins26.md)，包含早期失败的速度检查、发布占位和后续主仓 24 个发布的逐件索引。

## 三机型原登记与后续验证

- 12 月 22 日的 [next22](../next22.md)、[cross22](../cross22.md)、[route22](../route22.md) 已有[独立交付复盘](../overnight23.md)，其中的自动衔接已执行过。12 月 23 日的[长期登记](../long23.md)保留 Go2、G1、Franka 各自的任务与计时口径。
- 12 月 24 日的[范围决定](../../RESEARCH.md)纳入灵巧手、跨机型和跨显卡。调参、封存和租卡时点查[验证设计](../validation.md)。[当天日志](../../logs/daily/2026-12-24.md)先记讨论，后记纳入规划，均不构成开跑指令。此前三机型版本可在[变更前的研究定位](https://github.com/kaiwen123-yang/RoboFidelity/blob/3dd876671e81d810988a575b577ebcf21a63f009/RESEARCH.md)查阅。

## 从旧入口找回资料

- 入口改版前的[首页全文](https://github.com/kaiwen123-yang/RoboFidelity/blob/9659fe63f7f5906b035e61267f91e08174a113b1/README.md)、[执行计划与 RF-01–06 细则](https://github.com/kaiwen123-yang/RoboFidelity/blob/9659fe63f7f5906b035e61267f91e08174a113b1/docs/plan.md)、[旧交接与服务器目录](https://github.com/kaiwen123-yang/RoboFidelity/blob/9659fe63f7f5906b035e61267f91e08174a113b1/docs/handoff.md)、[研究讨论](https://github.com/kaiwen123-yang/RoboFidelity/blob/9659fe63f7f5906b035e61267f91e08174a113b1/docs/research.md)固定到 9659fe6。在本地用 `git show 9659fe6:docs/plan.md` 等命令也能查原文。
- [12 月 22 日综合复盘](../acceleration-audit22.md)已收齐 88 组完整训练，列出早期三个发布来源、22 个本仓发布与视频证据。[更早的复盘](../acceleration-review22.md)只有 87 组。不同时间截面分别保留。
- 研究阶段 P1–P7 不代表队列次序。原 P08 为另一个项目的实验编号，旧 P0–P2 是早期补实验优先级。旧 RF-01–06 覆盖派发、性能、首差、预算、恢复和外评。R0–R3 是本轮验证名称，B0–B3 是公正比较所用的四种方法。

| 问题 | 旧报告和数据 |
|---|---|
| 策略为什么失稳 | [六起点](../rf-long-eval.md) · [8015](../rf-8015.md) · [跌倒曲线](../rf-curve15.md) · [严格评分](../rf-curve-score.md) · [旧新交叉](../restart-cross.md) · [动作诊断](../rf-policy-scan.md) · [首轮差异](../rf-first8.md) |
| 物理误差怎样进入学习 | [训练分解](../rf-train.md) · [容差](../rf-tolerance.md) · [反馈时钟](../rf-clock-phase.md) · [换席](../rf-swap.md) · [Newton 交换](../rf-swap-newton.md) · [PPO 更新](../rf-ppo32.md) · [先导反例](../event-evidence.md) |
| 步长与时序 | [GPU 混合](../rf-gpu.md) · [时间调度](../rf-temporal.md) · [GPU 时间](../rf-time-gpu.md) · [控制](../rf-time-quality.md) · [首轮 PPO](../rf-temporal-ppo.md) |
| 原始六方案与分段 | [六方案](../six-results.md) · [阶段终点](../stage-endpoints.md) · [完整外评](../stage-complete.md) · [逐世界](../worlds-results.md) · [方向与交互](../gain-results.md) · [续训](../quality-branches.md) |
| 第一、二批 | [行为方案](../behavior-design.md) · [筛选](../go2-balance20.md) · [全身误差](../longitudinal20.md) · [前期判断](../go2-dec20.md) · [新起点](../../data/behavior/README.md) · [配额对照](../../data/balance20/README.md) |
| 第三、四批 | [公共时钟](../clock20.md) · [联合方案](../joint20.md) · [共享尾段](../accel20.md) · [速度和预算](../acceleration20.md) · [首批完整审查](../go2-block1.md) |
| 第五至八批 | [双流](../fuse20.md) · [第五批筛选](../fuse20-screen.md) · [执行成本](../cost21.md) · [第七批](../impact21.md) · [第八批](../blend21.md) · [补充换人](../study22.md) |
| 历代设计与相关论文 | [七阶段](../rf-review.md) · [早期审核](../go2-review-plan.md) · [原始创新分析](../innovation-review.md) · [系统研究](../systems-literature.md) · [早期文献](../go2-dec20-literature.md) · [近期原文](../acceleration-design22.md) |
| 复现和原始输入 | [历史数据包](../../data/bundles.json) · [实验归档](../rf-archive.md) · [V3 图解](../../studies/V3_EXPLAINER.html) · [步长切换图](../../studies/adaptive/先导结果图解.html) · [复算说明](../reproduce.md) · [第三方文件](../../NOTICE.md) |

## 时间与身份

| 阶段 | 留下的工作 | 如何使用 |
|---|---|---|
| 原 MPC+RL 的早期提速、V2 | [早期双路](../../results/terrain_memory/p08/acceleration/README.md)、[V2 原版复跑和跨批次故障](../../results/terrain_memory/p08/acceleration_v2/README.md)、[闭环翻转](../../results/terrain_memory/p08/acceleration_v2/closed_review.md)、[六路和更多进程](../../results/terrain_memory/p08/width14.md) | 区别方法引入的偏差与原求解器自身的重复噪声。保留失败的阈值与输入 |
| 原 V3 的冻结试验和证据 | [冻结计划](../research/20261215-p08/V3_AFTER.md)、[方法](../research/20261215-p08/V3_METHOD.md)、[开发机结果](../../results/terrain_memory/p08/acceleration_v3/README.md)、[正式短测数据](../../results/terrain_memory/p08/v3_paper/audit.json) | 实验冻结源 3ae68421af29，公开短测证据 7fbcb3a48；二者不是同一个提交。历史计划的部署说明只适用于原仓库 |
| 独立研究一 | [最初构思](../../studies/V3_PAPER.md)、[V3 图解](../../studies/V3_EXPLAINER.html)、[独立复算报告](../../studies/v3/V3_独立研究报告.md)、[早期投稿判断](../../studies/v3/04_投稿判断与最小实验.md)、[D57 时间线](../../studies/v3/05_D57长测与回执.md) | 复核八种布局、384 份初态和 3,072 行日志。原始摘要含时间戳。后续实验不从旧的 running 状态推断成功 |
| 独立研究二 | [先导设计](../../studies/adaptive/00_先导设计.md)、[研究总结](../../studies/adaptive/README.md)、[初步卡时规划](../../studies/adaptive/03_PRO6000验证计划.md) | 真实冻结权重的局部信号、梯度和虚拟位移。更细参照的反例使下一轮改为先固定时钟、扫描求解容差 |
| 底层技术与独立建仓 | [初始设计全文](initial-design.txt)、[底层实现审查](../solver.md)、[系统文献](../systems-literature.md)、[预算隔离](../scheduler.md) | 采纳原设计中的数学、CUDA、CPU–GPU 和调度路线。初始设计为原始讨论稿。其中的估算、当时条件及未实施方向不能作为本项目新成绩 |
| V3 512 轮补充核查 | [长测报告](../v3-long.md) · [结果与发布件](../../data/v3_long/README.md) | 早期记录的 F 运行中状态已经更新。独立四份、A 四份与 F 二十四份只有 8013 四个处理为长程配对 |
| 12 月 16 日 RF-01 到 RF-06 | [原始设计配置](../../config/rf_study.json) · [旧阶段计划](https://github.com/kaiwen123-yang/RoboFidelity/blob/9659fe63f7f5906b035e61267f91e08174a113b1/docs/plan.md) | 原始设计保留 design_only。D54 现行实验另有登记，旧时数不能当作日期截止 |

**易混淆的 F。** 旧项目布局 F 为 3 个进程各 8 份策略；步长先导实验的 F 是 0.1 ms；新 RF-01 的 F 是开发主干 CONSTRAINT 对照。后续记录分别使用 legacy/layout-F、pilot/dt-0.10ms、RF-01/F 等完整标识。H1–H3 指研究假设，RF-01/H 仅指一个未实现的实验变体。

## 来源与导入说明

[原项目历史树](https://github.com/kaiwen123-yang/MCP-RL/tree/3ae68421af29ebf2884a30bfa7b9813e993b8c2c)中保留旧系统。此处 scripts、experiments、results 和 docs/research 下的快照按 [sources.json](../../data/sources.json) 逐文件绑定原 Git 对象。原代码的设备检查、历史任务名、目录和哈希校验保留。仅选取 V3 及其对照、依赖和证据，原平台的其他科学任务、视频、队列状态、密钥和历史 Git 全库不属于新的运行环境。已有大包在[原 Release](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-3ae68421af29)保留，避免重复镜像。

| 代码入口 | 范围 |
|---|---|
| [v3_order](../../scripts/p08/v3_order.py)、[v3_reduce](../../scripts/p08/v3_reduce.py)、[v3_solver](../../scripts/p08/v3_solver.py)、[v3_fusion](../../scripts/p08/v3_fusion.py) | 稳定行序、锥归约、早收敛与内核融合实验。后两者中的候选优化不全属于历史正式计时路径 |
| [v3_many](../../scripts/p08/v3_many.py)、[fast_vector](../../scripts/p08/fast_vector.py)、[v2_batch](../../scripts/p08/v2_batch.py)、[v2_graph](../../scripts/p08/v2_graph.py) | 学习器私有状态、共享推进、前后处理和反向图 |
| [v3_first](../../scripts/p08/v3_first.py)、[v3_ablate](../../scripts/p08/v3_ablate.py)、[v3_mixed](../../scripts/p08/v3_mixed.py)、[v3_validate](../../scripts/p08/v3_validate.py) | 首差、消融、换槽和异步重置 |
| [v3_worker](../../scripts/p08/v3_worker.py)、[v3_wave](../../scripts/p08/v3_wave.py)、[v3_selection](../../scripts/p08/v3_selection.py)、[v3_stage](../../scripts/p08/v3_stage.py) | 签名、计时、选择、长测和 E12 评测复用规则 |
| [studies/v3](../../studies/v3/) | 本地独立比较脚本、CPU 复原、旧版本摘要与逐项误差 |
| [studies/adaptive](../../studies/adaptive/) | 采集、精度分配、TD/GAE、梯度干预、参考敏感性、单步 Adam 及卡时计算 |
| [robofidelity](../../robofidelity/) | 数值风险、私有配额、跨机器人和接触求解等实现 |
| [tools](../../tools/) | 含审核、发布、训练和调度程序。离线复核只按复算说明指定的入口执行 |

studies 中历史 Markdown 增加了采样时间提示并调整相对链接。分析脚本改为仓库相对路径或环境变量，旧 SSH 复核的主机名改为显式配置。独立研究数值 JSON、图解和源设计原文保留。sources.json 的 study 项列出导入前的原始哈希。复现步骤以当前[复现说明](../reproduce.md)为准。

早期 V3 发布的基准、先导研究和本次预算回放要分别引用。论文若采用这些材料，需披露共享机器人与相同父检查点，不能把两种处理算成两组独立训练种子。控制稿与系统稿分别回答停走策略效果、以及求解预算和调度对学习结果的影响。
