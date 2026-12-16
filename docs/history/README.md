# 研究沿革、证据与续接

[回到首页](../../README.md) · [当前研究决策](../research.md) · [当前执行计划](../plan.md) · [复现入口](../reproduce.md)

本项目从机器人训练加速中提出独立的研究问题。读取顺序为当前决策、实测证据、待检验方案。早期报告保留当时的推断、未决项与试验顺序。若不同版本在初步判断上有差异，本页说明更新理由。

## 时间与身份

| 阶段 | 留下的工作 | 如何使用 |
|---|---|---|
| 原 MPC+RL 的早期提速、V2 | [早期双路](../../results/terrain_memory/p08/acceleration/README.md)、[V2 原版复跑和跨批次故障](../../results/terrain_memory/p08/acceleration_v2/README.md)、[闭环翻转](../../results/terrain_memory/p08/acceleration_v2/closed_review.md)、[六路和更多进程](../../results/terrain_memory/p08/width14.md) | 区别方法引入的偏差与原求解器自身的重复噪声。保留失败的阈值与输入 |
| 原 V3 的冻结试验和证据 | [冻结计划](../research/20261215-p08/V3_AFTER.md)、[方法](../research/20261215-p08/V3_METHOD.md)、[开发机结果](../../results/terrain_memory/p08/acceleration_v3/README.md)、[正式短测数据](../../results/terrain_memory/p08/v3_paper/audit.json) | 实验冻结源 3ae68421af29，公开短测证据 7fbcb3a48；二者不是同一个提交。历史计划的部署说明只适用于原仓库 |
| 独立研究一 | [最初构思](../../studies/V3_PAPER.md)、[V3 图解](../../studies/V3_EXPLAINER.html)、[独立复算报告](../../studies/v3/V3_独立研究报告.md)、[早期投稿判断](../../studies/v3/04_投稿判断与最小实验.md)、[D57 时间线](../../studies/v3/05_D57长测与回执.md) | 复核八种布局、384 份初态和 3,072 行日志。原始摘要含时间戳。后续实验不从旧的 running 状态推断成功 |
| 独立研究二 | [先导设计](../../studies/adaptive/00_先导设计.md)、[研究总结](../../studies/adaptive/README.md)、[初步卡时规划](../../studies/adaptive/03_PRO6000验证计划.md) | 真实冻结权重的局部信号、梯度和虚拟位移。更细参照的反例使下一轮改为先固定时钟、扫描求解容差 |
| 底层技术与独立建仓 | [初始设计全文](initial-design.txt)、[底层实现审查](../solver.md)、[系统文献](../systems-literature.md)、[预算隔离](../scheduler.md) | 采纳原设计中的数学、CUDA、CPU–GPU 和调度路线。初始设计为原始讨论稿。其中的估算、当时条件及未实施方向不能作为本项目新成绩 |
| V3 512 轮补充核查 | [长测报告](../v3-long.md) · [结果与发布件](../../data/v3_long/README.md) | 早期记录的 F 运行中状态已经更新。独立四份、A 四份与 F 二十四份只有 8013 四个处理为长程配对 |
| 新研究 RF-01 到 RF-06 | [实验身份与配置](../../config/rf_study.json) · [阶段计划](../plan.md) | 等待新卡安排。未用旧系统发票、没有新机长测结果 |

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
| [robofidelity](../../robofidelity/) | 现在的静态门槛、数值风险基线和私有配额 CPU 参考实现 |
| [tools](../../tools/) | 离线审核、Release 校验和数据重算，默认不触发原实验程序 |

studies 中历史 Markdown 增加了采样时间提示并调整相对链接。分析脚本改为仓库相对路径或环境变量，旧 SSH 复核的主机名改为显式配置。独立研究数值 JSON、图解和源设计原文保留。sources.json 的 study 项列出导入前的原始哈希。复现步骤以当前[复现说明](../reproduce.md)为准。

早期 V3 发布的基准、先导研究和本次预算回放要分别引用。论文若采用这些材料，需披露共享机器人与相同父检查点，不能把两种处理算成两组独立训练种子。控制稿与系统稿分别回答停走策略效果、以及求解预算和调度对学习结果的影响。
