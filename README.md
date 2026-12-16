# RoboFidelity

**哪些物理计算误差会真正影响机器人学习？如何用最低的计算成本减小这些误差？**

一次机器狗动作持续 20 毫秒，原仿真分 100 个子步执行。若让多数世界少算一些，哪些时刻必须精算才能保住换支、抓持或跌倒判据？当同卡加入另一批高难度任务时，原策略还能获得同样的计算预算吗？

RoboFidelity 研究**以学习质量为约束的可复现并行物理仿真**。核心目标是让多个独立的机器人策略共享 GPU，以更少的实际 GPU 时间达到同一外部评测标准。动作预算、物理可信度和失败率同时报告。

[核心研究问题与创新判据](docs/research.md) · [单卡 48–72 小时详细计划](docs/plan.md) · [代码与数据复现](docs/reproduce.md) · [研究数据发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-basis-20261216)

## 最新结果 · 512 轮训练

**D57 的 F 组已经完成。** 同一张 RTX PRO 6000，独立参考一波 4 份用时 1 小时 46 分，F 一波 24 份用时 2 小时 14 分。F 整卡稳态吞吐 **4.74 倍**，每份训练分摊的整卡时间降低 **78.90%**。这是大队列的收益，单波时延增加 26.62%。

公共种子 8013 的四个处理全部匹配。逐轮日志 2,048/2,048 对相同；本机独立解析 72 个检查点后，36 对快照的 324 对字段全部相同。其他 20 份没有独立长程参考。**不能将 4 份精确对照扩成 24 份独立重复，也不能据此推断机器人外部测试成功率。**

[完整长测与图表](docs/v3-long.md) · [签收与证据包](data/v3_long/README.md) · [计划修订](docs/plan.md) · [每日工作日志](logs/daily/README.md)

## 前期证据

| 观察 | 能够支持的结论 | 仍然未知 |
|---|---|---|
| **4.64×** 整卡稳态吞吐。48 份各 8 轮的 Go2 训练，含启停由 1,311.75 秒降至 286.12 秒 | 继承自 V3 的执行方案有实际工程价值。同卡、相同决策量，含启停为 4.58 倍。[原始记录](results/terrain_memory/p08/v3_paper/audit.json) | 单策略独占时延、相对最新官方方案的收益、长程质量等价 |
| **38 → 1** 个换支信号差异。每 16 个世界只给 4 个原精度名额 | 冻结策略的局部试验中，按预计学习信号选择能接近项目原计算结果。[先导试验](studies/adaptive/02_先导实验与推导.md) | 换成更细参考时优势明显削弱。减少 37.5% 物理子步尚未转化为实测新增提速 |
| **179/320 → 0/320** 个时刻的目标精算名单变化 | 本仓库新增的两策略 CPU 回放。目标风险固定，仅把伙伴记录循环移动 32 步。全卡排名有 179 次改变，私有配额为零。[记录](data/selection_replay.json) | 两规则在原配对下均各漏 1 个换支变化。隔离成立不代表控制更好，尚无 GPU 迁移与闭环收益 |

> **当前状态 · 2026-12-16**
> V3 的历史独立参考与 F 已核实。以[最新长测](docs/v3-long.md)为准，[早期观察](studies/v3/05_D57长测与回执.md)只代表当时进度。H1–H3 是新研究假设，第二张 PRO 6000 的 RF-01–06 尚未提交。原项目的 IROS 停走控制结论不在本项目重新记分。

## 三项候选创新组成一个系统

| 假设 | 需要解决的问题 | 已有可查实现 |
|---|---|---|
| **H1　低成本确定性接触求解** | 新版 MJWarp 的公共派发条件会关闭片上路径。需要区别保守的派发限制、求解器内部失序和外部接触读出的误差 | [静态资格分析](robofidelity/onchip.py)、[上游代码审查](docs/solver.md)、[V3 行序](scripts/p08/v3_order.py)、[锥归约](scripts/p08/v3_reduce.py) |
| **H2　按学习后果分配精度** | 从接触、奖励、优势与优化状态追踪误差，用精算预计能减少的损失和代价决定哪些世界值得多算 | [TD 误差基线](robofidelity/risk.py)、[信号干预](studies/v3/intervention-4.1.0.json)、[跨参考与反例](studies/adaptive/robust_coupled.json) |
| **H3　策略私有预算与共享执行** | 先按学习器独立分配精度，再按模型和精度组织执行。换伙伴、换槽、退出补位和恢复时检查每个学习器 | [调度程序](robofidelity/scheduler.py)、[原始风险回放](tools/budget_replay.py)、[边界与反例](docs/scheduler.md)、[V3 训练器](scripts/p08/v3_many.py) |

当前选定的首轮路线为 **固定物理步长和传感时钟，先验证逐世界 Newton 容差**。这样可以先保留大批次，再判断是否需要多步长、状态搬运与 CUDA C++ 专用内核。动态改变精度的策略应与使用相同规则的独立运行精确比较，与全精方案则比较计算成本和外部任务质量。

## 三分钟复核

在仓库根目录使用 Python 3.10 或更高版本。以下三条命令只用标准库，不申请 GPU，不访问 SSH，不启动训练。

~~~shell
python -B tools/check.py
python -B -m robofidelity.onchip
python -B -m robofidelity.scheduler
~~~

需要原始数值面板、物理模型或 8011 检查点时再下载数据。[完整环境和复算步骤](docs/reproduce.md)包含 Linux / WSL 上的冻结策略回放、依赖、数据校验及局限。

~~~shell
python -B tools/assets.py --download --install
python -B studies/adaptive/verify.py --raw
~~~

## 从这里找到全部研究材料

| 入口 | 内容 |
|---|---|
| [研究决策](docs/research.md) · [RF-01–06](docs/plan.md) · [机器可读设计](config/rf_study.json) | 唯一当前方案、主要目标、反证、排期与后续方向 |
| [系统与底层文献](docs/systems-literature.md) · [学习误差调研](studies/adaptive/01_文献证据与创新边界.md) · [第一轮文献](studies/v3/01_文献与官方基线.md) | Nature、Science、2025 中科院大类分区、会议、近期预印本、版本与 PR |
| [原始方案说明](studies/V3_PAPER.md) · [前序独立报告](studies/v3/V3_独立研究报告.md) · [自适应仿真报告](studies/adaptive/README.md) | 研究形成过程、原始判断、干预与反例。历史优先级以当前研究决策更新 |
| [短测复算和数学推导](studies/v3/02_定义推导与短测复算.md) · [本机官方对照](studies/v3/03_本机对照与复现.md) · [第二轮梯度推导](studies/adaptive/02_先导实验与推导.md) | 4.0/4.1、跨栈反例、CPU 双精度、虚拟 Adam、预算选择和参考敏感性 |
| [V3 固定源码](scripts/p08/) · [历史结果](results/terrain_memory/p08/) · [输入来源](data/sources.json) · [数据包摘要](data/bundles.json) | 原项目的历史证据与可复算程序，保留原文件身份 |
| [V3 图解](studies/V3_EXPLAINER.html) · [参考步长切换图](studies/adaptive/先导结果图解.html) | 下载仓库后浏览器本地打开 HTML，可切换布局、目标种子、梯度与单步更新 |
| [原始设计、目录与交接](docs/history/README.md) · [第三方说明](NOTICE.md) | 原设计附件、各版本对应关系、旧实验脚本边界、协议与引用 |

历史训练控制器依赖旧项目的受控运行环境。请勿将其作为新机启动入口。仓库的默认复核路径只读取已有文件，训练计划不执行任何后台操作。
