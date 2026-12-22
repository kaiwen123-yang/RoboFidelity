# RoboFidelity

**跨机器人计算加速。** 遵守 [研究定位与 B0–B3 四层基准](RESEARCH.md)。Go2、G1、Franka 并行验证，分开报告每份时延、整卡训练吞吐与合格交付。固定 4.74 倍为历史 V3 满队列吞吐，新增收益必须直接比较 B3 与同机复测的 B1。

**研究定位是机器人强化学习的计算加速。** 在控制质量和训练复现约束下，缩短达到相同水平的时间，提高每 GPU 小时交付的合格策略数。

**先读 [RESEARCH.md · 三项创新、算法设计与验收标准](RESEARCH.md)** · [当前开发测试](docs/plan.md) · [交接更新约定](AGENTS.md) · [开发接续与离线验证](docs/handoff.md) · [机器可读约定](config/acceleration.json) · [每日日志](logs/daily/)

1. 判断哪些物理计算可以安全省略，量化数值误差如何进入学习更新并影响控制。
2. 用逐环境收益与成本决策、自主 CUDA 接触求解器加快必要的计算。
3. 在每策略预算隔离与训练复现条件下，通过 CPU–GPU 动态调度兑现整卡加速。

Go2、G1、Franka 并行验证。下文为按日期保存的研究过程，控制质量与短训收益分别解读。

## 当前验证 · 跨机器人训练加速

[跨机型实验与四层基准](docs/cross22.md) · [G1 与 Franka 基线](data/cross22/baseline.json) · [接口和开销核验](docs/next22.md) · [结果发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-cross-20261222)

## 早期开发 · 线搜索融合、精粗双流和稳定分区

精算与粗算使用独立状态和 CUDA 流，仅在动作边界合并结果。4096 世界共卡微测中，双流相对上一版共享尾段合计少用 15.47%，512 世界下仍慢于全精。首轮八策略、两轮 PPO 的四项同轨检查通过。正式判断需要与最快合格固定档对照，并核验连续达标与全部失败。

[本轮实现及证据](docs/fuse20.md) · [筛选和条件长训](data/fuse20/plan.json) · [自动发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-fuse-20261220)

## 逐环境求解与动态共享

每份策略各选 128/512 个世界精算，再让两档世界按各自步长共同完成每次反馈的后五步。4096 世界的 8 轮共卡微测相对同名单串行混合节时中位数为 24.90%，相对全精仅 1.64%。首批实际 PPO 已检验精算位、训练更新和槽位重组。长期达标时间仍待统一独立评测。

[算法与执行证据](docs/accel20.md) · [后续 23 项登记](data/accel20/plan.json) · [逐世界同量反例](data/opportunity20/README.md) · [D54 自动发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-accel-20261220)

一次机器狗动作持续 20 毫秒，原仿真分 100 个子步执行。若让多数世界少算一些，哪些时刻必须精算才能保住换支、抓持或跌倒判据？当同卡加入另一批高难度任务时，原策略还能获得同样的计算预算吗？

RoboFidelity 研究**以学习质量为约束的可复现并行物理仿真**。核心目标是让多个独立的机器人策略共享 GPU，以更少的实际 GPU 时间达到同一外部评测标准。动作预算、物理可信度和失败率同时报告。

[核心研究问题与创新判据](docs/research.md) · [已审核规划](docs/go2-review-plan.md) · [代码与数据复现](docs/reproduce.md) · [D54 归档清单](docs/rf-archive.md) · [最初输入包](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-basis-20261216)

## 12 月 20 日 · 公共时钟与 Newton 活跃世界

四组等量短训中，公共阈值相对置换少用 26.16% 循环时间，相对固定周期却多用 8.64%。改用同拍同策略的分组对照后，两轮合批把执行组数从 133 降到 68，训练状态逐项一致。保留原版 Cholesky 的尾部压缩在 4096 世界有小幅节时信号，半宽时变慢。组合已进入独立训练队列，控制质量与端到端节时仍待检验。

[研究设计和反例](docs/joint20.md) · [本地交互表](docs/joint20.html) · [时钟预算推导](docs/clock20.md) · [训练、评测与回执](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-joint-20261220)

## 12 月 20 日 · 用同质量交付成本检验加速

**当前最大开销在物理图和批内迭代尾部。** D54 的两组独立短程 PPO 复跑中，物理图占带计时标记的更新流时间约 77%–80%。每拍按世界拆成两种步长，即使合并不同学习器的同档请求，仍比整批全精慢。新的整拍方案让每个学习器独立投票，以共同的时钟减少拆批。首批四轮观察到了节时，尚未通过长期同质量验收。

[四条路线与实测结果](docs/acceleration20.md) · [动态预算前沿和反例](docs/speed-budget.md) · [数据、代码与复算](data/speed20/README.md) · [短训及复验发布件](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-speed-20261220)

## 12 月 20 日 · 两批 Go2 筛选完成，新起点研究已启动

**13 种方法、16 个配对训练起点和 208 份完整策略已经复核。** 容差事件规则的末轮平均成功率为 84.43%，全精为 72.32%，前者只在 7/16 个起点成功数更高。两组分别有 3 和 6 份策略曾连续达标。控制质量、整卡效率和最差种子需要一起验证，尚未证明同质量加速。

[完整对照与研究决定](docs/go2-balance20.md) · [208 份策略交互表](docs/go2-complete.html) · [全身运动和条件误差回测](docs/longitudinal20.md) · [新增 48 波方案](data/balance20/README.md) · [新训练和验证发布件](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-go2-balance-20261220)

原队列继续复验两种联合保护方法。新增训练固定总名额，分别改变事件保护、风险排序及随机覆盖。每波 8 份独立策略、4,096 个训练世界，新的训练和原确认用不同起点。下方早期记录按完成时间保留。

## 12 月 20 日 · 前 25 波 Go2 同预算对照和失败机制

**现阶段的关键问题是，保护换支和停稳候选以后，剩下的精算名额应该怎样分配。** 已复算前 25 波的 200 份完整训练，覆盖 16 个独立起点。容差事件规则严格成功率 84.43%，联合保护 73.44%。两组相差 1,688 个通过位置，其中 1,602 个净差出现在其他判据都通过、最后缺换支的分类。按种子配对仍有较大不确定性。第二批全精成绩尚未纳入，此处不作同质量加速结论。

[七阶段复核与下一步](docs/go2-dec20.md) · [逐种子交互表](docs/go2-screening.html) · [近期论文与竞争方法](docs/go2-dec20-literature.md) · [复算与队列](data/audit20/README.md) · [12 月 20 日记录](logs/daily/2026-12-20.md)

[8015 前膝干预视频](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-go2-20261220/legacy.mp4) · [941003 同命令策略对照视频](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-go2-20261220/screen.mp4) · [持续偏差与通道复验](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-go2-20261220)。两段视频均为权重驱动的 CPU 仿真回放，正式评分使用独立 GPU 外评。

## 12 月 18 日 · 恢复每策略 512 个训练环境

**先预测哪些物理近似会损害停走、重启和换支，再用独立控制成绩验证。** D54 已启动 13 组新种子对照，每波 8 个独立策略，共 4,096 个环境。首批第 128 轮的 2,560 个共同状态样本中，联合规则相对随机选择的期望将短时偏差降低约 2.34% 和 1.17%，尚未稳定胜过 TD。长期结论等待同种子末评与新种子确认。

[研究设计与停止规则](docs/behavior-design.md) · [证据和复算入口](data/behavior/README.md) · [分批发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-behavior-20261218)

## 12 月 18 日 · 物理风险、真实续训与长期回测

**可以提前发现部分大误差，未找到可靠预示长期控制质量的单一指标。** 步长组的后续价值差整体 AUC 为 0.808，同一时刻只在 16 个环境中比较为 0.632。在 384 轮预测 512 轮的主检验中，加入动作前风险分量后成功率预测误差从 21.68 升至 22.28 个百分点。原 14 种训练方案现已完成全部评测，112 份策略仅两份连续达标，均来自同一种子。

[研究判断](docs/quality-results.md) · [同拍风险与放大机制](docs/quality-signals.md) · [300 条连续训练分支](docs/quality-branches.md) · [原 512 轮完整分析](docs/stage-complete.md) · [数据与复算](data/quality/README.md) · [离线交互表](docs/quality-explorer.html) · [原始发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-quality-20261218)

## 12 月 18 日 · 跨优化顺序与整份名单验证

**新方法仍不能稳定预测一次精算换位是否有益。** 联合选择在部分同预算实验中优于逐只加分，但未稳定胜过事件或预计 TD 规则。另六份历史策略上的迁移复测保留了反例。原 8 组分阶段训练的第 512 轮均已独立评测，精算放在前期或后期的结果随预算反转。

[收益预测与联合效应](docs/gain-results.md) · [设计和独立验收](docs/gain-design.md) · [复算步骤](data/gain/README.md) · [发布数据](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-gain-20261218) · [分阶段末轮对照](docs/stage-endpoints.md)

## 12 月 18 日 · 第二阶段逐环境对照已复算

**能筛出换支风险，尚未可靠预测精算对策略更新的收益。** 每拍 16 只狗选 4 只精算。留出集 81,920 个位置中，动作前的足力历史和支撑方向把换支候选缩小到 6,264 个，覆盖 235 次步长引起的判据变化。新预测器在步长和求解容差对照中的换位方向正确率分别为 49.38%、50.18%。短闭环也没有稳定胜过简单事件规则。

[结果及反例](docs/worlds-results.md) · [实验设计](docs/worlds.md) · [原始数据与复算](data/worlds/README.md) · [逐环境数据包](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-worlds-20261218)

## 12 月 18 日 · 同样多的物理子步，用在训练后期会更好吗

已启动[七个主组与三组附加对照](docs/stage-design.md)。复用全精、全粗及四组等额对照，新训八组，每组八个种子跑满 512 轮。先对比前半精算和后半精算，再看学习感知能否胜过简单的逐步增精。[矩阵和训练中途查验](data/stages/README.md)记录的是执行状态，控制效果以统一外评为准。

## 12 月 18 日 · 六组 512 轮完整训练已核验

**学习感知组训练节时 25.21%，严格成功率却从全原档的 81.68% 降到 56.16%，未通过同质量加速检验。** 相同精算预算下，事件规则为 56.54%，训练还少用约 83 秒。仅学习感知组的 8444 连续两次达标，其他 47 份未确认。保留全部异常与未达标训练。

[六组成绩与判断](docs/six-results.md) · [逐种子和逐轮次表](data/six/scores.csv) · [训练包](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-six-20261217) · [12 月 18 日核查](logs/daily/2026-12-18.md)

同一批八个新起点，比较原步长、全粗、周期、随机、接触事件和学习感知分配。四个混合组每 32 拍恰好保留 8 个原步长时刻。各策略独立更新，同一组策略共享物理时间表。各组分时使用 GPU 训练，每 64 轮保留检查点，训练结束后在统一原档的三种停走工况下外评。

[实验设计与判断标准](docs/six-design.md) · [短测与输入签名](data/six/preflight.json) · [训练收据](data/six/) · [每日工作日志](logs/daily/2026-12-17.md)

## 12 月 17 日 · 前三阶段结果

**可复现性和学习敏感性有实测支持。现有精算收益预测器未稳定胜过简单规则。** 后续六组完整训练的结论见上文。原计划的两天时限已取消。

| 研究问题 | 主要结果 | 复核入口 |
|---|---|---|
| 一　已有控制差距来自哪里 | 六对历史模型两升四降。8015 末轮控制器在合批、单跑和换回原评测器后均 384/384 跌倒。失稳方向随策略镜像反转，两前膝实际动作生成方式明显影响结果。仍未确认哪次训练改动造成这种依赖 | [六起点](docs/rf-long-eval.md) · [8015 失稳](docs/rf-8015.md) · [九个训练时点](docs/rf-curve15.md) · [严格评分](docs/rf-curve-score.md) |
| 二　哪些数值误差影响学习 | 八个新起点的首轮定序复跑均匹配。接触标签、换支奖励及其时刻均可改变策略更新，影响大小随训练阶段、数值干预及更新方式变化 | [训练消融](docs/rf-train.md) · [八起点](docs/rf-first8.md) · [容差](docs/rf-tolerance.md) · [奖励时刻](docs/rf-clock-phase.md) |
| 三　自适应计算有没有可利用的收益 | 在相同名额下，事后可改善，事前选点未稳定胜出。有符号法在整轮回放中对简单 TD 分别胜 9/39、19/39 块。按世界拆批变慢，整批按时刻切换物理段节时 33%–34%，尚未证明训练提速 | [步长换席](docs/rf-swap.md) · [容差换席](docs/rf-swap-newton.md) · [32 步优化](docs/rf-ppo32.md) · [时刻选择](docs/rf-temporal.md) · [拆批代价](docs/rf-gpu.md) · [开环计时](docs/rf-time-gpu.md) |

[阶段判断与下一步](docs/rf-review.md) · [本轮原始训练与面板](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-go2-20261217) · [8015 首次失稳时序](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-8015-20261217)

**最新复核。** [12 份冻结控制器](docs/rf-time-quality.md)在三种替代时间表下的通过总数接近，但各有 43–54 个位置改变判定。[8 个起点的 32 次实际首轮训练](docs/rf-temporal-ppo.md)中，固定周期比全粗档更接近项目原档的策略更新，仍需验证长期训练质量与达标耗时。

[已审核规划与范围](docs/go2-review-plan.md) · [创新判断](docs/innovation-review.md) · [奖励时刻和私有配额](docs/event-evidence.md) · [工作日志](logs/daily/2026-12-17.md)

## 12 月 17 日 · 两份模型交叉评测

**换回原版评测器，没能恢复新模型的直行起步成绩。** 在本机 RTX 5080 Laptop 上，将两份独立训练的模型分别放进原版和定序仿真器。每个组合实际执行三次。使用相同的停走指令、同一随机种子和均方速度停稳加换支奖励。差距主要跟随学出的策略。导致这两份策略不同的训练原因仍待验证。

[同卡归因分析](docs/restart-cross.md) · [十二次逐项对照](data/restart_cross/tables.md) · [原始评分与复算](data/restart_cross/README.md) · [工作日志](logs/daily/2026-12-17.md)

## 12 月 16 日 · 512 轮训练和 12 项机器狗停走评测

**同一套物理求解方法下，合批训练提速，四份配对控制策略没有改变。** 同样四份训练从 1 小时 46 分 02 秒缩短到 34 分 21 秒。放入 24 份训练的大批次后，整卡吞吐为单独训练基准的 4.74 倍。三种布局的四份共同权重逐元素相同，评测按权重复用。

**和更早的原版整套系统比较，控制表现发生变化。** 同一组初态与指令下，停稳按峰值速度计奖并奖励换腿的策略从 957/960 降至 926/960，没有跌倒。按均方速度计奖并奖励换腿的策略从 942/960 降至 795/960，主要损失在起步后直行。只加动作平滑的对照策略，跌倒从 0/1,152 增至 1,098/1,152。旧新训练与评测的物理求解路径都发生了变化。以上来自单个训练种子的仿真，不代表真机。

[控制结论与分析](docs/control.md) · [逐项数据表](data/v3_long/control/tables.md) · [原始来源和复算](data/v3_long/control/README.md) · [每日工作日志](logs/daily/2026-12-16.md)

### 训练效率和可复现性

同一张 RTX PRO 6000，独立参考一波 4 份用时 1 小时 46 分，大队列一波 24 份用时 2 小时 14 分。每份训练分摊的整卡时间降低 **78.90%**。这是大队列的收益，单波时延增加 26.62%。

同样四个目标由一个进程合批运行，含启停达到独立参考的 3.09 倍，节省 67.60% 时间。快速对照优先四份合批，大批排队优先二十四份并行。

公共种子 8013 的四个处理全部匹配。本机读取三组共 108 个检查点，两种合批布局各自对照独立训练，2,048/2,048 对逐轮日志和 36 对快照的 324/324 对字段相同。两种合批布局之间的 36 对原始检查点文件哈希也相同。大队列其余 20 份没有独立长测对照。**四份精确对照不能扩成 24 份独立重复。**

[完整长测与图表](docs/v3-long.md) · [签收与证据包](data/v3_long/README.md) · [计划修订](docs/plan.md) · [每日工作日志](logs/daily/README.md)

## 前期证据

| 观察 | 能够支持的结论 | 仍然未知 |
|---|---|---|
| **4.64×** 整卡稳态吞吐。48 份各 8 轮的 Go2 训练，含启停由 1,311.75 秒降至 286.12 秒 | 继承自 V3 的执行方案有实际工程价值。同卡、相同决策量，含启停为 4.58 倍。[原始记录](results/terrain_memory/p08/v3_paper/audit.json) | 单策略独占时延、相对最新官方方案的收益、长程质量等价 |
| **38 → 1** 个换支信号差异。每 16 个世界只给 4 个原精度名额 | 冻结策略的局部试验中，按预计学习信号选择能接近项目原计算结果。[先导试验](studies/adaptive/02_先导实验与推导.md) | 换成更细参考时优势明显削弱。减少 37.5% 物理子步尚未转化为实测新增提速 |
| **179/320 → 0/320** 个时刻的目标精算名单变化 | 本仓库新增的两策略 CPU 回放。目标风险固定，仅把伙伴记录循环移动 32 步。全卡排名有 179 次改变，私有配额为零。[记录](data/selection_replay.json) | 两规则在原配对下均各漏 1 个换支变化。隔离成立不代表控制更好，尚无 GPU 迁移与闭环收益 |

> **原服务器实验状态 · 2026-12-16**
> 原工程试验以[训练证据](docs/v3-long.md)和[末评复核](docs/control.md)为准，[早期观察](studies/v3/05_D57长测与回执.md)只代表当时进度。第二张 PRO 6000 的新实验尚未提交。旧项目成绩只用作历史对照，论文的多种子结论仍独立。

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
