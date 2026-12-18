# 风险预测和后续控制表现的证据

[开工设计](../../docs/quality-design.md) · [完整输入指纹](design.json) · [分批发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-quality-20261218) · [当天工作日志](../../logs/daily/2026-12-18.md)

**全部完成。** [长期回测报告](../../docs/quality-results.md) · [留出预测及逐条误差](forecast.json) · [离线交互表](../../docs/quality-explorer.html) · [原 GPU 队列终验](../../docs/stage-complete.md) · [数据包摘要](bundles/)

每个实验发布包按清单核对文件名、大小和 SHA-256。原始面板文件较大，若只复算预测排名与续训可单独下载 measures.zip、labels.zip、training.zip、late.zip 和权重分包。只读命令不会修改归档。回测输出包括补充的 paired_ 系列，在当前成绩模型上直接增加一个误差指标或一组分量，去掉预算特征，核查基准选择的影响。

## 如何复算动作前预测

基准模型和输入分别取[逐环境共同状态](../worlds/README.md)与[跨顺序验证](../gain/README.md)。每种干预 81,920 个开发位置和 61,440 个验证位置。开发种子 8441–8444，留出种子 8445–8448。沿用旧留出面板，方法是看到前一轮结果后设计的。因此本轮定位为进一步筛选，不能当作新队列上的盲测。

- [单名额传播](../../tools/rf_quality_targets.py)一次只替换一个环境动作的 TD 和终止掩码，在同一条轨迹上向前递推广义优势。重做整批标准化，计量归一化优势变化的二范数、符号翻转数和裁剪状态变化。裁剪用四种顺序的参考更新后的策略比值。在该比值不变时改变优势，不能据此解释候选方法训练中发生的全部裁剪。
- [预测与分配](../../tools/rf_quality_rules.py)只使用当前动作求解前的 42 个量。每个模型留出一个开发种子的训练样本，标准化和标签尺度由全开发集确定。共同预测两种计算档位相对于数值参照的误差，对各量除以开发集均值后取 log(1+x)。四个模型间的分歧用于启发式回退，不能视为校准的覆盖概率。
- 预测大误差与决定是否给它精算分别计分。对低档误差超过开发集第 90 百分位的事件，以预测低档误差算 AUC。若阈值为零，要求严格大于零。同拍 AUC 先只比较同一时刻、同一策略下 16 个环境中的正负例组合，再对有正负例的时刻取平均。分配时按预测低档与原档的对数误差之差排序，不能用高风险命中率替代精算净收益。
- [同预算名单](../../tools/rf_quality_rank.py)使用固定随机、事件、预计 TD、上轮分量模型，另加后续价值、下一动作、变号和裁剪、综合风险、保守换位、动态预留及等数量打乱。前 17 拍用未来行清零的特征再预测，要求与全部输入的前 17 拍完全一致。名单计算收益采用[上一轮的相对平方偏差 D](../../docs/gain-design.md)和动作分布 KL，另用原档作参照。每行信号合计为单次替换的诊断量，不是整份名单的真实累计改变；整轮优化重新单独计算。
- [预测结果](measures.json)的输入位于 measures.zip 与 labels.zip。下载到同一目录后在仓库根目录运行下列命令，DIRECTORY 为保存目录。需要 NumPy，无需下载显卡权重或启动仿真。

~~~bash
python -B tools/rf_quality_report.py DIRECTORY
~~~

## 相同预算和动态选择

每拍时长 20 ms，每 2 ms 记录反馈。固定档每次 16 选 4。动态策略 reserve 以开发样本分数的第 75 百分位为阈值，实时分数取四个模型均值减一个标准差。每拍可选 0–8 个，累计比匀速计划最多提前或延后 16 个，每轮 32 拍内严格完成 128 个名额。强制补齐次数是实际名额超过当拍自愿入选数的部分。matched 使用完全相同的逐拍数量但打乱对象。guard 在优先保护换支与停稳候选、其余名额按 TD 填补的基础上，只有所有模型均预测改善超过 0.10 个内部标准化得分单位才替换一个非关键位置。阈值未针对留出成绩调优。

物理子步匹配按每一轮核实。容差组每轮 51,200 子步，步长组每轮 32,000 子步，两个干预之间不直接比较节时。全精、全粗为额外端点，未纳入等额候选排序。

## 如何读取历史早期检查点

[探测](../../tools/rf_quality_probe.py)以同一控制器从标准初始状态另行生成轨迹，无法恢复旧 GPU 仿真的内部现场。全部 448 个位置由 368 份实际面板及 80 份等价引用组成。共享要求全部网络、动作尺度参数及优化器状态一致。follow.zip 含完整索引、训练输入签名、共享映射及[误差传播结果](../../tools/rf_quality_impact.py)。panel-U-J.zip 对应轮次 U 与一对训练种子 J，含实际状态和原始数组。

[回测](../../tools/rf_quality_forecast.py)以历史六组与四个开发种子的 24 行拟合，在八个新方案与另外四个种子的 32 行评测。每个起点时刻和目标时刻单独拟合。固定历史和未来预算比例按开工计划取值，不使用未来实际命中时刻。主基线使用当前成功率、跌倒率、已用及计划使用的粗算比例。主预测器增加求解前估计的价值、动作、优势、裁剪和事件候选比例。对比当前成绩直接延用、训练集均值与单独指标。拟合前仅从开发样本计算标准化参数，截幅为正负四，岭系数为开发样本数的四分之一。样本很小，因此另报逐种子、逐方法与去一法结果。

[优势尺度](../../tools/rf_quality_scale.py)与[同幅扰动实验](../../tools/rf_quality_stress.py)是在看到探测结果后追加的探索。只用更早的完整窗口估计优势波动，以前一窗口标准差的倒数和误差除以该标准差作为附加输入。探测场景本身为原档，使用早先的真实运动信息；不能把只读取求解前特征等同于完全不需要历史模拟。

## 连续试验与附加诊断

[动作前预测](../../docs/quality-signals.md)和[连续干预](../../docs/quality-branches.md)分别列出数据和限制。第 16、32 轮与初始策略的评测独立启动。连续分支不从中点评测状态继续。动态预留与数量随机以逐拍名额表的哈希和逐项相等检查配对，所有分支核对共同噪声流、小批次置乱、起点权重、完整初始物理状态以及每轮物理子步。新分支评估借用原三工况的子集，初始状态另生成，不从旧 GPU 作业中途恢复。

- training.zip 包含[连续训练队列](train.json)、共同起点、每轮名额与评测细项。weights-128.zip 和 weights-448.zip 分别包含 100 份分支终点的网络与优化器，权重复查只计算散列，无需反序列化。
- [附加实验](exploratory.json)用 extra.zip。原始指标、滞后窗口和探索量用 follow.zip 及全部 16 个 panel 输入包。以下命令从压缩包内读取，不覆盖本地文件。需 NumPy。

~~~bash
python -B tools/rf_quality_trajectory.py DIRECTORY --weights
python -B tools/rf_quality_extra.py DIRECTORY
python -B tools/rf_quality_scale.py DIRECTORY
python -B tools/rf_quality_radius.py
~~~

[控制评测](../../tools/rf_quality_behavior.py) · [连续更新](../../tools/rf_quality_branch.py) · [按依赖派发与起点专用入口](../../tools/rf_quality_dispatch.py) · [后期复测](../../tools/rf_quality_extend.py) · [滚动门槛](../../tools/rf_quality_feedback.py) · [成绩复算](../../tools/rf_quality_trajectory.py)

[置信门槛对照](../../tools/rf_quality_abstain.py)的 abstain.zip 保持同一个事件与 TD 填充的起点，比较拒绝交换、四个模型一致同意时的不同阈值，以及恰好在相同拍数随机换位。以下命令验证高门槛的换位集合嵌套于低门槛的集合，复查原门槛每一份名单和优化结果与主实验一致。

~~~bash
python -B tools/rf_quality_confidence.py DIRECTORY
~~~

## 复测、后续预测和完整控制表

late.zip 与 late-weights.zip 包含后期 64 轮复测的起点与 100 份分支。本批从 448 轮开始，在每轮 16 个训练环境的缩小窗口上做 64 次更新。噪声、动力学状态、命令、优化顺序与测试子集均独立于第一次 32 轮队列。固定控制器检查在第 32 次更新后用 18 个场景，终点用 36 个场景，后续分母以各次实际检查为准。分支只读取第一窗口的早期指标，与当前方法之后的控制结果配对。预测值由冻结父轨迹上的每一拍求解前特征计算，不能把整个窗口内的后续观察当作首拍就已知。

~~~bash
python -B tools/rf_quality_trajectory.py DIRECTORY --late --weights
python -B tools/rf_quality_forecast.py DIRECTORY
~~~

[32 轮复算](interventions.json) · [64 轮复算](late-summary.json) · [小批次控制结果](../../docs/quality-branches.md) · [动作探索尺度](radius-summary.json) · [补充消融](exploratory.json)
