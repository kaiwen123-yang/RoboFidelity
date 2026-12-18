# 跨 PPO 顺序、联合分配与复算

[开工设计](../../docs/gain-design.md) · [数据包](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-gain-20261218) · [模型文件](models/gain.json) · [开发物理状态](../worlds/README.md)

## 实验输入

每个实验保持共同的 Go2 原始状态、控制、力历史、动作噪声和优化器状态。新旧检查点均指离线分支起点。按 32 拍、16 个环境、4 个精算名额、32 次 Adam 更新构成一份检验。开发样本和新样本分开，拟合程序不读取留出交换的结果。

| 文件 | 内容 |
|---|---|
| [design.json](design.json) | 输入文件指纹、分组、优化顺序与参照档位 |
| [collect.json](collect.json) | 24 份新轨迹收据。gain-128.zip、gain-320.zip、gain-448.zip 每包各 8 份轨迹 |
| [labels.json](labels.json) | 开发集 32 批、每种干预 2,560 组单交换标签和 2,080 组完整名单比较 |
| [hold.json](hold.json) | 验证集独立的 A、B、AB 交换试验，对应 gain-evaluation.zip |
| [score.json](score.json) | 同一验证集完整选点与六种样本顺序下的 PPO 更新结果 |
| [locations.json](locations.json) | 按实际精算名单复核换支更正、引入错误、连续分量和价值误差 |

## 各方法实际看到了什么

- **first、mean、stable** 用同一组测试前输入与相同开发交换。首顺序模型只使用第一份。期望模型先平均各份顺序的相对平方偏差 D，再计算换前减换后并除以两者之和加微小稳定量。稳定性版本再乘四次收益符号均值的绝对值，以减弱经常翻转的样本。岭回归使用入选与出选环境的特征差。
- **physics** 用小型网络拟合两档物理下的连续 TD 偏差对数和换支差异的方向。输入含足力、接触几何、运动、动作、策略敏感度及当前价值网络导数。换支使用动作前的必要条件过滤。用两档连续偏差预测的反变换之差，加上 1.6 的平方乘以纠正概率减引错概率，作为近似分数。未建模分量之间的全部交叉项，输出不是已校准的 PPO 净收益。
- **additive、joint、guard** 对每批完整 32 拍名单与同额随机基准做收益回归。加法版使用入选环境的平均特征。联合版增加同拍入选环境两两特征乘积以及与过去入选摘要的交互，历史衰减系数为 0.75。逐拍枚举 16 选 4 的全部组合，只向前传递已执行的摘要。保守版先取完整模型最优候选，只有完整版和四份开发种子留一模型同时预测优于回退规则才采用。容差干预回退到事件，步长回退到预计 TD。回退次数包含最优候选与回退名单相同的情形。
- **对照** 为上一轮的足力、速度、事件、预计 TD、TD 加敏感度、单顺序收益模型、四个固定随机流及打乱联合选择的负对照。全粗、全精只作预算外端点。训练和验证量不将同一控制器的多个窗口当成独立种子。
- 每个完整名单只由求解前的信息产生。冻结轨迹按时间批量计算，行内中心化只跨同一拍的 16 个环境。把第 14 拍及以后的全部输入清零后复算，前 13 拍必须不变。每次换回基准名单重置优化器后须逐值复现。短闭环从相同状态起步，每个方法都按自己的实际观测重新选点。

## 文件口径

gain-evaluation.zip 保留原始顺序、压缩名单、单独与联合交换、完整名单更新及控制组复算。位图按时刻、环境编号排列，高位在前。metrics 中每个条目的前两列为对严格参照的 D 和高斯动作 KL。整名单回放还保留对 H 的 D 和对严格参照的绝对位移差。真值为同一 PPO 顺序的参考更新。方向正确率排除绝对归一化变化不超过 1e−8 的样本，预测同分按半分计。另报正负类别各占一半时的平衡准确率。每窗口展示的百分比为 100 × 六个 D 平均值的平方根，越小越接近参照。平均 D 和逐窗口配对胜负可能方向相反，二者均报告。

如只需复核冻结轨迹，将 Release 中的文件按原名放入 DIRECTORY，在仓库根目录运行。第一条只用 Python 标准库，第二条需要 NumPy。

~~~bash
python -B tools/rf_gain_report.py DIRECTORY --frozen-only
python -B tools/rf_gain_locations.py DIRECTORY
~~~

[同额交换](../../tools/rf_gain_labels.py) · [拟合](../../tools/rf_gain_fit.py) · [分配器](../../tools/rf_gain_rules.py) · [独立交换](../../tools/rf_gain_hold.py) · [完整名单](../../tools/rf_gain_score.py) · [短闭环](../../tools/rf_gain_closed.py)

## 短闭环、精确枚举与迁移检查

[研究结论](../../docs/gain-results.md) · [主结果](summary.json) · [精确枚举](enumeration.json) · [冻结模型迁移](replication.json)

- gain-closed.zip 保留 24 个任务的 60 个闭环窗口。面板 2 取从 64 和 224 开始的两段，面板 3 取从 160、288 和 352 开始的三段。每拍 20 ms，每段 0.64 秒。策略按自身的实际状态和相同的高斯扰动行走，实际求解前重新决策。原档必须逐拍复现父轨迹。每份闭环数据在六种顺序下重算更新。为控制离线计算费用，闭环只使用第一条随机流。决策计时包含 CPU 诊断代码、填充和重复计算特征，未做 GPU 生产优化。
- gain-exact.zip 包含 16 份分片。按字典序枚举环境编号 0–15 的四元组合。用同一个随机前缀给候选打分，除目标拍以外的 31 拍保持不变。相同偏差的名次保留区间。离线最佳名单不可用作在线算法。
- gain-transfer.zip 在看到主数据的冻结结果后追加。使用[另六份历史定序模型](../rf_long_eval/inputs.json)的第 512 轮，冻结预测器、面板 4、六个未用的优化顺序。独立生成父轨迹，五个窗口共 30 份。该检查验证跨策略迁移，不作超参数选择。它与前面四个留出种子的主比较分开报告。
- 各压缩包以[摘要清单](bundles/)中对应的 SHA-256 校验。部分文件使用场景相对路径，在压缩包内部读取即可，无需互相覆盖。下列指令只需 Python 标准库。验证原始物理量还需上面的 NumPy 检验。

~~~bash
python -B tools/rf_gain_report.py DIRECTORY
python -B tools/rf_gain_followup.py DIRECTORY enumeration
python -B tools/rf_gain_followup.py DIRECTORY replication
python -B -m unittest discover -s tests -p "test_rf_gain*.py"
~~~

[枚举执行器](../../tools/rf_gain_exact.py) · [迁移执行器](../../tools/rf_gain_transfer.py) · [统计复算](../../tools/rf_gain_report.py) · [补充检验](../../tools/rf_gain_followup.py)
