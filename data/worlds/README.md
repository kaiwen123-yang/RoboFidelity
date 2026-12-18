# Go2 逐环境对照的证据与复算

[研究问题与固定输入](../../docs/worlds.md) · [实验矩阵](design.json) · [下载数据包](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-worlds-20261218) · [上轮训练权重](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-six-20261217) · [当天日志](../../logs/daily/2026-12-18.md)

## 输入和终止边界

8 份 worlds-U-P.zip 按检查点轮次与面板分组，每份包含八个种子的分叉前状态、动作以及各档求解结果。SHA-256 和字节数见[分包清单](bundles/)。原始的 .npz 只读数值数组。首维由五段各 32 拍顺序组成，横向 16 个环境，不可将分隔的窗口首尾相接。[逐例检查](../../tools/rf_world_raw.py)按训练种子分组验证每段父轨迹状态与接触历史衔接，生成[两组信号统计](signals.json)。TD 平方差集中比例为关联统计，分量之间有交叉项，不能把比例当作因果贡献。

原档父轨迹没有发生终止。另取[两份 8015 末轮策略](../rf_curve15/inputs.json)执行确定性控制，使用新的指令和扰动。每策略两批共 32 条，每条最多 384 拍，保留第一次终止或观察截止前的 32 个共同状态。在完全相同的动作下只重算一拍，不把终止后的轨迹混入统计。原始记录按[定序第 0 批](boundary/fixed-0.json)、[第 1 批](boundary/fixed-1.json)、[原版第 0 批](boundary/stock-0.json)、[第 1 批](boundary/stock-1.json)分开。这是针对已知失稳策略的诊断，与 8441–8448 学习器验证不合并。

[临界样本复算](boundary/zoom.json)只针对观察到的单个差异，起点经完整状态散列核对。[细化脚本](../../tools/rf_world_zoom.py)改变十档步长和两档容差，未触发终止时用确定性控制继续一拍。只核对离散的终止时间。更细步长仍有波动，不能据此推断真机倒地时刻。

## 复算方式

[完整结果](../../docs/worlds-results.md) · [逐指标汇总](summary.json) · [选中位置](locations.json) · [开发集拟合参数](models/signed.json) · [验证数据包摘要](bundles/world-evidence.json)

四份完成记录分别对应[状态](states.json)、[单名额交换](swaps.json)、[同轨迹回放](results.json)和[闭环](paths.json)。每个阶段均保留原始收据散列。下列复算使用仓库当前版本配合发布资产。

将发布资产原名保存到同一目录，将下列命令的 DIRECTORY 换成该目录。第一条用 NumPy 读取八个原始输入包。第二条用 Python 标准库验证 world-evidence.zip 的逐拍交换、拟合名单、验证指标和闭环结果。第三条结合二者，按名单复查选中哪些换支变化。命令只读，不解压到仓库，也不启动训练。

~~~bash
python -B tools/rf_world_raw.py DIRECTORY
python -B tools/rf_world_summary.py DIRECTORY/world-evidence.zip
python -B tools/rf_world_targets.py DIRECTORY
~~~

- 每个回放窗口只改变标签与学习目标，保持观察和采样动作不变。每条方法从同一优化状态出发，完成 32 次 Adam 更新。基本指标为候选 Actor 位移减参考位移的二范数，除以参考位移二范数。动作 KL 在同一检查点的下一个冻结窗口上比较，末窗口回到第一个，探针不参与优化。同一窗口先平均两份置乱结果，再报告窗口中位数和逐种子结果。
- 等额随机有四个独立名单。力基线取上一反馈点的最大足力。事件规则考虑持续承重和既有支撑方向、停稳计数。速度基线按当前平面速率排序。TD 基线用开发集拟合低档与原档 TD 差的平方。energy 另用动作分布敏感度加权。signed 从一次交换前后对参考的平方距离变化学习收益方向，回归目标为距离平方之差除以两者之和加微小稳定项。两模型使用相同的求解前特征、标准化和固定岭回归系数。shuffled 为打乱 signed 选择对象的反例。
- 事后方案 best_swap 保留随机基准与 32 次单名额交换中距离最小的结果，merged 合并第一份置乱下所有有利交换，known_td 使用同一步各精度求解后实际得到的 TD 差选点。均不能作为提前预测器。第二份置乱不参与挑选。
- 闭环分支固定同一个初始状态，后续使用自身状态和相同高斯噪声，重新计算动作及名单。每个验证阶段共 20 个 0.64 秒窗口，合计 80 个窗口。相同原档分支逐拍与存档对照。每次闭环滚动结束后，在本分支的数据上重新执行整轮 PPO，使用第一份置乱。短分支只测误差累积和局部更新。没有增加一轮完整训练，也不替代三工况控制验收。
