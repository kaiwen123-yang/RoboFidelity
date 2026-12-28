# 不依赖本机的结果复算与交付

**复算结果已入主仓。** [交付表与失败条件](review28.md) · [原报告](../data/review28/delivery.json) · [逐保存点配对](../data/review28/paired.json) · [重新核算步骤](evidence28.md)。原 V3 单进程 24 份按 dense27 单列，不能用下文的 B1 数值填入。

[16 种末段方法的签收与计时](joint64.md) · [灵巧手两组结果](hand-results27.md) · [Go2 原生控制和设备短测](core27.md) · [名额估值纠错](margins27.md) · [跨机型从头实测](cross-results27.md) · [离线交互页](acceleration27.html) · [任务登记](registry26.md) · [复算程序](../tools/rf_outcome27.py) · [失败与质量检查](../tests/test_outcome27.py) · [本轮发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev27-20261227)

每个对应批次产生正式终态后，D54 在独立的 CPU 进程复算。任务图在 tmux 中执行一次，不需要 Windows 或对话保持在线，不设日历截止。结果可先从 outcome27/receipts/ 读取。全部结束后以原发布流程核对文件名、长度、编号、摘要和首中尾分段。发布件中的 runs/delivery/delivery.txt 是人可读的 Go2 分母与交付表，receipts/delivery.json 是带逐身份、质量门和摊销敏感性的原始汇总。若联合组先于独立训练结束，可先读 runs/joined/delivery.txt，保留 B0 缺项。核对失败查对应日志，不往旧批补写成功。

| 文件主名 | 从哪里读 | 回答哪个问题 |
|---|---|---|
| joint64 | relay26、resume27 | 从原文件重建 16 种方法的末轮表现与八个训练复测。核对 24 个身份的布局、重算批数、轨迹和末评，保留原写入错误。末段不产生连续交付 |
| native | history27 | 验证身份上的早中晚能量与实际 20 轮控制，先合并置乱，再按父身份配对 |
| force | readout27 | 保持真实轨迹不变时，足力读出是否改变学习，以及对持续控制的后果 |
| hand | palm27 | 独立、固定和补位在 2 ms 的全部回执、四份交付与 5 ms 控制分歧。先导耗时单列 |
| handvalue | grip27 | 相对 1 ms 参照的负增算比例和九条控制路线，两个六人组双向拟合 |
| kernels | route27 | 同容差下发射与填充的实耗，及改变容差后独立测量的数值风险 |
| v3 | anchor27 | 复核 24 份原 V3 和全部外评 |
| cost | budget27 | 三种名额的标定表、价格与代理上界，含两序短测和否定结果 |
| joined | full27、anchor27、long26 | 首次从头联合开发，先对照同一名单上 V3 和固定图，保留周期方法 |
| delivery | 加入 single27 | 补齐独立 B0。分开提供描述性时间、质量与复现通过后的开发比较，正式验收保留 NA |

缺方法、缺第六次确认、复现失败、或候选全组存在质量退化时，不能签发相应的同质量速度比。允许记录按实测时间计算的描述比来定位代价。严格退化按 24 × 960 的整数交叉相乘判定，跌倒比较 24 × 1,152 例，连续人数不能减少。另列末轮保持和每 GPU 小时产出。固定图是已用过的开发候选，B2 要在独立确认前冻结。B1 是原 V3 3×8。时间以实际裁判返回为准，不能把八次测验当八个独立起点。计时区组与训练种子分开。

基准报告区分已有模型条件下的时间与另加校准历史跨度的敏感性。后者包含 CPU 标签与拟合的并行跨度、设备测价跨度和建表时间，不包括全部平台构建、初次调参和路线筛选，也未声称实测了从空机器开始的整条冷启动。原始费用在各批中保留。官方十倍和 15% 门槛仍以同机、同预算、平衡顺序和正式质量协议为准。

可在本地或 D54 对已签收的批次重新运行。位置参数依次为表中名称、含批目录的上级路径和新的输出文件。读取 GitHub 原始包时先验证整个压缩包摘要，再按批名解到各自的独立文件夹，保留 members.json。复算过程不依赖 GPU 或上传权限。

~~~sh
python -B tools/rf_outcome27.py joint64 INPUT NEW-OUTPUT.json
python -B tools/rf_outcome27.py delivery INPUT NEW-DELIVERY.json
~~~

若以 26 日的旧回执诊断为起点，另见[上游复算](overnight27.md)和[单文件恢复](storage27.md)。[直接 24 份的原 V3 复测](dense27.md)另有 dense27/runs/report/delivery.txt，核对全部直接分母。后续[评测复用试验](prefix27.md)使用自身的 report 汇总，不改变本表中的任何计时。

## 两组四路 CPU 试验的独立回读

[跨机型训练](transfer27.md)和[Go2 续采](horizon27.md)各自生成 report，超出原来十项汇总的范围。用 [rf_branches27.py](../tools/rf_branches27.py) 在另一个有 NumPy 的环境复算。先核实原 ZIP 的长度和摘要，按批名解压到 INPUT 下，保留其 members.json 以及原目录名。也可以使用含有 upload/members.json 和 upload/verified.json 的批目录。输出文件必须是新路径。

~~~sh
python -B tools/rf_branches27.py transfer27 INPUT CROSS.json
python -B tools/rf_branches27.py horizon27 INPUT HORIZON.json
~~~

- 第一项从全体 1,820 个名单的条件均值重建换位收益，复拟合两个方向的模型、重算测试名单的目标。每次 PPO 的 32 拍都核对 128 个高档世界动作。固定时钟与随机对手逐位核对，学习方法只检查其私有预算、32 拍名单一致、拟合器来源与标注集上的选择，未从逐拍状态重新推理所有线上分数。确认每条训练日志、原始逐例判分及发布清单中的检查点标识。
- 第二项重算每个起点的 5 种时长和 8 条续采的交叉覆盖。按种子和世界原编号稳定排序，与实际优化的 8 种名单逐一对照。周期、全粗另外计算，10 种方法各自先在同父内部合并置乱和后续噪声。该检查不重放 MuJoCo 或 PPO。
- 两项都要求全部签收，逐项比对任务、终态、回执和原始报告。数值比较保留原机报告，只允许复算汇总中有限浮点数的绝对误差不超过 10⁻¹²，并记录差异数。标注与线性求解的容差另见源码。命令不产生新的训练证据，不补写失败项或未通过项。故意在两次更新之间挪动预算、调整正负标签、在第一次选择引入未来差异的[反例测试](../tests/test_branches27.py)均应被检出。

## 原生分时训练

[精算时刻](cadence27.md)复用 history27 三组已签收的控制。训练、外评、同父配对和汇总均由本批独立保存，终态看 runs/report/comparison.json。主比较是同样每个世界八拍的优先分配与随机排列，保留反向、错峰和既有周期。涉及六项新方法的精算请求均可从各训练的 requests.bin 按每字节低位在前、每轮 32 × 512 解包。既有方法从原账本读取。
