# 分阶段实验的输入与查证

[七个主组与等预算比较](../../docs/stage-design.md) · [12 月 18 日工作记录](../../logs/daily/2026-12-18.md) · [上轮完整数据](../six/README.md)

- [试验矩阵](design.json)绑定种子、训练器、步长规则、起点和复用结果的 SHA-256。复用上轮两组端点及四组四分之一精算预算的结果，逐组检查见[复用清单](checks/reuse.json)。
- [64](checks/late128-64.json)、[128](checks/late128-128.json)、[192](checks/late128-192.json) 轮为第一组运行中抽查。末 128 轮精算从第 385 轮开始，之前的吻合只验证起点与程序。训练中的跌倒、警告与外评分别计数。
- [训练驱动](../../tools/rf_stage_train.py)及[启动计时](../../tools/rf_stage_wave.py)使用全新目录。八组新训练全部从头开始。原学习器快照不含精确续跑所需的整批物理状态。
- [顺序训练](../../tools/rf_stage_queue.py)等待已启动的第一组返回，每组完成后[核验](../../tools/rf_stage_audit.py)并保存 records 下的收据和 100 文件压缩包。退出码、完整日志、各个 Actor、Adam 步数、时钟和实际精算次数分别校验。失败不会被自动重跑覆盖。
- [评测队列](../../tools/rf_stage_finish.py)在训练退出后先评所有末次快照，再逐个轮次轮换顺序。每个批次含 8 种子 × 3 面板 × 384 世界。末次对照冻结评分器抽查三个面板。[复用和权重绑定](../../tools/rf_stage_eval.py)只允许预先指定的相同开头。必须通过前缀日志、八份策略哈希、旧评测哈希及面板条件检查。任一策略有变便重新仿真整批。若旧证据损坏则报错。引用文件以 .ref.json 结尾，单列原用时，新增仿真为零。
- 两阶段分别保存 full/finished.json 和 scores/finished.json。64 个新组评测节点最多复用 20 个。最终成绩要核实全部记录与失败列表。

在仓库根目录可运行离线测试，不需要显卡或服务器连接。

~~~bash
python -B -m unittest discover -s tests -p "test_rf_stages.py" -v
~~~
