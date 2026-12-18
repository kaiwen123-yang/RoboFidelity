# 分阶段实验的输入与查证

[七个主组与等预算比较](../../docs/stage-design.md) · [12 月 18 日工作记录](../../logs/daily/2026-12-18.md) · [上轮完整数据](../six/README.md)

- [试验矩阵](design.json)绑定种子、训练器、步长规则、起点和复用结果的 SHA-256。复用上轮两组端点及四组四分之一精算预算的结果，逐组检查见[复用清单](checks/reuse.json)。
- [64](checks/late128-64.json)、[128](checks/late128-128.json)、[192](checks/late128-192.json)、[256](checks/late128-256.json) 轮为第一组运行中抽查。末 128 轮精算从第 385 轮开始，之前的吻合只验证起点与程序。训练中的跌倒、警告与外评分别计数。
- [训练驱动](../../tools/rf_stage_train.py)及[启动计时](../../tools/rf_stage_wave.py)使用全新目录。八组新训练全部从头开始。原学习器快照不含精确续跑所需的整批物理状态。
- [顺序训练](../../tools/rf_stage_queue.py)等待已启动的第一组返回，每组完成后[核验](../../tools/rf_stage_audit.py)并保存 records 下的收据和 100 文件压缩包。退出码、完整日志、各个 Actor、Adam 步数、时钟和实际精算次数分别校验。失败不会被自动重跑覆盖。
- [评测队列](../../tools/rf_stage_finish.py)在训练退出后先评所有末次快照，再逐个轮次轮换顺序。每个批次含 8 种子 × 3 面板 × 384 世界。末次对照冻结评分器抽查三个面板。[复用和权重绑定](../../tools/rf_stage_eval.py)只允许预先指定的相同开头。必须通过前缀日志、八份策略哈希、旧评测哈希及面板条件检查。任一策略有变便重新仿真整批。若旧证据损坏则报错。引用文件以 .ref.json 结尾，单列原用时，新增仿真为零。
- 两阶段分别保存 full/finished.json 和 scores/finished.json。64 个新组评测节点最多复用 20 个。最终成绩要核实全部记录与失败列表。

在仓库根目录可运行离线测试，不需要显卡或服务器连接。

~~~bash
python -B -m unittest discover -s tests -p "test_rf_stages.py" -v
~~~

## 分批发布和末次复算

[传输程序](../../tools/rf_stage_publish.py)只读取本批指定文件。每组完成后核对训练收据、压缩包字节数、SHA-256 及 100 个成员名称，再上传 GitHub Release 并读回摘要。已存在的不同内容一律保留并报错。由具备 SSH 与 GitHub 授权的本机运行。全部交付或 12 小时后退出，不写每日工作日志。中断不影响 D54 的训练和评测。

全部结果通过后，stage-evidence.zip 内提供 full/finished.json、records、scores、summary.json 和 scores.csv。分开报告控制质量、整组训练用时、按原价折算的评测时间和新增评测时间。14 个方法 × 8 个时点 × 8 个种子共 896 行。取得完整包后将其解压到空目录，执行下列命令，将目录参数替换为实际路径。无需显卡或下载权重。

~~~bash
python -B tools/rf_stage_report.py path/to/extracted-evidence
~~~

[复算程序](../../tools/rf_stage_report.py)重建每个配对的成功率差、跌倒率差、去一配对结果和首次连续达标时间。汇总按固定的三面板与种子顺序重新生成并与归档逐项对照。仅有部分训练包时不能产出完整比较。
