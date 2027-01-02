# 原版开发接手指南

[核心结论与下一步](assessment02.md) · [研究目标](../RESEARCH.md) · [P1–P7 与证据范围](review02.md) · [原始问题和测量设计](online02.md) · [登记表](registry26.md) · [最新实测及时间](../logs/daily/README.md) · [1 月 3 日现场](../logs/daily/2027-01-03.md) · [存储与恢复](storage02.md)

这轮先回答一个问题。相同任务、相同起点数和训练预算下，能否用更少的整卡时间，交齐至少同样多、同样可靠的策略。Go2 主试验用 24 份从头训练、连续两次通过、交六份和末轮整组质量。G1、Franka、LEAP Hand 分别检验机型差异，保留各自的任务、行为和风险定义。不允许合并四种任务的分数。

## 按结果决定下一步

| 要作的判断 | 先读什么 | 什么会改变结论 |
|---|---|---|
| 同一批训练到底能省多少 | [历史交付](review02.md)、[三种布局](layouts02.md)、本组 recount02 | 分清开始训练、首次交六、完整八次评测、标定、验证与上传。B0、B1 和直接 24 份任一缺失、异轨或未交齐，都不报本组同质量倍数 |
| ① 哪些计算可以省 | arena02 与 tempo02 各自的随机、物理、半随机物理和有符号估计，另看 sign02、twin02、price02 | 相同窗口、名额和测量开销，分别看预测、真实行为、摔倒与时间。不能拿最差对照、局部一致或避开了难例支持收益 |
| ② 必需计算能否更便宜 | [isolate02 首差](../data/review02/isolation.json)、compact02 的 verify 和 gate、fixed02 | 先核完整掩码、未回退输出、回退和各档实际工作量，再比较两序与长期轨迹。未过门时保留原因。4.0 全精参照与混合求解分开 |
| ③ 多份训练能否共用一张卡 | lean02、move02、repack02 和 pipeline02 | 动态 16 席先比固定 16 加 8，再比直接 24。要复现逐身份动作、优化器、采样流、状态与独立考试。重叠区间不能直接记作净节时 |
| 新区组是否值得再验 | recount02 总表、bwide02 的 admit | 使用实际冷启动时间，须满足质量、快过最强简单对照、快过 B1 并比最快合格固定档省时至少 15%。可变预算须真的移动过名额。未获准时结束依赖项，不换名单 |
| 信号能否跨机器人 | [跨机型核对](forecast02.md)、[配对方差与控制](probes02.md)、[手部续训](continue02.md)、[Go2](cases02.md)、[G1 和 Franka](native-replays02.md) | G1 先查固定控制与学习基线，Franka 先查区组反转。原生 CPU 成功、风险、预测误差、方差、用时分开。研究的是模拟内的学习价值，整卡交付仍要在设备上单独验证 |

同质量十倍用本名单实际 B0 除以候选实际交六时间。小于六份用 NA。开发中途选择出的最快固定档仍需冻结和另组确认。既往 4.74 倍、物理子步数、训练段、裁判段和实际交齐不能相乘。

## 工作量和独立性

[一次性现场核查](../tools/rf_roundaudit02.py)从有效登记逐项计算上限，各类工作不能直接相加当作训练份数。所有门和有条件项目都通过时，Go2 包含相当于 62 组 24 份从头训练和 496 次完整外评，包括第二开发组与六任务的原样复验。CPU 包含 1,008 条 512 轮从头训练、1,728 条 32 轮原生续训。另有跨动作噪声与置乱的 144 个机型、起点、年龄组合，每个产生 28 个更新后策略。训练号、年龄、置乱、多种分配和重复运行会重复使用相同父状态或初始化，均按对应协议计数。通过门槛前不能将这些上限记成已完成量。

## 实际顺序和接手条件

- 同一张 GPU 的计时依序为 isolate02 → lean02 → roster02 → arena02 → shared02 → tempo02 → sign02 → move02 → compact02 → fixed02 → single02 → twin02 → price02 → repack02 → pipeline02。收齐完整终态后交卡。CPU 的编译、验收和发布可在其他批次占卡时完成。
- 第一新组 2738101–2738124。recount02 的十二个读取节点各自等目标批次的终态。它不等待流水评测试验，不参与训练。全部结束再合并。读取目录为各批的 runs、state、receipts。总表在 recount02/runs/report/comparison.json。
- 按首组总表决定第二新组 2738201–2738224。bwide02 的 CPU 准入要等 recount02，GPU 还必须等 pipeline02。依次 bwide02 → bshare02 → bbench02 → btest02 → bsolo02。beval02 独立复查第二组，禁止合并第一组训练时间。未获准时读 admit 的原因，不能当作计算故障。
- [六个任务共用设备](fleet02.md)单独要求 pipeline02 和 bsolo02 均已到终态，实际对照也要完整。fleet02 → fleetlong02。先验六种布局，两序均达到相同轨迹与费用条件后才有新的 64 轮和 512 轮，不把同一组种子重复计为独立起点。
- [精算总量](dose02.md)按 fleetlong02 → width02 → medium02 → half02 接续。先核原求解分工与新范围，再测相同 24 个起点和四种规则的 192、256 名额。trade02 同步核对 recount02 与这两批各自的终态。它不改变第一组的选择与后续复验。
- 原生 CPU 六路 cross02 → shadow02，八路 dog02 → dogpair02，六路 hand02 → fingerpair02。每条线在其上游完整结束后才接手。[一次真实更新的分配收益](fork02.md)以相同机型、独立身份分组。cross02 终态后另用两路低优先级 CPU 运行 fork02。shadow02 结束后由 forkb02 接它的六路。两组使用不同身份，三种年龄按身份分别统计。两路与六路结束后分别接 [G1 前馈验证](support02.md) support02、supportb02，不抢占其他主计算。supportb02 的六路再接 [span02 连续精算](span02.md)。film02 单独做原权重回放。它使用结项证据，不需要等待显卡。crossfilm02 另用低优先级 CPU 重演 cross02 原生任务的已签收场景。
- 旧 verdict02、second02、repeat02、challengers02、system02、alone02、verifyb02 **均已在首个节点执行前撤下**。旧总表在读取第一份已通过的结果时会缺少函数引用。[逐项替换证明](../data/review02/superseded.json)与[测试](../tests/test_registry02.py)核对新旧计划，允许变更目录名和相应指纹。保留原程序和计划，不启动旧入口，不把替换项重复计入执行数。

## D54 一次性只读检查

在项目根目录执行。输出只是调用时点的现场。无需对话在线，不依据日期推进或停机。

~~~sh
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command} #{pane_dead}'
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --round02
/root/miniconda3/bin/python -B handoff26/tools/rf_roundaudit02.py .
/root/miniconda3/bin/python -B handoff26/tools/rf_eta02.py . --json
~~~

[现场工具](../tools/rf_status26.py)默认覆盖历史，--current 还保留 12 月接续。--round02 只显示本次有效登记。--json 可与任一范围合用。若状态文件刚落后于子进程退出，先核其回执的 id、plan、job 以及原始返回值。暂停、指纹不符、训练失败、有效阴性、依赖阻塞、未交齐和发布失败要区分。

各批的 rf_批名 执行计算和条件判断，rf_ship_批名 另管发布。核对 [Release](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev02-20270102) 的资产编号、字节、摘要和本批 upload/verified.json。只移除验明完整且再无依赖的中转件与重复件。各自的 repo 和 plan.json 是冻结记录，更新 handoff26 不会替换运行程序。D57 只读历史，保留原复现、恢复、原生控制和后续任务所需资料。


[全量文件核对](../tools/rf_roundaudit02.py)验证每一份冻结目录的源文件、解释器、运行参数、CPU 限额和原始指纹，查 tmux 的计算、发布和实际子进程。查 [新 V3 直接训练及已经结束的考试](../tools/rf_rosterread02.py)时，先确认 V24 的训练节点有有效回执，再用相同根目录运行下列命令。它把第一份训练建成参照，尚未完成的考试保持未知。

~~~sh
CUDA_VISIBLE_DEVICES=-1 next22/bin/py40 -B handoff26/tools/rf_rosterread02.py .
~~~
