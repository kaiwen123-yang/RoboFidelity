# RoboFidelity

**1 月 2 日晚重新接手**　[研究判断](docs/assessment02.md) · [工作目标](RESEARCH.md) · [接续图](docs/round02.md) · [登记](docs/registry26.md) · [逐日实测](logs/daily/README.md) · [新视频](docs/native-replays02.md) · [Go2 回放](docs/cases02.md) · [发布和恢复](docs/storage02.md)。D54 原版研究沿用三项创新。旧组直接 24 份同质量 5.795 倍，混合方案的十倍尚未通过。有效执行取 execution_20270102 与 rf_status26.py . --round02。首组决策查 recount02，独立复验查 beval02，新增预算查 trade02。旧七个未执行入口不重发，不设日历截止。

<details>
<summary>早期接续与当时判断，仅查历史证据</summary>

**1 月 2 日结项复查**　[研究目标](RESEARCH.md) · [完整复核与后续建议](logs/daily/2027-01-02.md) · [末三批逐身份数据](data/review02/observed.json)。guard30、joint30、grade30 和 bridge30 查终态。两阶段和末段预警的首次成本分列，4.0 完整参照与混合求解分开。原批已结束，同质量十倍仍未通过。后续建议未派发。

**12 月 30 日接续**　[研究目标](RESEARCH.md) · [提前保护与分档容差](docs/guard30.md) · [当日复算](logs/daily/2026-12-30.md)。GPU 按 protect29 → anchor30 → window30 → guard30 → tier30 → joint30 → grade30 → bridge30 自动接续。scan30 只读旧回执，CPU 按 turnalarm29 → hand30 接手原五路。无日历截止。先核对 anchor30 的同前缀与末段收益上限。4.0 须看 replay29 同配置全程核验。预警、实际收益、整组质量与交付用时分开判断。

**12 月 29 日晚接续**　[研究目标](RESEARCH.md) · [训练预警与按需精算](docs/alert29.md)。GPU 在原链末端按 confirm29 → watch29 → pulse29 → replay29 → triage29 → protect29 自动接续。CPU 按 finger29 → turnalarm29 接手原五路。无日期截止。预警、加算后的真实收益、同质量时间分开判断。4.0 完整重复只看 replay29 的 check-方法，首轮及 12 轮通过不替代 512 轮第二次独立复跑。

**12 月 29 日 GPU 接续**　[质量恢复与复现](docs/restore29.md)。layout28 → drift29 → substep29 → rescue29 → timing29 → rank29 → confirm29。原开关探针 origin29 读路径失败，补测看 detail29。两次各在 rescue29 的短先导之间独占、结束自动归还。在单独的 runs/repair-原批名/comparison.json 查重建报告，原失败保留。查看各方法 gate 的 stable 及原始差异。原 14 + 6 路和待接手的 9 + 5 路 CPU 不变。seatleap28 完全结束后再由 finger29 接手其五路，不设日历截止。

**12 月 28 日后续执行决定**　按[研究目标](RESEARCH.md)，负责人已授权现有 D54 上的[六方向原版验证](docs/wave28.md)。重点核对换栈与精算的真实学习价值。灵巧手、G1 和 Franka 并行，[原 V3 直接 24 份](docs/dense27.md)已交六份，同名单相对独立快 5.795 倍。GPU 已自动交接。实际批次以[登记](docs/registry26.md)为准。无日历截止，不调整三项创新、十倍探索与正式质量门。

**第一项创新 · [固定 128 个名额的学习收益对照](docs/seat28.md)。** 负责人已授权原版 Go2 和 LEAP Hand 每拍各精算 128 个世界。先做单换、十六换位与独立随机，再按未参与拟合的身份持续验证。手部为 128/1,024，与旧 256 名额区分。仅限 CPU 开发证据。原七批、显卡顺序、三项创新和同质量十倍目标不变。

</details>

**让同一张显卡用更短的时间，训练出同样多、同样可靠的机器人控制策略。** 一份策略就是一个根据机器人当前状态决定下一步动作的程序。核心开发范围包括 Go2 四足停走、G1 人形平衡、Franka 抓取和 LEAP Hand 多指操作。它们分别学习、独立考试，可以共用显卡。

**优先看[本轮判断与后续决定](docs/assessment02.md)。** 时间已经可以压进十倍探索范围，但旧组去定价的固定 128 仍少 438 次严格成功、超 324 次摔倒。[三种完整布局](docs/layouts02.md)证明动态 16 席相对固定两波交六份省 6.12%，显存足够时直接 24 份更快。接下来分别看[计算总量](docs/dose02.md)、[六个并行任务](docs/fleet02.md)和[学习效果能否重复](docs/fork02.md)。

[跨机型逐场景结果](docs/forecast02.md) · [同动作探针](docs/probes02.md) · [手部判分](docs/continue02.md) · [本轮开发发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev02-20270102) · [当前一次性估时](tools/rf_eta02.py)

**换动作以后还能省多少时间？** [多动作路线](docs/actions.md)把机器狗跑跳、上下楼与越障，人形全身动作，机械臂接触操作和灵巧手连续换指列入未来验证。[实验设计](docs/action-protocol.md)分开考单项训练、多技能切换和混合交付。仅做规划，原有结果只覆盖已测任务。

**12 月 28 日开发结果**　[从头交付复盘与 P1–P7](docs/review28.md) · [下一轮建议](docs/design28.md) · [早期试验、视频和论文](docs/evidence28.md)

D54 的 Go2 同一组 24 份训练中，交齐六份连续合格策略，独立运行用 39,811 秒，原 V3 三组各八份用 10,278 秒，直接合并 24 份用 6,870 秒，**固定布局同质量分别快 3.87 和 5.795 倍**。三项联合候选用 4,012 秒交六份，但全组末轮严格成功率从 79.16% 降至 70.83%，超过允许的 2 个百分点退化。十倍与对最快合格固定档的 15% 节时均未证实。

[研究目标与验收标准](RESEARCH.md) · [现在做什么](docs/plan.md) · [开发与最终验证](docs/validation.md) · [接手时怎么查](docs/handoff.md) · [每日日志](logs/daily/README.md) · [12 月 27 日登记的估算](docs/finish28.md)

[交互复算页](docs/acceleration27.html) · [前轮 P1–P7](docs/overnight27.md) · [12 月 27 日研究取舍](docs/decision27.md) · [按批登记](docs/registry26.md) · [设备采样](docs/utilization27.md) · [结果复算](docs/outcome27.md) · [灵巧手视频](docs/video27.md) · [G1 和 Franka 回放](docs/cross-video27.md) · [近期论文](docs/literature27.md) · [历史核验和恢复](docs/storage27.md)

## 12 月 28 日及以前的实测证据

**十倍是独立运行对完整系统的同质量交付目标。** 新方法还要和原 V3 直接比，并在正式复验中比最快合格固定档节时至少 15%。三个分母不同。开发试验使用已经见过的起点，缺了对应的独立评测或不足交付人数，速度比记 NA。

| 研究问题 | 既有证据和下一项验证 |
|---|---|
| **B　精算给谁** | [同一组 Go2 场景](docs/paired27.md)换成 0.4 ms 训练，末轮净损失 3,633 个成功案例。事后能挑出高误差，换一种未来仍有用的部分小得多。[连续历史和实际 PPO](docs/core27.md)中，新能量对随机有改善，未稳定胜周期。[第 256 轮的预算估值](docs/margins27.md)预计覆盖 49.66%，实测仅 29.33%。另查[预报空间](docs/forecast27.md)、[时长](docs/horizon27.md)、[等额分时训练](docs/cadence27.md)与[实际代价](docs/budget27.md) |
| **A　必要计算怎样省** | [末段 64 轮](docs/joint64.md)中只有 2.11% 的世界动作需回退，却每拍都触发两档通用求解。[12 轮新实测](docs/core27.md)原容差下循环仅省 0.81%，10⁻⁷ 时省 29.38%，但已改变物理、训练及后续请求。[同输入分档](docs/twin27.md)在 16、24 席有局部收益，未通过全宽筛选 |
| **C　怎样共用一张卡** | [固定八席学习图和合并外评](docs/overnight27.md)两组各交七份，合计省 26.83%。[16 槽动态补位](docs/joint64.md)对固定波次只看末段训练省 19.16%，首序含外评省 10.31%。整卡最佳和同容量要分别比 |
| **跨机型** | [5 ms 灵巧手](docs/handshare26.md)固定共享完成相同工作量省 27.74%，两组都未交齐四份。[2 ms 的四种布局](docs/hand-results27.md)同轨，第一组只交一份，第二组交齐四份从独立并发的 1,698.35 秒缩至固定共享的 675.77 秒。[G1 和 Franka 的 168 份从头训练](docs/cross-results27.md)已签收。G1 未胜踝补偿，Franka 的增益也出现在随机和反序，[八拍试验](docs/trigger27.md)也未稳定胜过同频随机，见[各机型实测](docs/evidence28.md) |

**完整系统**　[原 V3 与独立基准](docs/anchor27.md)、[直接 24 份的强固定布局](docs/dense27.md)、[受保护的联合训练及周期对照](docs/full27.md)按同机 24 份交六份计时。[公共裁判优化](docs/prefix27.md)须提供给全部方法，不能将各段比例相乘。作业结束和发布验证分别查 [D54 接续说明](docs/handoff.md)和[12 月 27 日 Release](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev27-20261227)。

## 哪些计算值得做

以 Go2 为例，机器人每 20 毫秒决定一次动作。电脑可以把这段时间分成 100 小步，也可以只算 20 小步。后者通常更省时间，但可能漏掉脚刚碰到地面的变化。我们想知道哪些时候值得多算，哪些时候能少算，还要让同时训练的其他策略不受影响。

科学上要弄清楚，能否提前识别那些会让机器人学错动作的计算误差。数学上要在质量、物理可信度、训练独立性与硬件资源限制下，一起决定每个环境算多少、怎样求解、哪些请求一起执行，最小化各类策略全部交齐的时间。

## 怎样才算成功

假设要在一张卡上交付 8 份通过独立测试的策略。现有最快、已经把工作合在一起算的合格方案需要 10 小时。新系统要争取用 **8.5 小时以内**交齐，控制质量、物理可信度和复现要求都要满足。这里是 15% 节时目标的算例，尚无这个成绩。

## 我们打算怎样省时间

1. **找出哪里可以少算。** 机器狗的脚快要接触地面时，算得太粗可能让它学错发力时机。另一些时刻，多算几次对学到的动作几乎没有帮助。我们从相同状态分两路试，找出差异是否会影响最终考试。
2. **让显卡真的少花时间。** 写自己的 CUDA 接触求解器，把需要相似计算量的仿真放在一起处理。分组、搬运、等待、遇到复杂接触改用通用求解器的时间都计入。
3. **让多份训练安全共用一张卡。** 有空位就补入新任务。每份策略保留自己的参数、训练进度和随机数。仅仅换了同卡伙伴或同时训练的份数，原策略也应能按原样继续。

## 固定共享的收益与联合系统的质量缺口

旧版 V3 把多份工作合起来算，在 Go2 满队列下每秒处理的决策数提高了 **4.74 倍**。[同机开发对照](docs/review28.md)已直接测量交付，联合方案未过同质量门。旧吞吐、固定共享和联合训练三个比值不能相乘。

[同卡正反序](docs/restart26.md)在 512 轮后核对所有身份和外评。旧 V3 改变布局缩短同人数交付时间 29.75%，新栈原版 0.2 ms 固定八席节时 13.01%。直接扩大学习宽度会分叉。这些历史结果和随后使用学习图及合并外评的结果各有自己的对手。混合物理还要计入按实际状态筛选和通用回退，且必须通过独立控制验证。

**已结项的 [512 轮长期验证](docs/long23.md)** 分开记录 Go2 GPU 训练和外评、G1 与 Franka CPU 配对，以及 Go2 专用 CUDA 求解核的隔离时间。完整系统的合格加速尚未测得。

## 哪些留到最后测

开发期用 RTX PRO 6000 和 RTX 4090，候选稳定后用 RTX 5090 测同代不同规模。LEAP Hand 从持物到掌内旋转，检验多指换接触时少算的代价。算法冻结后，用未参与调参的 ANYmal C、H1、UR5e、Allegro Hand 和 H100 或 A100 检验跨机型、跨架构和联合迁移。无人船、双臂和软体机器人另设物理与行为标准。每张卡分别与自己的同机基线比较。[完整验证设计](docs/validation.md)

## 历史和后续范围

- [独立建仓前的 P08](docs/history/origins26.md) · [12 月 26 日科学自审](docs/review26.md) · [联合验证顺序](docs/integration26.md) · [近期方法](docs/literature26.md)
- [逐世界价值](docs/value26.md) · [换位](docs/exchange26.md) · [自研接触进入训练](docs/bridge26.md) · [末段原方案](docs/relay26.md) · [G1 与 Franka 同卡](docs/fleet26.md)
- [灵巧手的三个训练任务](docs/dex26.md) · [1,024 世界设备训练](docs/handgpu26.md) · [早期手部回放](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-dev26-20261226/hand26.mp4)
- [第四层自主引擎](docs/engine/README.md)已有[评审提纲](docs/engine/review.md)和[工作量估计](docs/engine/effort.md)。复杂刚体、凹三角网格、软体、流体及耦合范围保留，单独评审。先完成现有规划，再逐步推进以纯仿真为主的 [Nature Computational Science 后续研究](docs/ncs/README.md)。两条路线都没有自动启动条件，研究贡献仍是 B、A、C。

## 需要深入时

| 想了解的事 | 入口 |
|---|---|
| 三项研究贡献、四种对照和合格条件 | [研究定位](RESEARCH.md) · [机器可读约定](config/acceleration.json) |
| 为什么调整方向，过去哪些方法失败了 | [证据与决策](docs/research.md) · [早期实验和资料索引](docs/history/README.md) |
| 怎样找到结果和复算 | [离线复核](docs/reproduce.md) · [GitHub 发布件](https://github.com/kaiwen123-yang/RoboFidelity/releases) |
| 开发时如何交接 | [项目约定](AGENTS.md) · [D54 查证与恢复](docs/handoff.md) |

在仓库根目录运行 `python -B tools/check.py` 可离线检查已保存的证据、测试和文档链接，不会启动训练。
