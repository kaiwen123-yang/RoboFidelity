# RoboFidelity 接手约定

**1 月 2 日晚重新接手**　[研究目标](RESEARCH.md) · [七阶段和反例](docs/review02.md) · [预测误差](docs/forecast02.md) · [五组回放](docs/cases02.md) · [实验设计](docs/online02.md) · [登记](docs/registry26.md) · [日志](logs/daily/2027-01-02.md) · [单次估时](tools/rf_eta02.py) · [存储和恢复](docs/storage02.md)。GPU 按 isolate02 → lean02 → roster02 → arena02 → shared02 → tempo02 → sign02 → move02 → compact02 → fixed02 → single02 → twin02 → price02 → repack02 → pipeline02 接续。CPU 由 cross02 → shadow02 的六路和 dog02 → dogpair02、hand02 → fingerpair02 的八、六路并行。32 拍与 8 拍分别对同频随机，新旧身份分开。终态、实际交齐和发布分别核对。无日历截止。回放用 film02。verdict02 只读各上游的终态和实际判分。第二开发组须先过同质量及成本门，second02 → repeat02 → challengers02 → system02 → alone02，verifyb02 读结果。去定价直接 24 份及固定分波同轨，整组质量未过。

**1 月 2 日结项复查**　[研究目标](RESEARCH.md) · [完整复核与后续建议](logs/daily/2027-01-02.md) · [末三批逐身份数据](data/review02/observed.json)。guard30、joint30、grade30 和 bridge30 查终态。两阶段和末段预警的首次成本分列，4.0 完整参照与混合求解分开。原批已结束，同质量十倍仍未通过。后续建议未派发。

**1 月 1 日复查**　[研究目标](RESEARCH.md) · [当日核验](logs/daily/2027-01-01.md) · [逐身份证据](data/review01/observed.json)。区分 anchor30 全员末段精算和 guard30 按退化预警保护。前者比较 signal、full64 和 random64，后者另核对同人数随机子集和首次标定成本。固定名额的连续学习看 seatdog28 与 hand30 完整结果。保留原队列和质量门。

**12 月 31 日下午复查**　[研究目标](RESEARCH.md) · [当日进展](logs/daily/2026-12-31.md) · [逐策略对照](data/review31/afternoon.json)。protect29 的 both 在动态分配上短时加算并换位。核对同一起点的 watch29/control。固定 128 候选的末段全精算仍以 anchor30 的 signal 与 full64 为准，另查 random64。原队列不变。

**12 月 31 日复查**　[研究目标](RESEARCH.md) · [复跑与同精算量对照](logs/daily/2026-12-31.md) · [逐身份复算](data/review31/observed.json)。replay29 的独立复跑与 bridge30 的混合求解分开判断。triage29 使用旧动态分配前缀，不能代替 anchor30 的 signal 与 full64 配对。保留原队列。

**12 月 30 日接续**　[研究目标](RESEARCH.md) · [提前保护与分档容差](docs/guard30.md) · [当日复算](logs/daily/2026-12-30.md)。GPU 按 protect29 → anchor30 → window30 → guard30 → tier30 → joint30 → grade30 → bridge30 自动接续。scan30 只读旧回执，CPU 按 turnalarm29 → hand30 接手原五路。无日历截止。先核对 anchor30 的同前缀与末段收益上限。4.0 须看 replay29 同配置全程核验。预警、实际收益、整组质量与交付用时分开判断。

[预警效果复算](data/review30/pulses.json) · [模型与发布核验](data/review30/calibration.json)。分开判断识别低分、预判退化与加算能否补救。等人数随机挑策略和等名额随机挑世界分别核对。旧 128 增至 256 的配对不可代替新 512 全精算。

**12 月 29 日晚接续**　[研究目标](RESEARCH.md) · [训练预警与按需精算](docs/alert29.md)。GPU 在原链末端按 confirm29 → watch29 → pulse29 → replay29 → triage29 → protect29 自动接续。CPU 按 finger29 → turnalarm29 接手原五路。无日期截止。预警、加算后的真实收益、同质量时间分开判断。4.0 完整重复只看 replay29 的 check-方法，首轮及 12 轮通过不替代 512 轮第二次独立复跑。

**12 月 29 日 GPU 接续**　[质量恢复与复现](docs/restore29.md)。layout28 → drift29 → substep29 → rescue29 → timing29 → rank29 → confirm29。原开关探针 origin29 读路径失败，补测看 detail29。两次均已自动归还显卡。在单独的 runs/repair-原批名/comparison.json 查重建报告，原失败保留。查看各方法 gate 的 stable 及原始差异。原 14 + 6 路和待接手的 9 + 5 路 CPU 不变。seatleap28 完全结束后再由 finger29 接手其五路，不设日历截止。

[4.0 首轮复现证据](docs/restore29.md)显示，原约束行排序与椭圆摩擦锥海森项累加顺序同时恢复时，110、111 两组首轮相同。另六组均在第一拍分叉。长期能否复现看 confirm29，整组质量与同质量时间另验。

**研究主目标是大规模机器人强化学习的计算加速。** 在同一硬件、任务、训练预算与质量要求下，更早交齐各类合格策略，提高每 GPU 小时合格产出。先读 [RESEARCH.md](RESEARCH.md)。科学问题是精算对学习的作用何时能事先判断并转化为节时。数学问题是在质量、可信度、独立性与资源约束下，联合优化计算分配、数值求解和调度，缩短分任务交齐用时。

[12 月 29 日晚间复查](logs/daily/2026-12-29.md) · [逐身份数据](data/review29/paired-evening.json)。rescue29 的 control 完整复跑与旧 price-direct 对齐，末段改 256 没有恢复整组质量。两组沿用 4.2，不能作为 4.0 修复后的长期复现。

[末 64 轮复核](data/review29/last64-audit.json)显示 tail512 满足交齐时间，整组严格率未过。用时与同质量倍率分开。tight 的两次短测和长期质量应分开，最新回执见[当日日志](logs/daily/2026-12-29.md)。

**12 月 29 日回执更正**　见[逐组复查](logs/daily/2026-12-29.md)和[配对数据](data/review28/observed-20261229.json)。stack28、route28 和 layout28 的最终汇总因 ROOT 未定义失败，按各方法的 `receipts/<方法>-report.json` 与八次原始外评复算。stack28 的 4.0 同布局长训另因复现未过而被挡。保留失败，不能按上传状态判断合格。route28 的固定 128 对照是旧排序，新收益模型只看 seatdog28 和 seatleap28。

**12 月 28 日后续执行决定**　负责人已授权现有 D54 上的[六方向原版验证](docs/wave28.md)。重点核对换栈与精算的真实学习价值。灵巧手、G1 和 Franka 并行，[原 V3 直接 24 份](docs/dense27.md)已交六份，同名单相对独立快 5.795 倍。GPU 已自动交接。实际批次以[登记](docs/registry26.md)为准。无日历截止，不调整三项创新、十倍探索与正式质量门。

先查 cause28 的四个年龄报告与 multi28 的分机型配对。CPU 14 路 cause28 与六路 multi28 → recovery28 并行。GPU dense27 → exam28 → stack28 → route28 → layout28。新批读 runs/report/comparison.json 与 upload/verified.json。rf_status26.py --current 含新批，rf_finish28.py 只估原 27 日登记。原批、交付与发布分别判断。

**第一项创新 · [固定 128 个名额的学习收益对照](docs/seat28.md)。** 负责人已授权原版 Go2 和 LEAP Hand 每拍各精算 128 个世界。先做单换、十六换位与独立随机，再按未参与拟合的身份持续验证。手部为 128/1,024，与旧 256 名额区分。仅限 CPU 开发证据。原七批、显卡顺序、三项创新和同质量十倍目标不变。

**有效接续为 seatpair28 → seatdog28 与 seatleap28。** 先读 seatpilot28 的 Go2 和 seatcheck28 的手部各五条原始回执，再查 seatpair28 的同名单重复及逐拍换位复算。保留原手部角度统计错误和旧配对维度错误。seatgo28、seathand28、seatspin28 按冻结门槛不能进入训练，不重发，不计入样本。两主批等 cause28 终态与本机型复算合格，再分用释放的 9 + 5 路 CPU。显卡和原六路接续不动。现场工具的 `--current` 标明旧批对应的新入口，`--current --json` 保留逐项阻塞明细。先读各自 runs/report/comparison.json、runs/effect-轮次/comparison.json 与 upload/verified.json。只核对先导复现和后续控制，不能给设备交付记信用。

**12 月 28 日复盘**　[从头交付复盘与 P1–P7](docs/review28.md) · [下一轮建议](docs/design28.md) · [早期试验、视频和论文](docs/evidence28.md)

同一开发名单 B0 到 B1 的交六份时间比为 3.8735。联合候选已完成从头训练，严格率比 B1 低 8.33 个百分点，不能报同质量十倍或相对 B2 的 15%。twin27 全宽筛选为否。直接 24 份和 B1 的 576 个面板行对齐，B2 未冻结。后续执行见页首登记。

**12 月 27–28 日原版接续**　[本轮取舍](docs/decision27.md) · [校准与交付](docs/full27.md) · [计划指纹](docs/registry26.md) · [回执与复算](docs/outcome27.md) · [逐日记录](logs/daily/README.md)

[各批完成时间与估算方法](docs/finish28.md)按北京时间查看。实际终态、交齐和上传分开。估时不控制进程。

**D54 原版设备顺序**　resume27 → palm27 → route27 → anchor27 → budget27 → full27 → single27 → prefix27 → twin27 → dense27。最后三批依次核对公共裁判、同输入分档和原 V3 直接 24 份。各自生成 `runs/report/comparison.json`，另读 `dense27/runs/report/delivery.txt`。旧 relay26 的写入失败与新比较分别记录。Go2 从头按 24 份交 6 份，手部按每组 6 份交 4 份。另起回合的末段结果、固定工作量和从头交齐的时间分开。

**CPU 主顺序**　history27 → readout27 → grip27 → cadence27。另有 history27 → transfer27 → horizon27 的四路分支，与主链后续各自的 12 路并行。核对 G1 和 Franka 的真实学习、Go2 的预报时长及[等额分时训练](docs/cadence27.md)。transfer27 后另开两路低优先级 [trigger27](docs/trigger27.md)，研究八拍精算的实际学习价值。四批各自汇总在 `runs/report/comparison.json`。budget27 还要等 history27 的拟合和 route27 的实测。outcome27 只读各自终态，产出交付表。暂停六个旧所有者，无日期截止。

跨批等待以终态和计划指纹为准。`--current` 区分自动接续与指纹不符。旧状态页中的“等项目负责人决定”若指向 lanes-complete.json#plan，无需人工签发。

[两序等人数节时与 P1–P7](docs/overnight27.md) · [论文依据](docs/literature27.md) · [资源使用](docs/utilization27.md) · [同轮次和同场景的两段回放](docs/video27.md) · [历史发布核验及权重恢复](docs/storage27.md)

**12 月 26 日恢复原版开发。** 经负责人明确授权，在现有 D54 执行[按批登记的研究](docs/plan.md)，先读[终态复算与本轮设计](docs/restart26.md)。不改旧部署和回执，不复活旧队列。新任务用独立目录与计划指纹、tmux 依赖和私有状态。卡内正式计时独占，CPU 任务分开。无日期截止。D57 只读历史，G 盘开发、提交、推送。仅清理本项目中已逐件核验发布且不影响训练、测试及恢复的冗余文件。未增加付费设备。

**第四层自主物理引擎只做规划，待负责人单独评审。** 先看[范围与版本](docs/engine/README.md)和[评审提纲](docs/engine/review.md)。从源模型、碰撞、积分到训练与恢复均须有自主路径，覆盖复杂多刚体、任意复杂凹三角网格、完整软体、流体及双向耦合。三项创新、原训练与留出安排不变。原版授权不包含启动这项开发，不据此改队列、部署或开启 NCS。

**先完成现有全部规划，再逐步开发 NCS 版。** [Nature Computational Science 后续路线](docs/ncs/README.md)是以纯仿真为主的最终冲刺规划。不得将其验证条件前移到现行开发或占用原留出集。原队列或原规划结束均不自动启动 NCS，须有负责人明确的开发范围并另行登记。

**接续入口**　[各批任务、前置关系、源码版本和完整指纹](docs/registry26.md) · [一次性现场核验](tools/rf_status26.py)。灵巧手含 [CPU 训练](docs/dex26.md)和[设备训练](docs/handgpu26.md)。每次交接查实测回执，原失败与补测分列。不要把混合求解核、PPO 学习段与评测环节的倍率相乘。

**上一轮只查回执。** [换位分配](docs/exchange26.md)不能用已知未来的名单做线上选择。保留 [Go2 末段](docs/relay26.md)原 448 轮权重、优化器和评测输入，[灵巧手对照](docs/handshare26.md)保留原生裁判和可恢复共享权重。旧结果查[复算](docs/overnight27.md)和[历史](docs/history/origins26.md)。

**优先级按研究结论安排。** 每批明确会改变三项贡献中的哪一项判断。优先打通分配、求解和共享训练，比较实际同质量交付。已解释的局部现象、额外控制调参和只增加作业数的检查让位给直接对照。灵巧手是跨机型验证，不能脱离加速目标。

**自审后负责人重新授权推进原版。** 先读[自审结论](docs/review26.md)和[联合验证顺序](docs/integration26.md)。原有任务不重发。新增任务必须与旧批分开登记，以[清单](docs/registry26.md)和各自回执为准。分配、必要求解与共享在同一训练中对照，保留最强简单对手。

[逐场景核验与时间上限](docs/paired27.md) · [末段联合结果](docs/joint64.md) · [交互复算页](docs/acceleration27.html) · [人形与机械臂的分层反例](docs/basecases27.md) · [手部交四份对照](docs/hand-results27.md) · [选点及求解结果](docs/core27.md)

[G1 和 Franka 的从头结果](docs/cross-results27.md)已签收。当前预测器没有稳定胜过简单对照，两种任务暂不晋级 GPU 动态分配。另核对[逐例时点与回放](docs/cross-video27.md)，不能把看见预警算作增算有益。

history27、route27 已签收。[名额估值复核](docs/margins27.md)显示第 256 轮大幅高估覆盖。原定价保留作对照。连续历史能量未稳定胜周期，原方案的 10⁻⁷ 和 128 槽先获数值近似开发准入，后续从头比较已交六份，全组严格率未通过。

palm27 两组均同轨，第一组交一份，第二组交四份。动态补位胜过同容量固定方案，整卡最快为固定六份。resume27 已签收。16 槽动态补位相对固定波次，两序训练省 19.16%，首序含一次外评省 10.31%。换位未胜周期。自研与全通用使用同一分配规则，仅第一次更新的完整名单相同。保留旧批失败，末段没有交付信用。公共裁判优化须同样开放给各方。

## 每次先做什么

1. 用 `git rev-parse --show-toplevel`、`git status -sb`、`git log -1 --oneline` 确认工作区和他人改动。先读 [RESEARCH.md](RESEARCH.md)、[验收配置](config/acceleration.json)、[当前计划](docs/plan.md)和[最近日志](logs/daily/README.md)。
2. 读[项目首页](README.md)、[研究依据](docs/research.md)、[分阶段验证](docs/validation.md)、[交接步骤](docs/handoff.md)和本机存在的 `local/workspace.md`。研究问题与三项创新以 RESEARCH.md 为准。任务权限看计划，现场状态看回执和日志。配置里的 `current` 区分本轮与历史登记，`roadmap` 只描述未来研究，不作为任务列表。
3. 先用日常中文说明要省掉哪部分实际时间、对手是谁、哪些输入和质量要求不变、结果将改变哪项决定。先说研究问题和结论，再解释编号。用户只要求复盘、解释或交接时，保留既有运行，不启动候选实验。
4. 连接 D54 时先读任务状态、tmux 和子进程、计划指纹、最新回执及上传账本。部署目录只承载当前作业，和主仓库版本可能不同。若记录冲突，写明来源和差异，保留现场。旧对话、旧计划、预计时间和文件名都不能替代回执。

## 三项贡献不能换题

| 研究问题 | 实现与决定依据 |
|---|---|
| ① 哪些物理计算可以少做 | B 逐环境估计精算能避免多少学习损害，再与实测增量耗时一起决定。用 A 的可重复参照，从接触、奖励、价值、优势、PPO 和 Adam 追到独立行为 |
| ② 怎样让必要计算更便宜 | A 自主 CUDA 接触求解，结合 B 的逐世界请求。计入选择、分组、同步和通用回退 |
| ③ 怎样让多份独立训练共用硬件 | C 在 V3 上做 CPU–GPU 动态执行。每份策略先独立决定预算、世界和档位，保留模型、优化器、随机流、物理状态与后续更新。公共时钟只作对照和执行工具 |

B0 独立，B1 固定 V3 合批，B2 同栈最快合格固定档，B3 三项全部启用。4.74 倍仅是 D57 历史 Go2 满队列决策吞吐。新增收益直接对同机复测的 B1，正式验收还要求对 B2 节时至少 15% 并满足质量与复现约束。证据不全填 NA。单份时延、整批墙钟、满队列吞吐和合格交付分别报告。保留失败、未达标和第一个数值差异，微测与固定轮数不得代替同质量用时。

**多动作仅规划。** [动作清单](docs/actions.md)和[验收草案](docs/action-protocol.md)将同一机器人的不同技能分开验证。保留旧协议。先有独立裁判和可靠固定基准，再分别证明换动作、换机型和混合交付。不得将规划当作作业接到当前七批之后。

## 开发与最终验证分开

- **开发期。** Go2 停走、G1 抗扰、Franka 抓取加 LEAP Hand 持物、绕轴旋转与三维重定向。逐机型先有可信物理参照、合格基线和独立裁判。不能把 Go2 阈值搬给其他任务，不能把四足专核或 CPU 结果当作通用 GPU 加速。
- **硬件。** RTX PRO 6000 主开发。重点结构变更后在 RTX 4090 做跨架构短测，候选稳定后用 RTX 5090 验同代不同规模。先准备可移植构建、输入与回传，现有 `sm_120` 脚本绑定 D54。租时估算只在带日期日志中更新，估算不授权开机或设截止时间。
- **最终留出。** ANYmal C、Unitree H1、UR5e、Allegro Hand 与 H100 或 A100 中至少一种架构保留到冻结后。分开换机型、换 GPU、联合迁移和混合队列。提前看结果调参后须重新划分。直接迁移与限额校准分别报告，校准计时。无人船、双臂与软体另设任务和参照。
- **证据。** 同算法同机换宽、换伙伴、补位和恢复要逐身份复现。跨架构保留首差、重测同卡基线和独立质量。统一负载与各卡最佳容量分表。单次信息价值上限、局部矩阵结构与执行不变性的充分条件须注明适用假设。研究模型、验证维度和设备数量不增加创新点。

## 接续与变更

- [已结项 512 轮验证](docs/long23.md)只登记 D54 原三机型。long23 有两个区组、11 种配置、22 个训练组和 528 批独立 E12。依赖同一组 512 轮训练回执后，分别计时并验全部八个快照。测试 1×24 对 3×8 原 V3、三个固定八席块对同栈 3×8 及直接 24 席。0.2、1、2 ms 训练分别比较，裁判统一 0.2 ms。long23cpu 是 G1 与 Franka 各自的 512 轮 CPU 配对验证，不计为 GPU 产出。
- long23、long23cpu、scale23 均已结项，不重新派发。[verify26](docs/restart26.md) 复用原权重和评测行。[value26](docs/value26.md) 仅在 CPU 上用原权重生成新的同父分支。每批按[交接](docs/handoff.md)核对签收、首差、失败、发布读回和后续依赖，无日期截止。
- 旧 next22、cross22、route22 [已经交付](docs/overnight23.md)，不重启。c04、b01 等六个旧所有者继续暂停。不要把训练结束、数值核验或上传成功当成独立质量合格。

- 改研究目标须按 RESEARCH.md 的变更约定另记决定。阶段、任务依赖、验收或恢复入口变化时，同一轮同步本文件、[执行计划](docs/plan.md)、[验证设计](docs/validation.md)、[接续说明](docs/handoff.md)、当日日志和日志索引，核对 README、RESEARCH.md、验收配置、本机入口及部署说明。只在带日期日志写动态计数和预计时间。历史方案保留原始身份，冻结脚本不用作新机启动入口。
- G 盘为 Windows 主工作区，H 盘旧仓和归档保持原样。开发、提交和推送均从主工作区进行，项目代码使用相对路径。先检查差异，运行 `python -B tools/check.py` 和本次变动需要的验证，再提交、推送、读回远端版本。仅更新规划时不连接或部署到 D54。D54 顶层入口说明与各次冻结运行副本分开，保留既有程序、计划、回执和恢复依赖。

## 每日工作日志

用户要求按**实际工作日**记录研究和工程进展。按北京时间使用 `logs/daily/YYYY-MM-DD.md`，同一天在同一文件内按时间顺序追加。每次实际查证、开发、复算、提交或修正后随工作更新，结束前核实当天记录已随代码和证据提交。跨日时在新日期的文件中记录当日工作，并链接上一天。没有实际工作无需写空日志。

**不要为日志建立定时任务、计划提醒或轮询服务。** 日志由正在处理任务的人或代理在工作时维护。基于事件的测试只验证内容，不自动撰写日志。

每段至少回答以下问题。

1. 当时要解决什么问题，使用哪份输入、来源提交、机器、任务或数据集。
2. 实际完成了哪些操作，用什么方法、对照、统计单位和计时口径。历史材料整理和新实验分开。
3. 发现什么问题，包括失败、异常、反例和未确认事项。说明如何查证、修正、重试或保留失败。
4. 取得了什么结果、推进了哪个假设或阶段、哪些结论仍不能下。附可复算的文件、提交、发布件或工作流证据。
5. 下一步具体要做什么，有哪些依赖、判断标准和应避免的重复操作。

尊重已记录的原始结果。更正时追加新证据和更正缘由，不回写成早已成功。保留公共研究材料所需的可追溯信息，避免记录登录凭据、私密连接配置和无关个人资料。
