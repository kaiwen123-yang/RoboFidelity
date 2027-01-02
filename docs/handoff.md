# RoboFidelity 交接 · 接手时先查什么

**1 月 2 日晚重新接手**　[本轮交接](../docs/round02.md) · [研究目标](../RESEARCH.md) · [七阶段与反例](../docs/review02.md) · [可重复的分配收益](../docs/fork02.md) · [预测核对](../docs/forecast02.md) · [六任务合批](../docs/fleet02.md) · [三种布局](../docs/layouts02.md) · [Go2 回放](../docs/cases02.md) · [G1 和 Franka](../docs/native-replays02.md) · [登记](../docs/registry26.md) · [逐日实测](../logs/daily/README.md) · [存储和恢复](../docs/storage02.md)。D54 现行原版开发以配置 execution_20270102 和现场指纹为准。先用 rf_status26.py . --round02 看有效计划，用 rf_eta02.py . --json 单次估时。首组看 recount02，第二开发组由 bwide02 根据质量与实际成本决定，最终看 beval02。旧 verdict02 等七个空等待入口已撤下，不重发。无日历截止。跨机型另看 fork02、forkb02 的前八拍真实干预，后续动作和置乱交叉检验。同场景动作看 film02 和 crossfilm02。G1 前馈与学习分开看 support02、supportb02。设备主链结束后按 fleet02 → fleetlong02 验六路同卡，完整训练有条件。

**有效接续。** isolate02 → lean02 → roster02 → arena02 → shared02 → tempo02 → sign02 → move02 → compact02 → fixed02 → single02 → twin02 → price02 → repack02 → pipeline02。第二组获准后按 bwide02 → bshare02 → bbench02 → btest02 → bsolo02 执行。CPU 三条主线 cross02 → shadow02，dog02 → dogpair02，hand02 → fingerpair02。训练、独立判分、整组质量和发布分别核对。

<details>
<summary>早期接续与当时判断，仅查历史证据</summary>

**1 月 2 日结项复查**　[研究目标](../RESEARCH.md) · [完整复核与后续建议](../logs/daily/2027-01-02.md) · [末三批逐身份数据](../data/review02/observed.json)。guard30、joint30、grade30 和 bridge30 查终态。两阶段和末段预警的首次成本分列，4.0 完整参照与混合求解分开。原批已结束，同质量十倍仍未通过。后续建议未派发。

**12 月 30 日接续**　[研究目标](../RESEARCH.md) · [提前保护与分档容差](../docs/guard30.md) · [当日复算](../logs/daily/2026-12-30.md)。GPU 按 protect29 → anchor30 → window30 → guard30 → tier30 → joint30 → grade30 → bridge30 自动接续。scan30 只读旧回执，CPU 按 turnalarm29 → hand30 接手原五路。无日历截止。先核对 anchor30 的同前缀与末段收益上限。4.0 须看 replay29 同配置全程核验。预警、实际收益、整组质量与交付用时分开判断。

**12 月 29 日晚接续**　[研究目标](../RESEARCH.md) · [训练预警与按需精算](../docs/alert29.md)。GPU 在原链末端按 confirm29 → watch29 → pulse29 → replay29 → triage29 → protect29 自动接续。CPU 按 finger29 → turnalarm29 接手原五路。无日期截止。预警、加算后的真实收益、同质量时间分开判断。4.0 完整重复只看 replay29 的 check-方法，首轮及 12 轮通过不替代 512 轮第二次独立复跑。

**12 月 29 日 GPU 接续**　[质量恢复与复现](restore29.md)。layout28 → drift29 → substep29 → rescue29 → timing29 → rank29 → confirm29。原开关探针 origin29 读路径失败，补测看 detail29。两次均已自动归还显卡。在单独的 runs/repair-原批名/comparison.json 查重建报告，原失败保留。查看各方法 gate 的 stable 及原始差异。原 14 + 6 路和待接手的 9 + 5 路 CPU 不变。seatleap28 完全结束后再由 finger29 接手其五路，不设日历截止。

[4.0 首轮复现证据](restore29.md)显示，原约束行排序与椭圆摩擦锥海森项累加顺序同时恢复时，110、111 两组首轮相同。另六组均在第一拍分叉。长期能否复现看 confirm29，整组质量与同质量时间另验。

[12 月 29 日晚间复查](../logs/daily/2026-12-29.md) · [逐身份数据](../data/review29/paired-evening.json)。rescue29 的 control 完整复跑与旧 price-direct 对齐，末段改 256 没有恢复整组质量。两组沿用 4.2，不能作为 4.0 修复后的长期复现。

[末 64 轮复核](../data/review29/last64-audit.json)显示 tail512 满足交齐时间，整组严格率未过。用时与同质量倍率分开。tight 的两次短测和长期质量应分开，最新回执见[当日日志](../logs/daily/2026-12-29.md)。

**12 月 29 日回执更正**　见[逐组复查](../logs/daily/2026-12-29.md)和[配对数据](../data/review28/observed-20261229.json)。stack28、route28 和 layout28 的最终汇总因 ROOT 未定义失败，按各方法的 `receipts/<方法>-report.json` 与八次原始外评复算。stack28 的 4.0 同布局长训另因复现未过而被挡。保留失败，不能按上传状态判断合格。route28 的固定 128 对照是旧排序，新收益模型只看 seatdog28 和 seatleap28。

**12 月 28 日后续执行决定**　负责人已授权现有 D54 上的[六方向原版验证](wave28.md)。重点核对换栈与精算的真实学习价值。灵巧手、G1 和 Franka 并行，[原 V3 直接 24 份](dense27.md)已交六份，同名单相对独立快 5.795 倍。GPU 已自动交接。实际批次以[登记](registry26.md)为准。无日历截止，不调整三项创新、十倍探索与正式质量门。

先查 cause28 的四个年龄报告与 multi28 的分机型配对。CPU 14 路 cause28 与六路 multi28 → recovery28 并行。GPU dense27 → exam28 → stack28 → route28 → layout28。新批读 runs/report/comparison.json 与 upload/verified.json。rf_status26.py --current 含新批，rf_finish28.py 只估原 27 日登记。原批、交付与发布分别判断。

**[跨动作验证](actions.md)目前只做规划。** [验收草案](action-protocol.md)不改变当前登记或终态依赖。现有队列结束后不自动转入多动作试验。

**交接目标。** 将可预测的学习收益、自主 CUDA 求解和独立训练的动态共享统一到同质量交付用时上。先看[研究定位](../RESEARCH.md)、[验收配置](../config/acceleration.json)、[当前计划](plan.md)、[最近日志](../logs/daily/README.md)、[首页](../README.md)和[验证设计](validation.md)。每次先说清要省掉什么时间、对照是谁、质量和复现约束是什么。

**第一项创新 · [固定 128 个名额的学习收益对照](seat28.md)。** 负责人已授权原版 Go2 和 LEAP Hand 每拍各精算 128 个世界。先做单换、十六换位与独立随机，再按未参与拟合的身份持续验证。手部为 128/1,024，与旧 256 名额区分。仅限 CPU 开发证据。原七批、显卡顺序、三项创新和同质量十倍目标不变。

**有效接续为 seatpair28 → seatdog28 与 seatleap28。** 先读 seatpilot28 的 Go2 和 seatcheck28 的手部各五条原始回执，再查 seatpair28 的同名单重复及逐拍换位复算。保留原手部角度统计错误和旧配对维度错误。seatgo28、seathand28、seatspin28 按冻结门槛不能进入训练，不重发，不计入样本。两主批等 cause28 终态与本机型复算合格，再分用释放的 9 + 5 路 CPU。显卡和原六路接续不动。现场工具的 `--current` 标明旧批对应的新入口，`--current --json` 保留逐项阻塞明细。先读各自 runs/report/comparison.json、runs/effect-轮次/comparison.json 与 upload/verified.json。只核对先导复现和后续控制，不能给设备交付记信用。

**先看 12 月 28 日的[交付表](review28.md)与[当日日志](../logs/daily/2026-12-28.md)。** outcome27 的全组质量门未过。prefix27 仅有外评信号，twin27 否定全宽晋级。[V24 交付与发布](../data/review28/v24.json)已核验。新批依赖见[执行说明](wave28.md)。

[逐场景核验与时间上限](paired27.md) · [末段联合结果](joint64.md) · [交互复算页](acceleration27.html) · [人形与机械臂的分层反例](basecases27.md) · [手部交四份对照](hand-results27.md) · [选点及求解结果](core27.md)

[G1 和 Franka 的从头结果](cross-results27.md)已签收。当前预测器没有稳定胜过简单对照，两种任务暂不晋级 GPU 动态分配。另核对[逐例时点与回放](cross-video27.md)，不能把看见预警算作增算有益。

history27、route27 已签收。[名额估值复核](margins27.md)显示第 256 轮大幅高估覆盖。原定价保留作对照。连续历史能量未稳定胜周期，原方案的 10⁻⁷ 和 128 槽先获数值近似开发准入，后续从头比较已交六份，全组严格率未通过。

palm27 两组均同轨，第一组交一份，第二组交四份。动态补位胜过同容量固定方案，整卡最快为固定六份。resume27 已签收。16 槽动态补位相对固定波次，两序训练省 19.16%，首序含一次外评省 10.31%。换位未胜周期。自研与全通用使用同一分配规则，仅第一次更新的完整名单相同。保留旧批失败，末段没有交付信用。公共裁判优化须同样开放给各方。

## 先读 12 月 27 日签发及[跨日接续](../logs/daily/2026-12-28.md)的工作

[复盘](overnight27.md) · [研究决定](decision27.md) · [登记](registry26.md) · [按批汇总](outcome27.md) · [设备采样](utilization27.md) · [历史发布核验和各批权重恢复](storage27.md)

[各批完成时间与估算方法](finish28.md)按北京时间查看。实际终态、交齐和上传分开。估时不控制进程。

**D54 原版设备顺序**　resume27 → palm27 → route27 → anchor27 → budget27 → full27 → single27 → prefix27 → twin27 → dense27。最后三批依次核对公共裁判、同输入分档和原 V3 直接 24 份。各自生成 `runs/report/comparison.json`，另读 `dense27/runs/report/delivery.txt`。旧 relay26 的写入失败与新比较分别记录。Go2 从头按 24 份交 6 份，手部按每组 6 份交 4 份。另起回合的末段结果、固定工作量和从头交齐的时间分开。

**CPU 主顺序**　history27 → readout27 → grip27 → cadence27。另有 history27 → transfer27 → horizon27 的四路分支，与主链后续各自的 12 路并行。核对 G1 和 Franka 的真实学习、Go2 的预报时长及[等额分时训练](cadence27.md)。transfer27 后另开两路低优先级 [trigger27](trigger27.md)，研究八拍精算的实际学习价值。四批各自汇总在 `runs/report/comparison.json`。budget27 还要等 history27 的拟合和 route27 的实测。outcome27 只读各自终态，产出交付表。暂停六个旧所有者，无日期截止。

冻结版 status.md 若把 lanes-complete.json#plan 写成“等项目负责人决定”，请查 `handoff26/tools/rf_status26.py . --current`。上游尚未签收时自动等待，指纹不符时显示 CHECK PLAN，须核实登记与实际终态。不要补造回执或人为解除条件。

- 保留 long23 的两组 tile02、原审计和裁判，next22/bin、next22/lib、step-cpu.npz、route22/inputs，handshare26 的共享权重和全部回执，history27 拟合、route27 与 budget27 的编译物、标定和首差。不要从文件名判断可清理性。
- 旧 relay26 中外层计时字段冲突，原终态不改。resume27 只重算已有检查并补缺。对 full27 看每身份 512 轮及 physics.json、trace.json、外评签收。B0 逐波进度在 single27/runs/B0/workers/p编号/live.json。上传单看每批 upload/status.json 和 verified.json，向 GitHub 核对编号、字节、摘要和读回。
- 计算或发布会话关闭后先查终态，不因 tmux 列表里缺少名字就启动第二份。outcome27 分别在各批终态后核算。先读 runs/joined/delivery.txt，再读 runs/delivery/delivery.txt 和 receipts/delivery.json。缺测、未通过、不可比都不能宣称加速。下方 26 日的接续顺序仅解释旧批。
- 程序和上传均可在主机脱机后继续。对话停止检查与服务器停止运算分开。原同步工作区 handoff26 保留文件夹名，REVISION 表示说明快照。命令中仍使用 rf_status26.py，它读取两批日期的登记。

~~~sh
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --current
~~~

## 12 月 26 日的上游和冻结输入

**12 月 26 日已恢复原版研发。** 先看[12 月 23 日终态与本轮设计](restart26.md)。在 D54 任务根目录，从各批同名目录的 plan.json 与 registration.json 核对新登记。先查 tmux、子进程、显存、计划 SHA-256、status.md、state、receipts 和上传账，再核对 lanes-complete.json。新代码独立部署，根目录 repo 保留原作业版本。旧六个暂停进程不是可用启动器。执行范围查[当前计划](plan.md)，无自动跨入 NCS 或付费机器。

**第四层自主引擎待单独评审。** [研究规划](engine/README.md)和[评审清单](engine/review.md)仅供阅读，配置中的 roadmap.independent_engine 不生成任务。未新增批次、恢复入口或落盘依赖。不要先行重编译、改 tmux、重跑原版或同步到在运副本。

[verify26 的登记](../data/review26/verify26.json)锁定原权重与 64 个独立作业。[value26](value26.md) 为 CPU 专批，核对 value26/registration.json 的 plan、plan.json 的 SHA-256 和分层 needs。保留 long23 的 tile02 权重、long23cpu 的 u512.pt、next22/lib、next22/bin、模型和原始 E12。每批在自己的 repo 冻结，运行入口为本批 tools/rf_lanes.py 读取本批 plan.json。检查 session 前缀 rf_，不要通过改计划或重复运行覆盖失败。

**[科学自审](review26.md)是前一轮的收尾。** 负责人已重新授权[联合开发](integration26.md)。保留 handgpu26 → residual26 → e26 → long26 及 CPU 的 tenure26。新增任务按[登记](registry26.md)核对，不靠旧结论自动晋级。

[exchange26](exchange26.md) 的早期 CPU 标注以 after 连接三条链，其他工作等 tenure26 终态。标签未全或父身份校验失败时阻塞相应模型与下游分支。先核对 fit 所依赖的四次未来抽样具有相同首拍、后段不同，再读 paired 和 screen。

[relay26](relay26.md) 等 long26 的签收和空卡。拟合依赖 exchange26。保留原第 448 轮权重和外评。先看两档保护、故障注入、换位首差，再看 64 轮训练和外评。该批从新回合开始。

[handshare26](handshare26.md) 读取 handgpu26 原签收，在 relay26 交卡后执行。短测若分叉或不节时，保留否定与阻塞。六份策略各 1,024 世界，运动奖励和 1 ms 原生裁判固定。

</details>

## 当前接手流程

以[登记表](registry26.md)为清单。各批都有同名目录，程序位于其 repo 下。tmux 的 rf_批名 持有计算，rf_ship_批名 持有发布。先核对下节机器和现场，再从 G 盘主仓部署的交接目录运行以下只读检查。它按签收核查身份、原始成败、否定结果及上传账，不写日志、不重试、不改计划。

~~~sh
cd /root/autodl-tmp/robofidelity-20261217
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --round02
/root/miniconda3/bin/python -B handoff26/tools/rf_eta02.py . --json
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py .
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . dex26 handgpu26 --json
~~~

出现失败时读取批目录内的 logs/任务名.log、state 和 runs。保留退出码、现场和原版本。候选有数值首差应记录为否定，未执行判断则是运行故障。已有签收不重发。engine26 的四次 16 席原始失败须结合 bridge26 的四份 repeat 回执。发布检查还须用 GitHub 独立核对名称、编号、字节和 SHA-256。新发布进程只删除核验完成的中转压缩件。

## 1　认准版本与机器

- 在 G 盘主仓先运行 `git rev-parse --show-toplevel`、`git status -sb`、`git log -1 --oneline`。再查本机 `local/workspace.md`。H 盘旧仓与归档保持原样。联网时 `git fetch origin`，用 `git rev-list --left-right --count HEAD...origin/main` 核对。只有主工作区干净且仅远端领先时才做 `git pull --ff-only`。保留并行改动。离线时记录版本与未核对项，恢复连接再同步。
- GitHub main 保存研究决策、代码和日志。D54 的 `/root/autodl-tmp/robofidelity-20261217` 是本轮任务根目录，下文路径均相对它。根目录 `repo/` 只解释旧作业，不含 Git 历史，`handoff26/` 提供更新后的只读说明。文档同步与程序部署分开，运行依据为各计划锁定的文件和摘要。D57 只用于历史 P08/V3 复核。
- 现场回答“发生了什么”，[计划](plan.md)回答“获准做什么”，[研究约定](../RESEARCH.md)回答“怎样才算成功”。[配置](../config/acceleration.json)中 `current.long23_platforms` 保留原三机型，`current.platforms` 已加 LEAP Hand 的原生接触测试和 PPO，`roadmap` 记录四类开发对象和封存对象。不能据规划增删 `current.registered` 或向运行目录补发任务。若部署副本口径较旧，保留现场，按主仓决定理解研究范围，按登记和回执解释旧成绩。

## 2　旧计划的只读核对，不启动第二份

在 D54 的项目根目录执行以下只读命令。先看实际 tmux 窗口和子进程，再读各份状态表与任务详情。窗口存在不表示正在计算，等候依赖的进程也不等于卡死。

~~~sh
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command} #{pane_dead}'
ps -eo pid,ppid,stat,etime,comm
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
sha256sum long23/plan.json long23cpu/cpu.json scale23/plan.json
cat long23/status.md long23cpu/status.md scale23/status.md
cat long23/upload/status.json

~~~

| 计划文件 | 本轮登记 SHA-256 |
|---|---|
| `long23/plan.json` | `6799d9f5b342d03b86b3fd1d20bd6ef77258ea6a68c02ce7716de3a16b98c808` |
| `long23cpu/cpu.json` | `21fae203b088598f6bc8e88b22d8a7b7a2b2ab26396035eb76b7f32fe7803ed6` |
| `scale23/plan.json` | `25af74c5fac0583472a1db3adcc95f7b327fc4efa520c305fac4cc78242158f2` |

## 3　原长训怎样接续过，现仅查证据

- [long23](long23.md) 的 rf23_long 会话负责 22 个训练组和 528 批 E12。查看 long23/state、receipts、logs/owner.txt。训练进度在 train/组名/p0/live.json，三进程布局还要核对 p1、p2。逐进程控制台在 train/组名/p编号.log。外评的原始行、评分及签收分别在 eval 和 receipts。只有训练完成才放行该组的 8 个时点 × 3 批裁判。每份按身份判断相邻两次通过。
- rf23_other 负责 long23cpu 的 G1 与 Franka。终态后正常退出。核对 cpu.json、lanes-complete.json、results 和 report.json。rf23_report 负责两批的 CPU 汇总，读取 long23/audit、scores、block1.json、block2.json 和 report.json。combined 严格指实际训练后再评估的墙钟，不能当作提前离席。区分首差、合格、完成、发布。
- rf23_scale 单独持有 scale23。等待 long23/lanes-complete.json 中的 plan 匹配并且卡空闲，36 个 GPU 微测。negative 是不满足数值条件，不能计速度成绩。rf23_ship 独立读 [GitHub 发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-long23-20261223)，核对 long23/upload 下的 verified.json、status.json 和 index.json。发布与训练重叠。永久错误、缺件和身份变化需分开处理。
- 所有任务都按回执推进，不设日历截止。先核对任务计划与源文件摘要、进程启动时钟和现有输出，避免双发。每项一次自动尝试，失败保留目录和退出码，依赖失败时阻塞相关验收，其他任务可继续。旧 V3 保存点不能恢复完整仿真状态。完整长训失效时不要在原目录盲目重跑或拼接两段计时。必要时在新目录按原身份重新登记失败组，原件保留。
- next22、cross22、route22 的历史交接及发布见[隔夜复盘](overnight23.md)。保留 next22/bin/py40、py42、原 Go2 资源、route22/inputs 和 next22/a 的求解输入。不要清理任何运行、恢复或裁判依赖。旧六个队列保持暂停。历史操作步骤见[交接快照](https://github.com/kaiwen123-yang/RoboFidelity/blob/6a0ee437cbadca647add484f79b4d50fbe618a2f/docs/handoff.md)。

## 4　原批收尾与后续开发的分界

先按原计划核对每组训练、全部裁判、CPU 结果和隔离 Warp 回执，再核对发布账本与 GitHub 文件的标识、长度和摘要。分别记录复现、质量、节时和上传状态。报告当前能否选择 B2、是否实际运行完整 B3。无直接证据须填 NA。原登记已结项，维持原状态。新批通过终态指纹和空卡条件接手。

本轮交接材料须带上以下信息。每批单独建立身份和输出目录，保留旧失败与复算输入。

| 接手问题 | 查验材料和决定 |
|---|---|
| 这批能否用来调参 | [分阶段名单](validation.md)、已使用的机型和 GPU、校准记录、冻结提交与场景摘要。四类开发任务包括 LEAP Hand。ANYmal C、H1、UR5e、Allegro Hand 和至少一种 H100 或 A100 架构须在冻结后才揭示 |
| 租机是否已经有用 | 查设备授权、同卡 D54 参照、跨架构构建、短测输入、显存峰值试探、独立外评及发布读回方案。4090 早测，5090 待候选稳定。[小时数与复算口径](../logs/daily/2026-12-24.md)只供预算 |
| 如何隔离原批 | 现有 scale23 的 `sm_120`、库摘要、上游指纹和路径绑定 D54。新设备另建环境和构建产物，禁止借用原签收、伪造空卡或修改原依赖。记录完整卡名、计算能力、显存、驱动、功耗限制、CPU 配额、编译器、库版本和数值选项 |
| 怎样决定加速成立 | 卡内同算法查身份、名单、轨迹、保存与恢复。跨卡留首差、分任务验物理和行为。训练、校准、裁判及各类开销按实际墙钟计，上传另记。分开共同负载、每卡容量、直接迁移与有限校准。每卡分别报告 B3 对 B1 增量和对 B2 的 15% 门槛 |
| 结果怎样交给下一人 | 记录任务版本、冻结与调参边界、用时分项、失败位置、退回路径、独立合格数、发布件和读回摘要。标明最后一次查证时间、仍缺什么、谁获准继续。租机估算不得转成自动停机或训练截止时间 |

### 等现有规划全部完成后再交接 NCS 版

先按原路线收尾和交付，不由 D54 回执自动转入 [NCS 后续研究](ncs/README.md)。原版全部完成后留存最终冻结提交、各任务原判定和失败、资源与调参记录、已揭示的留出对象及复算入口。负责人明确恢复 NCS 版后再按[新旧证据分工](ncs/validation.md)逐阶段单独登记。当前不为此更换运行副本、预占显卡或预跑留出对象。

## 离线开发与数据索引

| 要做的事 | 所需材料 | 校验方式 |
|---|---|---|
| 改代码、查历史、跑单元测试 | 独立 Git 仓库及 Python 3.12 或 3.13 | `python -B tools/check.py` |
| 核对既有达标时间 | Git 中的 26 组历史回执 | `python -B tools/rf_accel_time.py data/accel20/observed.json` |
| 复算策略和学习信号 | [基础包清单](../data/bundles.json)对应的 `assets/go2`、`assets/panels` 和 [CPU 环境](reproduce.md) | `python -B tools/assets.py`、`python -B tools/replay.py` |
| 核对旧的 CPU 容差试验 | `data/rf_tolerance/` 下与同名 JSON 配对的 `coupled.npz`、`peak.npz` | `python -B tools/rf_tolerance_summary.py --raw-dir data/rf_tolerance` |
| 复算换席和续训结果 | [gain](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-gain-20261218) 的 `gain-evaluation.zip`、`gain-closed.zip`，以及 [quality](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-quality-20261218) 的 `training.zip`、`late.zip`、`measures.zip` | 放入 `local/` 下对应发布标签目录，运行 `python -B tools/rf_gain_gate20.py replay` |
| 核对 8013 两套权重 | [交叉评测](../data/restart_cross/README.md)的本地输入副本及 `local/restart/{fixed,stock}.pt` | 两份权重都在时 `python -B tools/restart_weights.py` 仅校验缓存 |

Git 保存代码、计划、结果摘要和来源索引。模型、原始数组、压缩包及本机配置单独管理。重新克隆时按需从已核验的本地副本或对应发布件恢复，不能假定所有原始数据都已上传。

## 模拟只带项目盘

在 WSL 普通用户下，从独立仓库根目录运行 `bash tools/check_offline_wsl.sh`。脚本需要支持用户命名空间的 WSL 和可用的 Python 3.12 或 3.13。它在子进程内用空目录遮住其他盘符挂载点，隔离网络并核对 Git 对象、历史接续逻辑及存档。进程退出即恢复原视图，宿主机挂载和网络不变。

设置 `RF_CPU_PYTHON` 为已安装依赖的解释器绝对路径后，脚本同时检查上表的本地输入和 CPU 复算。分开安装的库目录通过 `RF_CPU_PATH` 指定。本机路径和运行命令保存在未跟踪的 `local/workspace.md`。隔离检查不启动远程训练，也不验证另一台电脑的驱动和登录环境。

## 12 月 27 日历史路径

[完全重复项的逐件映射](../data/review27/duplicates.json)中，files 的键为 D54 项目根下原路径，值依次是保留路径、长度和 SHA-256。三个批次均保留原公开压缩包、元数据、回执及同一内容的一份本机文件。若历史工具要求原布局，在独立复算目录使用保留件并重验长度和摘要，不改旧部署，不用符号链接冒充原始签收。

[历史增量发布和按路径恢复](storage27.md)说明保留的单件内容、两个清理清单与五份补发包。通过[单文件工具](../tools/rf_restore27.py)核对 SHA-256 后使用。
