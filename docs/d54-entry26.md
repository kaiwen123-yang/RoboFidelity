# D54 RoboFidelity 作业入口

**1 月 2 日晚重新接手**　[本轮交接](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/round02.md) · [研究目标](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/RESEARCH.md) · [七阶段与反例](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/review02.md) · [可重复的分配收益](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/fork02.md) · [预测核对](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/forecast02.md) · [六任务合批](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/fleet02.md) · [三种布局](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/layouts02.md) · [Go2 回放](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/cases02.md) · [G1 和 Franka](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/native-replays02.md) · [登记](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/registry26.md) · [逐日实测](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/logs/daily/README.md) · [存储和恢复](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/storage02.md)。D54 现行原版开发以配置 execution_20270102 和现场指纹为准。先用 rf_status26.py . --round02 看有效计划，用 rf_eta02.py . --json 单次估时。首组看 recount02，第二开发组由 bwide02 根据质量与实际成本决定，最终看 beval02。旧 verdict02 等七个空等待入口已撤下，不重发。无日历截止。跨机型另看 fork02、forkb02 的前八拍真实干预，后续动作和置乱交叉检验。同场景动作看 film02 和 crossfilm02。G1 前馈与学习分开看 support02、supportb02。设备主链结束后按 fleet02 → fleetlong02 验六路同卡，完整训练有条件。

**有效接续。** isolate02 → lean02 → roster02 → arena02 → shared02 → tempo02 → sign02 → move02 → compact02 → fixed02 → single02 → twin02 → price02 → repack02 → pipeline02。第二组获准后按 bwide02 → bshare02 → bbench02 → btest02 → bsolo02 执行。CPU 三条主线 cross02 → shadow02，dog02 → dogpair02，hand02 → fingerpair02。训练、独立判分、整组质量和发布分别核对。

<details>
<summary>早期接续与当时判断，仅查历史证据</summary>

**12 月 30 日接续**　[研究目标](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/RESEARCH.md) · [提前保护与分档容差](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/guard30.md) · [当日复算](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/logs/daily/2026-12-30.md)。GPU 按 protect29 → anchor30 → window30 → guard30 → tier30 → joint30 → grade30 → bridge30 自动接续。scan30 只读旧回执，CPU 按 turnalarm29 → hand30 接手原五路。无日历截止。先核对 anchor30 的同前缀与末段收益上限。4.0 须看 replay29 同配置全程核验。预警、实际收益、整组质量与交付用时分开判断。

**12 月 29 日晚接续**　[研究目标](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/RESEARCH.md) · [训练预警与按需精算](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/alert29.md)。GPU 在原链末端按 confirm29 → watch29 → pulse29 → replay29 → triage29 → protect29 自动接续。CPU 按 finger29 → turnalarm29 接手原五路。无日期截止。预警、加算后的真实收益、同质量时间分开判断。4.0 完整重复只看 replay29 的 check-方法，首轮及 12 轮通过不替代 512 轮第二次独立复跑。

**12 月 29 日 GPU 接续**　[质量恢复与复现](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/restore29.md)。layout28 → drift29 → substep29 → rescue29 → timing29 → rank29 → confirm29。原开关探针 origin29 读路径失败，补测看 detail29。两次均已自动归还显卡。在单独的 runs/repair-原批名/comparison.json 查重建报告，原失败保留。查看各方法 gate 的 stable 及原始差异。原 14 + 6 路和待接手的 9 + 5 路 CPU 不变。seatleap28 完全结束后再由 finger29 接手其五路，不设日历截止。

[4.0 首轮复现证据](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/restore29.md)显示，原约束行排序与椭圆摩擦锥海森项累加顺序同时恢复时，110、111 两组首轮相同。另六组均在第一拍分叉。长期能否复现看 confirm29，整组质量与同质量时间另验。

**12 月 28 日后续执行决定**　负责人已授权现有 D54 上的[六方向原版验证](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/wave28.md)。重点核对换栈与精算的真实学习价值。灵巧手、G1 和 Franka 并行，[原 V3 直接 24 份](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/dense27.md)已交六份，同名单相对独立快 5.795 倍。GPU 已自动交接。实际批次以[登记](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/registry26.md)为准。无日历截止，不调整三项创新、十倍探索与正式质量门。

先查 cause28 的四个年龄报告与 multi28 的分机型配对。CPU 14 路 cause28 与六路 multi28 → recovery28 并行。GPU dense27 → exam28 → stack28 → route28 → layout28。新批读 runs/report/comparison.json 与 upload/verified.json。rf_status26.py --current 含新批，rf_finish28.py 只估原 27 日登记。原批、交付与发布分别判断。

**[跨动作验证](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/actions.md)目前只做规划。** [验收草案](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/action-protocol.md)不改变当前登记或终态依赖。现有队列结束后不自动转入多动作试验。

从[主仓研究定位](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/RESEARCH.md)、[执行计划](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/plan.md)、[冻结登记清单](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/registry26.md)和[交接](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/handoff.md)开始。本机 handoff26 目录只提供 G 盘主仓的只读交接快照，版本记录在其 REVISION 文件。根目录 repo 与各批次 repo 分别属于各自的历史或在运作业，不用其中旧计划解释其他批次，也不在运行副本开发。

**第一项创新 · [固定 128 个名额的学习收益对照](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/seat28.md)。** 负责人已授权原版 Go2 和 LEAP Hand 每拍各精算 128 个世界。先做单换、十六换位与独立随机，再按未参与拟合的身份持续验证。手部为 128/1,024，与旧 256 名额区分。仅限 CPU 开发证据。原七批、显卡顺序、三项创新和同质量十倍目标不变。

**有效接续为 seatpair28 → seatdog28 与 seatleap28。** 先读 seatpilot28 的 Go2 和 seatcheck28 的手部各五条原始回执，再查 seatpair28 的同名单重复及逐拍换位复算。保留原手部角度统计错误和旧配对维度错误。seatgo28、seathand28、seatspin28 按冻结门槛不能进入训练，不重发，不计入样本。两主批等 cause28 终态与本机型复算合格，再分用释放的 9 + 5 路 CPU。显卡和原六路接续不动。现场工具的 `--current` 标明旧批对应的新入口，`--current --json` 保留逐项阻塞明细。先读各自 runs/report/comparison.json、runs/effect-轮次/comparison.json 与 upload/verified.json。只核对先导复现和后续控制，不能给设备交付记信用。

[12 月 28 日复盘](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/review28.md) · [拟议对照](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/design28.md)　联合候选在开发组未过严格率门，先按原版本核对 dense27。复盘没有新作业或部署指令。

[原版新任务](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/decision27.md) · [独立复算](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/outcome27.md) · [历史数据和反序恢复](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/storage27.md)

[逐场景核验与时间上限](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/paired27.md) · [末段联合结果](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/joint64.md) · [交互复算页](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/acceleration27.html) · [人形与机械臂的分层反例](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/basecases27.md) · [手部交四份对照](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/hand-results27.md) · [选点及求解结果](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/core27.md)

[G1 和 Franka 的从头结果](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/cross-results27.md)已签收。当前预测器没有稳定胜过简单对照，两种任务暂不晋级 GPU 动态分配。另核对[逐例时点与回放](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/cross-video27.md)，不能把看见预警算作增算有益。

history27、route27 已签收。[名额估值复核](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/margins27.md)显示第 256 轮大幅高估覆盖。原定价保留作对照。连续历史能量未稳定胜周期，原方案的 10⁻⁷ 和 128 槽先获数值近似开发准入，后续从头比较已交六份，全组严格率未通过。

palm27 两组均同轨，第一组交一份，第二组交四份。动态补位胜过同容量固定方案，整卡最快为固定六份。resume27 已签收。16 槽动态补位相对固定波次，两序训练省 19.16%，首序含一次外评省 10.31%。换位未胜周期。自研与全通用使用同一分配规则，仅第一次更新的完整名单相同。保留旧批失败，末段没有交付信用。公共裁判优化须同样开放给各方。

[各批完成时间与估算方法](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/finish28.md)按北京时间查看。实际终态、交齐和上传分开。估时不控制进程。

**D54 原版设备顺序**　resume27 → palm27 → route27 → anchor27 → budget27 → full27 → single27 → prefix27 → twin27 → dense27。最后三批依次核对公共裁判、同输入分档和原 V3 直接 24 份。各自生成 `runs/report/comparison.json`，另读 `dense27/runs/report/delivery.txt`。旧 relay26 的写入失败与新比较分别记录。Go2 从头按 24 份交 6 份，手部按每组 6 份交 4 份。另起回合的末段结果、固定工作量和从头交齐的时间分开。

**CPU 主顺序**　history27 → readout27 → grip27 → cadence27。另有 history27 → transfer27 → horizon27 的四路分支，与主链后续各自的 12 路并行。核对 G1 和 Franka 的真实学习、Go2 的预报时长及[等额分时训练](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/cadence27.md)。transfer27 后另开两路低优先级 [trigger27](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/trigger27.md)，研究八拍精算的实际学习价值。四批各自汇总在 `runs/report/comparison.json`。budget27 还要等 history27 的拟合和 route27 的实测。outcome27 只读各自终态，产出交付表。暂停六个旧所有者，无日期截止。

跨批等待以终态和计划指纹为准。`--current` 区分自动接续与指纹不符。旧状态页中的“等项目负责人决定”若指向 lanes-complete.json#plan，无需人工签发。

outcome27 的 runs/joined/delivery.txt 和 runs/delivery/delivery.txt 分开给出独立组前后的交付账。保留 handshare26 共享权重和原始 native 结果、long23 及 next22 的原输入、编译物、启动器和暂停约束。复算只读，不唤醒旧进程。

</details>

目标是大规模、多种机器人强化学习的同质量加速。先研究逐世界的学习损害和计算分配，再检验自主 CUDA 物理与回退，最后验证私有状态下的 CPU–GPU 动态共享。分开报告相对于独立运行、原 V3 和最快合格固定档的结果。10 倍是探索目标，完整验收仍要比最快合格固定档节时至少 15% 并通过质量和复现要求。保护各类机器人自己的独立裁判。LEAP Hand 包含持物、绕轴旋转与三维重定向训练。

主仓的[第四层自主引擎规划](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/engine/README.md)待单独评审，不是本机的运行计划。没有对应部署、作业或自动接续关系。

在此目录执行以下只读命令。

~~~sh
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command} #{pane_dead}'
ps -eo pid,ppid,stat,etime,comm
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --round02
/root/miniconda3/bin/python -B handoff26/tools/rf_eta02.py . --json
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --current
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --json
~~~

用各自的 plan.json、registration.json、state、receipts 和 upload 对照。rf_批名负责计算，rf_ship_批名负责增量发布。原 16 席错误保留在 engine26，补测查 bridge26 的 repeat 记录。依赖签收推进，无日历截止。程序结束、科学结果通过、质量达标、GitHub 读回四项分开。没有进程也要先查终态，不重发已有签收。六个历史暂停所有者继续暂停。保留冻结程序、训练与复算依赖、失败和恢复材料。仅移除有确切发布凭据且不再需要的重复件。AutoDL 访问 GitHub 使用官方学术加速。
