# D54 RoboFidelity 作业入口

从[主仓研究定位](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/RESEARCH.md)、[执行计划](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/plan.md)、[冻结登记清单](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/registry26.md)和[交接](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/handoff.md)开始。本机 handoff26 目录只提供 G 盘主仓的只读交接快照，版本记录在其 REVISION 文件。根目录 repo 与各批次 repo 分别属于各自的历史或在运作业，不用其中旧计划解释其他批次，也不在运行副本开发。

12 月 27 日恢复原版联合试验的缺项，旧批只读。以[复算和取舍](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/decision27.md)和登记中的新指纹为准。

grip27　同一手部 12 个身份交叉拟合预报，保留 5 ms 原固定训练的共享权重，CPU 主试验等 readout27 交接后开始。原生 1 ms 独立末评不构成 GPU 交付。

readout27　先用两项 CPU 校验原 C 路径，主试验等 history27 终态。三年龄真实足力干预、20 次学习与 72 场景另判，不改变正式裁判。保留 history27 的拟合与回执。

single27　在 full27 终态交卡后实测 B0，每波 4 个独立单策略进程，共六波。与 anchor27 的 24 个原始身份、512 轮、8 个裁判点和交六份指标保持一致。

full27　依赖 budget27 验真与实测，两种长程配置分别准入。保留全部返回和未达标，开销分列。按 physics.json 和逐轮记录解释高低档，不能只读模型头部的高档标志。

budget27　由 anchor27 交卡，先验 history27 的拟合和 route27 实测。用每份策略私有的费用表选 64、128 或 256 个世界。短测核对同轨、补位、费用和强对手，完整长训另登。

anchor27　在 route27 签收并空卡后实测 Go2 原 V3 三进程各八份的 512 轮和全部八批 E12。第二组 24 个原开发身份，交付目标固定为六份。其他分母另登。

route27　在 palm27 交卡后验证双容量派发、容差与独立重放。保留 192 个原生输入、旧能量、448 轮父权重。改变容差必须重新验证物理和质量，不能借用同轨结论。

palm27　在 resume27 交卡后核对 2 ms 灵巧手训练、私有梯度图和同容量补位。固定 1 ms 裁判和每组六份交四份。保留 handshare26 全部评测与手部输入。

history27　CPU 16 槽与卡内作业并行，保留 long23 两组 tile02 父策略、exchange26 旧拟合和 next22/lib。三年龄标定，末段 20 轮独立分支，72 场景只供诊断。

resume27　从 handshare26 的空卡与签收接手。先复核 relay26 已发布的轨迹和父权重，只执行原缺项。旧失败的 seconds 与新比较的 inside_pair_s 分开，原 448 轮后另起回合。

目标是大规模、多种机器人强化学习的同质量加速。先研究逐世界的学习损害和计算分配，再检验自主 CUDA 物理与回退，最后验证私有状态下的 CPU–GPU 动态共享。分开报告相对于独立运行、原 V3 和最快合格固定档的结果。10 倍是探索目标，完整验收仍要比最快合格固定档节时至少 15% 并通过质量和复现要求。保护各类机器人自己的独立裁判。LEAP Hand 包含持物、绕轴旋转与三维重定向训练。

主仓的[第四层自主引擎规划](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/engine/README.md)待单独评审，不是本机的运行计划。没有对应部署、作业或自动接续关系。

[科学自审](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/review26.md)后负责人已另行授权[原版联合开发](https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/integration26.md)。设备保留 handgpu26 → residual26 → e26 → long26，CPU 的 tenure26 单独执行，新增任务查登记清单。

exchange26 是独立的 CPU 计算分配试验。仅三条标注链可与 tenure26 重叠，其他任务等候原计划签收。需保留 long23 的原权重、next22 的库、配置及输入。

relay26　relay26 等 long26 的签收和空卡。拟合依赖 exchange26。保留原第 448 轮权重和外评。先看两档保护、故障注入、换位首差，再看 64 轮训练和外评。该批从新回合开始。

handshare26　handshare26 读 handgpu26 原签收，在 relay26 交卡后执行。短测若分叉或不节时，保留否定与阻塞。六份策略各 1,024 世界，运动奖励和 1 ms 原生裁判固定。

在此目录执行以下只读命令。

~~~sh
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command} #{pane_dead}'
ps -eo pid,ppid,stat,etime,comm
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py .
/root/miniconda3/bin/python -B handoff26/tools/rf_status26.py . --json
~~~

用各自的 plan.json、registration.json、state、receipts 和 upload 对照。rf_批名负责计算，rf_ship_批名负责增量发布。原 16 席错误保留在 engine26，补测查 bridge26 的 repeat 记录。依赖签收推进，无日历截止。程序结束、科学结果通过、质量达标、GitHub 读回四项分开。没有进程也要先查终态，不重发已有签收。六个历史暂停所有者继续暂停。保留冻结程序、训练与复算依赖、失败和恢复材料。仅移除有确切发布凭据且不再需要的重复件。AutoDL 访问 GitHub 使用官方学术加速。
