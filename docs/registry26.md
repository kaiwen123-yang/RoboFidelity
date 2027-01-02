# D54 原版研发登记与证据入口

[1 月 2 日开发](online02.md) · [七阶段复查](review02.md) · [新增发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev02-20270102)

有效名单以 [1 月 2 日交接](round02.md) 与配置的 execution_20270102 为准。因终态总表缺少导入，97、99–104 在任何节点开始前撤下。原编号、指纹和[新旧对应](../data/review02/superseded.json)保留。

[提前保护与分档容差](guard30.md) · [30 日发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev30-20261230) · [执行边界](plan.md) · [现场及故障恢复](handoff.md) · [每日进展](../logs/daily/README.md) · [新论文](literature27.md) · [27 日发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev27-20261227) · [26 日发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev26-20261226) · [前身和建仓后历史](history/origins26.md)

[12 月 28 日按登记核对的结果](review28.md) · [签收与发布件对应表](../data/review28/sources.json)　本次只追加复算证据，未改变登记、指纹或依赖。[dense27 的独立终态](dense27.md)另列。后续 28 日新增登记见表尾。

[本轮取舍](decision27.md) · [两序复算](overnight27.md) · [自动交付表](outcome27.md) · [末段补测结项](joint64.md) · [手部两组结项](hand-results27.md) · [分配与求解结果](core27.md) · [名额估值纠错](margins27.md) · [跨机型从头实测](cross-results27.md) · [补发与按路径恢复](storage27.md)

每行是一份独立冻结计划，任务数包含校验、拟合、运行和比较，不能当作独立训练数。第一列链接到协议，最后一列为完整登记，内含来源提交、计划 SHA-256 和每项输入。动态计数只在带日期日志和机器现场更新。GPU 在上游签收的计划指纹匹配且空闲后接手。CPU 另看本批作业的依赖和每批并行上限。

| 顺序与计划 | 问题 | 作业数 | 直接前置与用途 | 冻结代码 | 计划 SHA-256 前缀 |
|---|---|---:|---|---|---|
| 01 [verify26](restart26.md) | 合并外评、告警开销、原控制反例 | 64 | scale23 · 原权重与面板 | 39a64b4 | [a2db92d6cccc](../data/review26/verify26.json) |
| 02 [value26](value26.md) | 早中晚精算价值能否提前预测 | 150 | long23 权重 · CPU 拟合后检验 | d56b62d | [bcc7b2f74a44](../data/review26/value26.json) |
| 03 [engine26](engine26.md) | 双流、首差、图执行与换宽恢复 | 77 | verify26 · 原失败保留 | 90cfd0b | [4049f1d94ef6](../data/review26/engine26.json) |
| 04 [platform26](platform26.md) | 反馈和残差、手部接触边界 | 82 | 原生 CPU · G1、Franka 及 LEAP Hand | 5738e0b | [cdcc480314ba](../data/review26/platform26.json) |
| 05 [opportunity26](opportunity26.md) | 事后机会、事前选择与后续行为 | 40 | value26 · 真实闭环分支 | a20cfac | [4070d8fbba0d](../data/review26/opportunity26.json) |
| 06 [bridge26](bridge26.md) | 16 席补测、CUDA 保护、PPO 接入 | 45 | engine26 与 value26 · 每档单独准入 | 9809428 | [d79ff7fef2a8](../data/review26/bridge26.json) |
| 07 [fleet26](fleet26.md) | G1 和 Franka 同卡，分解排序与补位 | 52 | bridge26 交卡，platform26 原生权重 | 8a164c0 | [260d06a45d33](../data/review26/fleet26.json) |
| 08 [dex26](dex26.md) | 持物、绕轴旋转、三维重定向 | 51 | platform26 · 48 份 CPU PPO 与三组固定控制 | cd787c2 | [fc1134616900](../data/review26/dex26.json) |
| 09 [pulse26](pulse26.md) | 同父单动作干预 | 44 | dex26 交 CPU，原 Go2 权重 | 979d5af | [c0b8e98d4c36](../data/review26/pulse26.json) |
| 10 [handgpu26](handgpu26.md) | LEAP Hand 的 1,024 世界并行训练 | 42 | fleet26 交卡 · 两个物理检查、20 份训练与各自独立裁判 | d9e2b3d | [c17e130118c1](../data/review26/handgpu26.json) |
| 11 [residual26](residual26.md) | 辨别迭代触顶与残差 | 35 | handgpu26 交卡 · 两档回退与条件重算 | 7f26769 | [866457180df4](../data/review26/residual26.json) |
| 12 [mechanism26](mechanism26.md) | 固定与可变名额的学习输入分解 | 48 | pulse26 交 CPU · 三类输入全组合 | 6ee16ae | [89de1c87eb8f](../data/review26/mechanism26.json) |
| 13 [e26](e26.md) | 同输入评测的并行计分与图回放 | 7 | residual26 交卡 · 原判据与全量面板 | 65ba65f | [a110133161da](../data/review26/e26.json) |
| 14 [long26](long26.md) | 固定八席图跑满两组 512 轮与八次独立 E12 | 40 | e26 交卡 · 0.2 与 0.4 ms | 65f7dae | [c0a9dc4e498a](../data/review26/long26.json) |
| 15 [tenure26](tenure26.md) | 精算名单持续多久才对学习有用 | 198 | mechanism26 后 CPU · 等额随机、运动、周期、目标误差 | d001f79 | [592dc452ca89](../data/review26/tenure26.json) |
| 16 [exchange26](exchange26.md) | 固定整段私有名额，按随机小批次和后续噪声比较分数差 | 342 | CPU · 早期三条链，余项在 tenure26 后 | 877dc4b | [71fc94e9d8f7](../data/review26/exchange26.json) |
| 17 [relay26](relay26.md) | 逐世界分配、受保护 CUDA 与补位后恢复的 64 轮共同检验 | 74 | long26 交卡，预测器来自 exchange26 | ef117fd | [d01fa2e85417](../data/review26/relay26.json) |
| 18 [handshare26](handshare26.md) | 灵巧手六份策略并行和四槽补位，512 轮两组反序 | 30 | relay26 交卡，handgpu26 给出原生资格 | 52822e2 | [e5158921af9a](../data/review26/handshare26.json) |
| 19 [resume27](decision27.md) | 原轨迹重判，补齐 Go2 末段联合试验 | 40 | handshare26 交卡 · relay26 原始记录 | 109983c | [bb5a03a9b312](../data/review27/resume27.json) |
| 20 [history27](history27.md) | [连续历史、分配和跨轮行为](history27.md) | 1083 | 独立 CPU · long23 父策略和 exchange26 旧拟合 | 024c1f6 | [8a27e37ea8bf](../data/review27/history27.json) |
| 21 [palm27](palm27.md) | [灵巧手 2 ms 和同容量对照](palm27.md) | 59 | resume27 交卡 · 接收 handgpu26 与 handshare26 | a50cc39 | [df63a0edb4aa](../data/review27/palm27.json) |
| 22 [route27](router27.md) | [精粗请求双容量重算](router27.md) | 21 | palm27 交卡 · 旧能量和 192 步行状态 | acc22eb | [3b7f9a5b7571](../data/review27/route27.json) |
| 23 [anchor27](anchor27.md) | [V3 同名单 B1](anchor27.md) | 10 | route27 交卡 · 三进程各八份 | a38edba | [2c5dad90ad98](../data/review27/anchor27.json) |
| 24 [budget27](budget27.md) | [私有分配的真实增量费用与合批](budget27.md) | 27 | anchor27 交卡 · 依赖 route27 和 history27 | 06e3e92 | [f2a1b71b382b](../data/review27/budget27.json) |
| 25 [full27](full27.md) | [三模块联合与周期长训](full27.md) | 24 | budget27 交卡 · 依据各自短训条件 | a39c783 | [02e1c7d986cd](../data/review27/full27.json) |
| 26 [single27](anchor27.md) | [24 份完整独立 B0](anchor27.md) | 10 | full27 交卡 · 独立训练四进程、共六波 | a1ed125 | [ceb20997541c](../data/review27/single27.json) |
| 27 [readout27](readout27.md) | [同轨足力与后续学习](readout27.md) | 604 | 原生 CPU · 主试验等 history27 | 2a37206 | [a374b0f0ad26](../data/review27/readout27.json) |
| 28 [grip27](grip27.md) | [手部风险与实际增算收益](grip27.md) | 536 | 原生 CPU · 主试验等 readout27 交接 | 46a0a4f | [c27ba25ebe03](../data/review27/grip27.json) |
| 29 [outcome27](outcome27.md) | [逐批复核与最终表](outcome27.md) | 10 | 只读上游回执 · 逐批终态 · CPU | 18e7089 | [24406d83fd27](../data/review27/outcome27.json) |
| 30 [prefix27](prefix27.md) | [独立裁判的公共前缀](prefix27.md) | 8 | single27 交卡 · 24 个原策略，两序三种布局 | c1b858e | [c8d7c53cede3](../data/review27/prefix27.json) |
| 31 [twin27](twin27.md) | [两个来源的同拍分档](twin27.md) | 19 | prefix27 交卡 · 原请求，三种批宽，双序 | f7331e0 | [b68ea08ac403](../data/review27/twin27.json) |
| 32 [transfer27](transfer27.md) | [G1 和 Franka 各 12 份起点的 512 轮分配](transfer27.md) | 309 | history27 签收后 · CPU 独立四路 | c95a963 | [1b32babeb343](../data/review27/transfer27.json) |
| 33 [horizon27](horizon27.md) | [同一状态八条后续与真实更新](horizon27.md) | 27 | transfer27 交接 · 原生 CPU 四路 | 1b12130 | [f5030d5bf477](../data/review27/horizon27.json) |
| 34 [dense27](dense27.md) | [原 V3 单进程 24 份同裁判复测](dense27.md) | 11 | twin27 交卡 · 独立比较强固定布局 | b496da9 | [2cd4580aafcf](../data/review27/dense27.json) |
| 35 [cadence27](cadence27.md) | [固定每个世界的名额，比较选择精算时刻](cadence27.md) | 628 | grip27 后 CPU 十二路 · 复用 history27 三组 | 611de5b | [3852ed340eab](../data/review27/cadence27.json) |
| 36 [trigger27](trigger27.md) | [G1 和 Franka 八拍目标与完整从头训练](trigger27.md) | 450 | transfer27 之后 · 两路低优先级 CPU · 另评新增场景 | b651201 | [dc4a1c751690](../data/review27/trigger27.json) |
| 37 [cause28](wave28.md) | CPU 14 路 · 跨栈与同父分配 | 1735 | 按独立计划终态 | 03da112 | [12d9416ed0f2](../data/review28/cause28.json) |
| 38 [multi28](wave28.md) | CPU 6 路 · 灵巧手、G1 与 Franka | 868 | 按独立计划终态 | 03da112 | [d5d1ff870872](../data/review28/multi28.json) |
| 39 [exam28](wave28.md) | dense27 交卡 · 公共分叉评测 | 52 | 按独立计划终态 | 03da112 | [9a84060fe963](../data/review28/exam28.json) |
| 40 [stack28](wave28.md) | 设备换栈与原始 PPO 输入复用 | 31 | exam28 | 7f7ed0d | [03bac522b521](../data/review28/stack28.json) |
| 41 [route28](wave28.md) | 两档物理路线与八组消融 | 64 | stack28 | 7f7ed0d | [652957168c56](../data/review28/route28.json) |
| 42 [layout28](wave28.md) | 定价、补位与固定合批 | 67 | route28 | 7f7ed0d | [099e691a34ba](../data/review28/layout28.json) |
| 43 [recovery28](wave28.md) | 六核换序干预，等 cause28 汇总 | 578 | multi28 | 7f7ed0d | [d41dded1bfa1](../data/review28/recovery28.json) |
| 44 [seatpilot28](seat28.md) | 单路空闲优先级 · 两机型恢复和同名单重复 | 17 | 独立 CPU 先导 | b7c44e8 | [cf876b7dc6da](../data/review28/seatpilot28.json) |
| 45 [seatgo28](seat28.md) | 原 Go2 接续 · 旧配对维度错误，保留 | 1640 | cause28 和 seatpilot28 | b7c44e8 | [f158657b6bb1](../data/review28/seatgo28.json) |
| 46 [seathand28](seat28.md) | 手部旧接续 · 原先导手部配对被挡，保留 | 824 | cause28 和 seatpilot28 | b7c44e8 | [4f21117ceee9](../data/review28/seathand28.json) |
| 47 [seatcheck28](seat28.md) | 空闲优先级 · 手部角度明细修复后复核同名单 | 9 | 独立 CPU 先导 | 72a5b03 | [6ced98276a2b](../data/review28/seatcheck28.json) |
| 48 [seatspin28](seat28.md) | 手部旧接续 · 旧配对维度错误，保留 | 824 | cause28 和 seatcheck28，核对旧手部被挡 | 72a5b03 | [64dcd8e1cb22](../data/review28/seatspin28.json) |
| 49 [seatpair28](seat28.md) | 逐拍重读原始名单及两个同名单重复，不重训 | 3 | seatpilot28、seatcheck28 | 86f0b13 | [c3c9604a0e98](../data/review28/seatpair28.json) |
| 50 [seatdog28](seat28.md) | 九路 · Go2 单次换位和持续验证 | 1640 | cause28、seatpair28 | 86f0b13 | [d3fa0cbdd8d6](../data/review28/seatdog28.json) |
| 51 [seatleap28](seat28.md) | 五路 · 手部单次换位和持续验证 | 824 | cause28、seatpair28 | 86f0b13 | [f047e34145a3](../data/review28/seatleap28.json) |
| 52 [drift29](restore29.md) | 三份原报告重建、4.0 两类顺序开关与 4.2 | 40 | layout28 | 02816d7 | [ec722a8d1a64](../data/review29/drift29.json) |
| 53 [substep29](restore29.md) | 第一拍 100 子步，区分约束组装与求解阶段 | 28 | drift29 | e807748 | [3f7803b41da2](../data/review29/substep29.json) |
| 54 [rescue29](restore29.md) | 原价目复现、末段补算、随机保留和严容差 | 70 | substep29 | d2657ef | [5e70975d4b74](../data/review29/rescue29.json) |
| 55 [timing29](restore29.md) | 同名额总量，前、中、末段与分散投放 | 54 | rescue29 | d2657ef | [9259bfde1a28](../data/review29/timing29.json) |
| 56 [rank29](restore29.md) | 固定 128，物理规则、十六换位及反向对照 | 80 | timing29 | d2657ef | [56f29001466a](../data/review29/rank29.json) |
| 57 [finger29](restore29.md) | 手部 128 名额，有支撑的慢转和快转换位 | 364 | seatleap28 | 081e417 | [d625a4bd5c83](../data/review29/finger29.json) |
| 58 [origin29](restore29.md) | 在短试验边界插入原 V3 三项数值开关的全因子比较 | 25 | substep29 | c17fd02 | [c050b6ebfaf3](../data/review29/origin29.json) |
| 59 [detail29](restore29.md) | 原探针路径修复，原 V3 三个开关八组合重测 | 25 | substep29 与 origin29 原失败 | a3280fd | [3668cc527d98](../data/review29/detail29.json) |
| 60 [confirm29](restore29.md) | 4.0 原底层标志和定序组合的同学习器长训 | 72 | rank29 | 9712dde | [319e52981f36](../data/review29/confirm29.json) |
| 61 [watch29](alert29.md) | 两种基准记录训练信号、分折拟合预警和干预收益 | 32 | confirm29 | fc7a750 | [d983103caf9c](../data/review29/watch29.json) |
| 62 [pulse29](alert29.md) | 每份只增加一次 64 轮，七种等额时机 | 100 | watch29 | fc7a750 | [29c505881004](../data/review29/pulse29.json) |
| 63 [replay29](alert29.md) | 4.0 通过者独立重训 512 轮及八次外评 | 47 | pulse29 | fc7a750 | [1a755274f105](../data/review29/replay29.json) |
| 64 [triage29](alert29.md) | 末段加算的七种条件选择和同前缀核验 | 100 | replay29 | fc7a750 | [2f1b27c6c3c8](../data/review29/triage29.json) |
| 65 [protect29](alert29.md) | 动态价目下六种有限时长保护 | 86 | triage29 | fc7a750 | [c102ac64c468](../data/review29/protect29.json) |
| 66 [turnalarm29](alert29.md) | 灵巧手前缀预警、慢转与快转换位 | 630 | finger29 | fc7a750 | [0e949fb9d5e0](../data/review29/turnalarm29.json) |
| 67 [scan30](guard30.md) | 旧长训回执复算、末段上限与分折预警 | 3 | watch29 | 3a95516 | [6b84e14e58b4](../data/review30/scan30.json) |
| 68 [anchor30](guard30.md) | 固定 128 的选点复现、末段全算和早算 | 87 | protect29 | 3a95516 | [9bea76007f5d](../data/review30/anchor30.json) |
| 69 [window30](guard30.md) | 等工作量比较预警、突变、固定和随机时点 | 114 | anchor30 | 3a95516 | [53d7472efcf0](../data/review30/window30.json) |
| 70 [guard30](guard30.md) | 逐策略挑选末段保护，复核完整分支 | 100 | window30 | 3a95516 | [e344db29286e](../data/review30/guard30.json) |
| 71 [tier30](guard30.md) | 精算和粗算分档容差主效应 | 72 | guard30 | 3a95516 | [d6fd7136bc01](../data/review30/tier30.json) |
| 72 [joint30](guard30.md) | 提前干预后重新判断末段是否增算 | 86 | tier30 | 3a95516 | [b60ef659b948](../data/review30/joint30.json) |
| 73 [grade30](guard30.md) | 混合容差与原动态定价的分档对照 | 72 | joint30 | 3a95516 | [1a5d4bc2e68d](../data/review30/grade30.json) |
| 74 [bridge30](guard30.md) | 4.0 独立长训通过后的混合求解 | 44 | grade30 | 3a95516 | [2fa3de648d40](../data/review30/bridge30.json) |
| 75 [hand30](guard30.md) | 灵巧手保留 128 个名额，按预警换位 | 462 | turnalarm29 | 3a95516 | [e43b2f0973d3](../data/review30/hand30.json) |
| 76 [isolate02](online02.md) | 同请求同回退掩码逐拍复算 4.2 和 4.0 | 8 | bridge30 | 5c9d516 | [60655e7cbc0c](../data/review02/isolate02.json) |
| 77 [lean02](online02.md) | 取消定价，直接 24、固定两波和动态 16 完整同轨检查 | 41 | isolate02 | 5c9d516 | [66292648a797](../data/review02/lean02.json) |
| 78 [roster02](online02.md) | 新开发名单从头 V3 直接 24 份与八次 E12 | 10 | lean02 | 5c9d516 | [bbe8f79b13fd](../data/review02/roster02.json) |
| 79 [cross02](online02.md) | G1 和 Franka 各两组新身份，分层随机观测及固定对照 | 489 | trigger27 | 389e023 | [6257538d7618](../data/review02/cross02.json) |
| 80 [dog02](online02.md) | Go2 两起点固定 128，随机观测与有符号方向，独立原生判分 | 821 | seatdog28 | c197e70 | [da246e181c02](../data/review02/dog02.json) |
| 81 [hand02](online02.md) | LEAP Hand 两年龄固定 128，验证掉落、转角和握持 | 413 | hand30 | c197e70 | [b4f719642ece](../data/review02/hand02.json) |
| 82 [arena02](online02.md) | 新区组逐世界随机观测，32 拍五种方案 | 67 | roster02 | 987964a | [d72eeb094da0](../data/review02/arena02.json) |
| 83 [shared02](online02.md) | 新区组原 V3 三进程各八份 B1 | 10 | arena02 | 987964a | [c33de429ff32](../data/review02/shared02.json) |
| 84 [tempo02](online02.md) | 同一新区组每 8 拍重选，五种方案 | 67 | shared02 | 987964a | [00fdbcb98a09](../data/review02/tempo02.json) |
| 85 [sign02](online02.md) | 反序方向与本档幅度消融 | 28 | tempo02 | 987964a | [eacb981e92dc](../data/review02/sign02.json) |
| 86 [move02](online02.md) | 8 拍选择，固定波次与保存、移出、恢复 | 28 | sign02 | 987964a | [c251da230aa9](../data/review02/move02.json) |
| 87 [compact02](online02.md) | 自研求解保护网格，三种规模核对与两序门控 | 40 | move02 | d128c7a | [ca24b05b5635](../data/review02/compact02.json) |
| 88 [film02](online02.md) | Go2 五组 CPU 同场景回放，原始 E12 判分分列 | 8 | isolate02 | 637b078 | [c2b0be3a43f6](../data/review02/film02.json) |
| 89 [fixed02](online02.md) | 新名单两个全精通用路径、自研全精、全粗和周期 | 67 | compact02 | 5150c7f | [7c59dbf85203](../data/review02/fixed02.json) |
| 90 [single02](online02.md) | 新名单独立 4×1 六波及八次 E12 | 10 | fixed02 | 5150c7f | [00318d2ecee1](../data/review02/single02.json) |
| 91 [shadow02](online02.md) | G1 与 Franka 同动作配对探针、精确条件方差和真实学习 | 295 | cross02 | afd2a66 | [49f19135b39b](../data/review02/shadow02.json) |
| 92 [twin02](online02.md) | 同动作粗算探针，先通过不干扰长训的检查再驱动分配 | 67 | single02 | 190feab | [cea40fe6ec41](../data/review02/twin02.json) |
| 93 [dogpair02](online02.md) | Go2 同状态 1 与 8 拍学习差，独立随机前缀核验 | 580 | dog02 | 7ba2df3 | [066257a354ca](../data/review02/dogpair02.json) |
| 94 [fingerpair02](online02.md) | LEAP 手部配对 1 与 8 拍，单列代理与掉落 | 292 | hand02 | 7ba2df3 | [fd39c0911716](../data/review02/fingerpair02.json) |
| 95 [price02](online02.md) | 等总量，三轮调配与同输入实测价格 | 70 | twin02 | a6b4fbd | [d5c9a029facb](../data/review02/price02.json) |
| 96 [repack02](online02.md) | 实测价格同算法固定波次和动态恢复 | 29 | price02 | a6b4fbd | [f29bb8daa105](../data/review02/repack02.json) |
| 97 [verdict02](online02.md) | **未执行，改用 recount02。** 逐项验收同名单 GPU 证据、费用与质量，不启动训练 | 13 | repack02 | 2bdfec0 | [4bad73287110](../data/review02/verdict02.json) |
| 98 [pipeline02](online02.md) | V3 和混合训练两快照，CPU 判分与 GPU 计算交叠 | 5 | repack02 | b19aeb7 | [b0a467b07c3a](../data/review02/pipeline02.json) |
| 99 [second02](online02.md) | **未执行，改用 bwide02。** 有条件启用的新区组 V3 直接 24 份 | 11 | pipeline02 | d308531 | [2078f11059a2](../data/review02/second02.json) |
| 100 [repeat02](online02.md) | **未执行，改用 bshare02。** 第二开发组 B1 及同轨检查 | 11 | second02 | d308531 | [edf38ca30b04](../data/review02/repeat02.json) |
| 101 [challengers02](online02.md) | **未执行，改用 bbench02。** 首组锁定的固定、简单与同频随机对手 | 42 | repeat02 | d308531 | [c0972330ee02](../data/review02/challengers02.json) |
| 102 [system02](online02.md) | **未执行，改用 btest02。** 同一候选直接、分波和动态恢复 | 42 | challengers02 | d308531 | [cab668bda41a](../data/review02/system02.json) |
| 103 [alone02](online02.md) | **未执行，改用 bsolo02。** 第二开发组实际独立训练 B0 | 11 | system02 | d308531 | [0e5e44939922](../data/review02/alone02.json) |
| 104 [verifyb02](online02.md) | **未执行，改用 beval02。** 第二开发组独立费用与确认表 | 6 | alone02 | d308531 | [c9e359b3788d](../data/review02/verifyb02.json) |
| 105 [recount02](online02.md) | 首组按完整身份复查交付、控制与费用，修正总表读取 | 13 | repack02 | 964f212 | [876b2f9c02d5](../data/review02/recount02.json) |
| 106 [bwide02](online02.md) | 按首组总表准入，第二开发组 V3 直接 24 份 | 11 | pipeline02 | 512746d | [4040df6ce424](../data/review02/bwide02.json) |
| 107 [bshare02](online02.md) | 第二开发组 B1 与同轨检查 | 11 | bwide02 | 512746d | [a70d8432e99c](../data/review02/bshare02.json) |
| 108 [bbench02](online02.md) | 锁定固定、简单及同频随机对手 | 42 | bshare02 | 512746d | [eff89afdaa3f](../data/review02/bbench02.json) |
| 109 [btest02](online02.md) | 同一候选直接、分波和动态恢复 | 42 | bbench02 | 512746d | [57ad5f847834](../data/review02/btest02.json) |
| 110 [bsolo02](online02.md) | 第二开发组实际独立训练 B0 | 11 | btest02 | 512746d | [0bb20e0ccb18](../data/review02/bsolo02.json) |
| 111 [beval02](online02.md) | 第二开发组复查费用与确认，未获准时保留原因 | 6 | bsolo02 | 512746d | [7071b28a239e](../data/review02/beval02.json) |
| 112 [fork02](online02.md) | 第一组交叉动作噪声和置乱，按独立行为检验选档收益 | 81 | cross02 | 0002eb0 | [cbd4483ae0a2](../data/review02/fork02.json) |
| 113 [forkb02](online02.md) | 第二组相同检验，接手配对测量释放的六路 | 81 | shadow02 | 0002eb0 | [6816897b4f93](../data/review02/forkb02.json) |
| 114 [crossfilm02](online02.md) | G1 共同前馈和 Franka 同场景方向反转，原生重算与回放 | 2 | cross02 | 57333a6 | [5f96c9a16246](../data/review02/crossfilm02.json) |
| 115 [support02](online02.md) | 原生 G1 学习与部署静力前馈交叉，第一组 | 74 | fork02 | 69566ec | [d1cc3040b74f](../data/review02/support02.json) |
| 116 [supportb02](online02.md) | 原生 G1 训练与部署的第二组同条件重复 | 74 | forkb02 | 69566ec | [47b37be44a43](../data/review02/supportb02.json) |
| 117 [fleet02](online02.md) | 六任务共享 24 至 144 席，同轨与 12、64 轮两序时间 | 23 | bsolo02 | 5a06f4f | [4cd0d28c22b5](../data/review02/fleet02.json) |
| 118 [fleetlong02](online02.md) | 通过双序节时才做 144 份 512 轮和 48 次完整外评 | 58 | fleet02 | 5a06f4f | [4b4d0c7d81d5](../data/review02/fleetlong02.json) |
| 119 [width02](online02.md) | 高档协作范围与原 128 分工，固定输入与两序核对 | 21 | fleetlong02 | ff17697 | [30bf31f8e435](../data/review02/width02.json) |
| 120 [medium02](online02.md) | 每份 192 名额，四条原规则和完整外评 | 55 | width02 | ff17697 | [dbb08da791c3](../data/review02/medium02.json) |
| 121 [half02](online02.md) | 每份 256 名额，反序训练与完整外评 | 55 | medium02 | ff17697 | [e83e808af80f](../data/review02/half02.json) |
| 122 [trade02](online02.md) | 同一新开发名单三档总量、四种规则与原始时钟 | 4 | half02 | ff17697 | [c76fa9162852](../data/review02/trade02.json) |
| 123 [span02](online02.md) | Franka 等暴露时长、选档顺序和付费学习反馈 | 268 | supportb02 | d3e318b | [041cab581aaa](../data/review02/span02.json) |

**四种判断分开。** 任务完成要有对应签收。定序、迁移、物理近似和独立控制分别按登记判。上传完成需有资产编号、摘要、远端读回凭据。某项失败后新建补测保留原标识。更正结果不得把旧失败改为成功。

**复算。** [一次性核对工具](../tools/rf_status26.py)对照各批的登记、状态、运行进程、回执和发布账。它不写文件。汇总和复核从[原长训复算](../tools/rf_reconcile26.py)、[分批复算](../tools/rf_results26.py)进入。处理已有主机目录时按原始证据路径读取。检查发布压缩包先核对整体字节和摘要，再核对 members.json，按完整成员名读取各项。没有控制资格不能把通过任务数视为交付量。
