# 从独立建仓前读起 · RoboFidelity 的早期开发和发布件

[原始技术设计](initial-design.txt) · [导入关系](../../data/sources.json) · [P08 逐任务、代码与发布证据](../../data/review26/p08.json) · [D57 现存原件核验](../storage27.md) · [原始记录读取程序](../../tools/rf_legacy26.py) · [本仓提交索引](../../data/review26/git.json) · [本仓逐件发布索引](../../data/review26/releases.json) · [27 日工作起点的完整读回](../storage27.md)

最早的设计已经写明三条线。自写 GPU 接触求解器，按误差对学习的影响决定多算多少，用 CPU 和 GPU 把彼此独立的训练组织到一起。先要解决多份训练是否真的相互独立，再讨论能省多少算力。单纯让控制动作更好，或者多开进程，都不足以完成研究。

## 前身仓库的证据范围

从 [MCP-RL 历史入口](https://github.com/kaiwen123-yang/MCP-RL/tree/7fbcb3a48727e69b28033416f4b096cb395d8304/scripts/p08)回看 scripts/p08 到该版本的 18 次提交。自 d48c9d0b9755 接入前代原生路径，725797e77f21 固定计时和宽度阶梯，b0d509a99f07 区分签发和事件时间。cb4921852235 增加接触候选和配对 PPO。后续补了刚性响应、排名、材料与动力学、回执恢复和速度审查。73c66e43b773 保留原生调度，7c32c1ab0850 加入定序与四份策略实验，3ae68421af29 登记 V3 成套试验，7fbcb3a48727 整理跨布局证据。

检查前身仓当时全部 340 个 Release 的资产名称，以 P8、P08、RoboFidelity 及 V3 速度相关名称定位，逐页取回 11 条发布线。根据各任务原文件夹的 result.json 与签发来源核对 702 份有效结果，包括原控制研究背景。总发布大小 229,415,485,440 字节。691 份还用原队列账本核对结果摘要和发布编号。其余 11 份为 w14 八件、速度 01 和 02、结项一件，按来源、文件名和发布摘要分列。没有重下载这些大包，GitHub 的 tar 摘要和服务器上结果文件的摘要各有对应字段。原项目目录有旧 Git 父对象不完整的现象，用 GitHub 提交路径核对历史。未对 D57 做写操作。

| 原仓 Release | 有效件 | 当时做了什么 | 与本项目的关系 |
|---|---:|---|---|
| [b0d509a99f07](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-b0d509a99f07) | 192 | t 的 48 个计时观察，b3、b6、b9、b12 各 36 个共父状态试验 | 继承同一起点配对的方法。这里小写 b3 与本项目 B3 无关。t-905 无可判决事件 |
| [cb4921852235](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-cb4921852235) | 272 | 48 个接触候选、36 份训练、108 份三工况外评、4/6/8 宽各 24 个探测和 14 宽 8 个探测 | c-905 同样无判决。并发有共卡干扰，分开看训练与计时 |
| [569d3f8ca149](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-569d3f8ca149) | 90 | 提前指定时点的刚性动作干预、重复轨迹和延长观察 | 先测相同运行的偏差，r-72 未过重复检查 |
| [c6c4089bb73d](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-c6c4089bb73d) | 14 | 7 项排序和 7 项全骨干补测 | 分数排序和闭环效果必须分别检验 |
| [759f54b8b45e](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-759f54b8b45e) | 3 | 补证一项、离线重判两项 | 不计成新增训练 |
| [2aaa54f9ab4d](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-2aaa54f9ab4d) | 12 | 匹配动作差分模型及对照 | 用差值与无信号对照，不能记为物理核加速 |
| [ba9bb6b53a8a](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-ba9bb6b53a8a) | 90 | 复算原刚性分支的支撑和制动 | dyn-72 继承原异常，不能与前 90 份相加充当 180 次独立训练 |
| [0a2ca64c33fc](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-0a2ca64c33fc) | 1 | 旧队列结项与发布状态 | 交付索引 |
| [101c92a4f024](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-101c92a4f024) | 1 | 第一次速度检查没有同时通过数值与速度 | 保留原生实现 |
| [5ff77da41988](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-5ff77da41988) | 1 | 第二次输入与优化器检查通过，算术检查失败 | 更新图未启用 |
| [3ae68421af29](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-3ae68421af29) | 26 | 第三次速度门、八席资格、8 组短测、3 组 512 轮、12 个外评与总结 | 工程门通过，未自动切换正式任务。详见[长测](../v3-long.md) |

旧第 942 项的未完成上传 885518479 处于 starter 状态，没有摘要。有效件 885720185 与 D57 的 P08-candidate 签收相符，大小同为 477,009,920 字节。按名称和大小匹配会把异常误当成一次成功。原占位件保留。

## 早期控制结果怎样限制加速主张

在 cb4921852235 中，8011–8016 的四个处理各有六个训练种子，每个模型用 now、lag30、straight 各 320 个停走案例检查。按停止面板中的 exchange_joint 求和，coupled 为 4,545/5,760，peak 为 5,157/5,760，swap 为 1,989/5,760，band 为 437/5,760。其他四个处理来自 7914–7916 的三种子衔接试验。不同奖励、任务和起点各有身份，这些总数不满足连续通过的时间定义。更不能用停走子集的跌倒数代替 1,152 例保护。旧控制结果解释为何要关注重启和换支，不能直接决定换求解器。

后续 V3 比较中，四份独立和四份合批的同工作量时间比为 3.0861，四份独立与 24 份合批的满队列吞吐比为 4.7375，只有四份共同配对。旧 8013 的同权重只外评一次。换评测器和换训练权重的差异分别见[交叉复算](../restart-cross.md)。没有把一份控制器的重复绑定扩大成独立样本。

## 独立建仓后的各批

主仓从 af6157a 到本次开始版本 61478a6 的 148 次提交、1,074 个 Git 树和 2,103 个 blob 已从 Git 读取并重算对象标识。原有 24 个发布共 1,510 件，逐件获取名称、编号、大小和 GitHub SHA-256。D54 14 本账有 1,394 件逐项对应，未纳入这 14 本账的 116 件有单列的 GitHub 记录。具体大小和摘要查[发布索引](../../data/review26/releases.json)。该快照封闭于本轮开发前，本轮[增量发布](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-dev26-20261226)另列。

| 批次 | 目的、反例及当前用途 |
|---|---|
| basis 2 件，go2-17 3 件，8015 1 件，temporal 1 件 | 复现输入、训练来源、首差、接触读出和时序。8015 单案例的失稳对输出规则敏感。时序节省需与控制后果分别判断 |
| six 6 件，stages 27 件，worlds 10 件，gain 8 件，quality 28 件 | 全精、低档、定额、分阶段，沿单世界信号追到真实 PPO、换席与续训。单项有益联合有害的反例阻止简单相加。见[分阶段](../stage-complete.md)、[选择](../gain-results.md)与[续训](../quality-branches.md) |
| behavior 361 件，go2-20 29 件，go2-balance 238 件 | 大量筛选、末评、分支与视频。早期零分不能提前否决全部策略。[两部视频](../acceleration-audit22.md)中第一部同权重改采样，第二部换训练所得策略，证据类型不同 |
| speed 38 件，joint 45 件，accel 31 件 | 微测与公共时钟、私有名单、实际达标时间。以相同合格人数看墙钟，保留混合方案的开销 |
| fuse 47 件，cost 74 件，impact 43 件，blend 34 件，study 9 件 | 线搜索、实际组批代价、状态和预算恢复、同父替换与跨置乱反转。旧暂停批以实际回执为界。见[88 组完整训练复算](../acceleration-audit22.md)及[干预](../study22.md) |
| next22 132 件，cross 35 件，route 77 件 | [短程验收](../overnight23.md)覆盖更新偏差、固定步长、形状首差、混合求解和跨机型短测。816/960 门槛下早期没有连续合格者。12 轮吞吐不可当作 512 轮质量成绩 |
| long23 231 件 | [完整验收](../restart26.md)覆盖两序同名单实际交付、原 V3 与新栈各自的复现性、跨机型 CPU 和 Warp 规模反转。完整 B3 仍需另测 |

以上均为历史工作。任务编号、恢复入口和允许范围以[当前计划](../plan.md)为准。

## 补证

未在 P08 逐件账核到的 11 件另以[全包读回](../../data/review26/p08-readback.json)核验 tar 和内部唯一 result.json，11/11 与 D57 逐字节摘要相符。原 24 个 RoboFidelity 发布中，其余 116 件的[补充索引](../../data/review26/additional.json)分别保留同字节核验、本仓来源中找到的摘要、另行整件读回的记录。7 件本地复算文件或视频整件核对，86 件有相同来源摘要，23 件 JSON 全件从 GitHub 读回。找到相同摘要的证据级别与重新解压原文件分别处理。
