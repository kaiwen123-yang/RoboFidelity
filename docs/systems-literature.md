# 机器人强化学习中确定性求解、数值预算与并行执行的研究边界

[项目首页](../README.md) · [求解器源码分析](solver.md)

文献与源码核查截止 2026 年 12 月 16 日。以下实验建议用于检验研究假设。文中引用的性能数字均来自所链接的作者或维护者，未在本文中复测。

## 先区分三个问题

假设两个机器人训练任务共享 GPU。训练 A 今天与 B 同批，明天换成接触更密集的 C。即使没有任何物理交互，C 也可能改变 A 的内核分派、归约树、可用的高精度名额或重置顺序。结果可能只是多等几毫秒，也可能改变 A 的换支奖励，进而改变策略。要区分这些情形，需要跟踪三层证据。

| 假设 | 要单独改变的量 | 关键反例 |
|---|---|---|
| H1　低成本确定性 | 固定模型、数值预算与输入，改变归约、内核分派、世界位置和同卡负载 | 关节状态相同，但传给学习器的足力或标签不同。或者主张的快速内核根本没有被调用 |
| H2　按学习风险分配精度 | 固定每份策略的预算和控制时钟，改变哪些窗口精算 | 恢复了原训练器的梯度，却在外部评测器上更慢达标或表现更差 |
| H3　策略私有预算与动态调度 | 固定任务 A 自己的输入和选择规则，只改变伙伴、资源布局或迁移时刻 | A 的精算名额被挤掉，或重排、迁移与同步的成本超过节省的物理时间 |

**重复性**要求同一实现、同一输入和明确数值栈下的运行能重复。**批次不变性**还要求按身份还原后，改变伙伴或批宽也不改变目标结果。**物理准确性**需要独立参照。**学习有效性**最终取决于同一评测器上的策略行为和达标时间。四者不能互相替代。特别是，自适应执行应与自身独立运行比较精确性，与全精度方法比较质量和成本。

### 检索与证据口径

先列 Nature 系和 Science 系，再按 2025 年中科院升级版**大类**列出期刊，随后列会议、近期预印本与软件。依据[2025 年分区规则第 3 项](https://kyc.lsu.edu.cn/2025/0327/c2834a353049/page.htm)，大类一区均为 Top，二区中另有部分为 Top。分区链接指向公开历史记录，需查看标有 2025 年 3 月 20 日的行。年份以正式卷期为准，DOI 所含年份可能更早。期刊分区用于检索归类，论文内容由原文、作者稿或作者项目页支持。

检索围绕并行接触求解、批量小矩阵、可复现浮点归约、任务感知误差、CPU 与 GPU 协同、同卡干扰及弹性训练。英文检索词包括 `batched Cholesky`、`one warp per world`、`deterministic atomics`、`batch invariance`、`solver iterations`、`multi-fidelity policy gradient` 和 `GPU resource control`。检索窗口重点覆盖 2026-11-23 至 12-16，向前追溯必要先例。公开 PR 和 issue 可证明某种设计曾被提出或出现过具体故障，不能代替同行评议或本项目复现。本文不据检索缺口宣称首创。

## 1　Nature 系

**按动态特征只激活必要计算已有先例。** Zhang 与 Xia 的 [DBA，Nature Computational Science 5, 345–354，2025](https://www.nature.com/articles/s43588-025-00780-2) 面向连续介质模型，按局部动态选择需要工作的计算块，利用并行硬件的层次结构减少无效计算。[作者代码](https://github.com/zhangruoyao68/DBA)给出单 GPU、多 GPU 和常规 CPU 对照。它支持按活跃程度分配工作量的思路。连续介质的空间块与具有独立回合、随机流和接触历史的机器人世界不同。对 H3，必须额外验证筛选、搬运和回填后，活跃世界的状态及信号能按原身份恢复。

**低成本训练与精细评测要分开。** Font 等在 [Nature Communications，2025](https://www.nature.com/articles/s41467-025-56408-6) 的流动控制实验中，粗网格训练策略在粗、细网格上分别使分离气泡面积缩小 25.3% 和 9.0%。这给 H2 提供了实验范式。让所有训练结果回到同一外部评测器，检验相对优势是否保留。流体网格的性能数值不能直接预测刚体接触任务。

## 2　Science 系

Choi 等的 [Learning quadrupedal locomotion on deformable terrain，Science Robotics 8，2023](https://doi.org/10.1126/scirobotics.ade2256) 使用计算可承受的颗粒地形模型与自适应控制器，并用真实四足机器人验证软沙运动。工程启示是先保留决定任务成败的物理效应。其模型近似同时涉及地形参数和控制适应。要识别积分步长的影响，第一轮应固定几何、材料参数与策略输入，只改一个数值因素。改变接触模型应另列实验。

## 3　2025 年大类一区 Top

| 期刊与原文 | 已有贡献 | 对本研究的约束 |
|---|---|---|
| [ACM Transactions on Graphics，计算机科学一区 Top](https://www.ablesci.com/journal/detail?id=nr01pV)，Huang 等，[GIPC，2024](https://doi.org/10.1145/3643028) · [作者项目页](https://hku-cg.github.io/publication/gipc-2024/) | 重写增量势接触的屏障能量，利用解析特征结构构造高效稳健的 Hessian 近似，并实现 GPU 求解 | 近似曲率可以改变收敛过程。H1 的固定次序归约应先保持原曲率公式，若改 Hessian 近似则转入 H2，另核解的质量与代价 |
| [IEEE Transactions on Robotics，计算机科学一区 Top](https://www.ablesci.com/journal/detail?id=r7RAYD)，Cutler、Walsh 与 How，[多保真仿真强化学习，2015](https://doi.org/10.1109/TRO.2015.2419431) · [作者稿](https://thomasjwalsh.net/pub/Cutler15TRO.pdf) | 根据能否获得有用信息选择仿真层级 | 使用廉价仿真已有方法基础。新问题在于控制周期内的数值选择、可归因的学习后果和真实硬件成本 |
| 同刊，Le Lidec 等，[接触模型比较，2024](https://doi.org/10.1109/TRO.2024.3434208) · [作者稿](https://arxiv.org/abs/2304.06372) | 分析不同物理接触假设及其求解方法 | 同方程误差、接触定律变化和求解器实现变化需要不同基线，不能只看最终回报 |
| [Aerospace Science and Technology，工程技术一区 Top](https://www.ablesci.com/journal/detail?id=VrAvMp)，Bajrami 等，[深度强化学习中的数值积分误差，2026](https://doi.org/10.1016/j.ast.2026.112209) | 在连续推进动力学中比较 Euler 步长和 RK4，并考察 PPO、SAC、TD3 的收敛及稳定性 | 已有数值积分影响学习的直接先例。机器人接触事件、辅助监督和按世界精算仍须进一步分解 |

## 4　2025 年大类一区

按前述规则，这一层与一区 Top 重合，去重后没有独立的“一区非 Top”组。

## 5　2025 年大类二区 Top

**小型稠密矩阵应看批量与数据驻留位置。** Haidar 等在 [IEEE TPDS 29(5), 973–984，2018](https://doi.org/10.1109/TPDS.2017.2783929) 的[批量 LU 和 Cholesky 研究](https://icl.utk.edu/node/1208)中分析小矩阵的寄存器分块、访存和并发度选择。期刊为[计算机科学二区 Top](https://www.ablesci.com/journal/detail?id=DYQGxD)。在机器人中，矩阵阶数相同也可能有截然不同的接触数与迭代长度。应同时报告每线程寄存器、溢出到局部内存的读写、每个线程块的共享内存、有效并发和求解时间尾部。单个小矩阵分解最快的路径未必能让完整 Newton 迭代最快。

**目标量误差可以指导额外计算。** Fischer 等的 [MORe DWR，Journal of Computational Physics，2024](https://doi.org/10.1016/j.jcp.2024.112863) 使用目标量误差估计驱动降阶模型扩充。期刊为[物理与天体物理二区 Top](https://www.ablesci.com/journal/detail?id=pqbRo5)。此类研究已经说明按目标选择算力的价值。接触切换、终止、批内优势标准化和 Adam 历史使局部修正可能互相抵消，单点残差与策略更新偏移之间需要实际测量。

## 6　2025 年大类二区

- **异构硬件。** Plancher 等，[Accelerating Robot Dynamics Gradients on a CPU, GPU, and FPGA，IEEE RA-L 6(2), 2335–2342，2021](https://doi.org/10.1109/LRA.2021.3057845) · [MIT 作者稿](https://dspace.mit.edu/entities/publication/55cb4ee1-473b-41a7-b9c4-4cdf8b7bbcc4) · [计算机科学二区非 Top](https://www.ablesci.com/journal/detail?id=DbV4kD)。不同并发粒度会改变平台之间的相对优势。论文研究的是刚体动力学关于状态和控制的导数。本项目的 PPO 通过奖励、观察、终止和训练标签受前向物理影响，策略梯度是网络损失对参数的导数。不能把两种吞吐量混用。
- **可复现浮点运算。** Wiesenberger 等，[Feltor，Computer Physics Communications 238, 145–156，2019](https://doi.org/10.1016/j.cpc.2018.12.006) · [作者稿](https://arxiv.org/abs/1807.01971) · [物理与天体物理二区非 Top](https://www.ablesci.com/journal/detail?id=52AAXp)。作者采用长累加器实现正确舍入的点积，同时指出数值可重复与物理行为正确需分别检验。固定归约树提供固定加法次序，通常不承诺正确舍入。少量 CPU 高精度抽检可以用于定位数值问题，完整控制轨迹仍须独立评测。

## 7　相关会议

| 工作 | 直接相关的证据 | 必要对照 |
|---|---|---|
| [Liang 等，CoRL 2018](https://proceedings.mlr.press/v87/liang18a.html) | 机器人仿真批量上 GPU 加速强化学习已有先例 | 全程有用策略决策数和到达任务质量的时间，分别与各自充分优化的独立训练比较 |
| [Sample Factory，ICML 2020](https://proceedings.mlr.press/v119/petrenko20a.html) | 采集、推理和优化可异步组织 | 若允许在旧策略下采样，应记录策略版本和校正方法，不能把目标变化计为同步 PPO 的纯加速 |
| [RL-Scope，MLSys 2021](https://proceedings.mlsys.org/paper_files/paper/2021/hash/676638b91bc90529e09b22e58abb01d6-Abstract.html) | 将底层 CPU、GPU 工作归属到强化学习阶段，并校正剖析扰动 | 同时报告未插桩墙钟和带插桩阶段计时。采样得到的 GPU 忙时不能代表有效求解时间 |
| [FastPBRL，ICML 2022](https://proceedings.mlr.press/v162/flajolet22a.html) | 编译和向量化可在单加速器上执行多策略训练 | 加入等计算预算、无策略交换的学习器向量化基线，分离网络优化和共享仿真的贡献 |
| [AHAC，ICML 2024](https://proceedings.mlr.press/v235/georgiev24a.html) 与 [DiffMJX，ICLR 2026](https://openreview.net/pdf?id=2EGtfFwxx8) | 刚性接触可触发反向时域调整，局部积分误差也可触发自适应时间步 | H2 必须比较简单接触触发和局部误差规则。常规 PPO 研究前向采样误差，可微轨迹优化另列 |

## 8　近期 arXiv 与最直接的竞争方法

### 8.1　重点窗口，2026 年 11 月 23 日至 12 月 16 日

以下日期取首次提交日，实验数字为预印本作者报告。

- **11 月 29 日，[B-IPC，§4.5、§5.4、附录 H](https://arxiv.org/html/2611.39802v1)。** 每个世界独立维护 Newton、PCG、线搜索和物理时钟。确定性版本固定接触次序、归约树、内核变体及浮点编译设置。布料压制任务中，192 个探针跨 64、512、2,048、4,096 世界与单跑的 360 步状态和迭代计数一致。H100、2,048 世界、三次配对的确定性吞吐为默认的 0.571 倍。只做跨宽度物理哈希比对已有强先例。还要比较精度选择、训练更新和重排后的延续状态。
- **12 月 1 日，[RILLE](https://arxiv.org/abs/2612.01146)。** 在轮地接触中结合独立重置、改变伙伴、图回放和 CPU 双精度参考。可逐位重放的早期实现也可能存在大物理误差。高吞吐基线必须满足同一接触有效性要求。
- **12 月 2 日，[DexScale](https://arxiv.org/abs/2612.04162)。** 支持运行中增删仿真实例、替换数据来源及改变学习资源。其弹性联合训练允许数据组成变化。H3 应额外证明完全独立的一份策略在其他策略加入退出后保留原有预算、抽样与更新结果。
- **12 月 9 日，[NablaEngine，§II-C、§II-E、§V](https://arxiv.org/html/2612.14423v1)。** 一个 Warp 处理一个世界，状态驻留共享内存，矩阵分解结果驻留寄存器。用显式舍入控制接触几何回放。作者同时披露，共卡进程可能改变盒与盒接触的顺序。前后向几何回放与独立训练重放属于不同验证对象。应在不改世界数时单独改变共卡进程数，再改变同一进程内的伙伴。
- **12 月 14 日，[接触感知神经降阶动力学，表 3](https://arxiv.org/html/2612.21354v1)。** 同一抓放策略在某学习型仿真器中完成 240/256 个开发案例，回到 MuJoCo 和 Chrono 分别只有 16 和 19 个。这个例子属于代理模型偏差，不能归因于积分步长。它说明外部任务测试可以揭示训练器内测遗漏的问题。

### 8.2　近期窗口之前的强先例

| 预印本 | 关键做法 | H1–H3 需要补出的差异 |
|---|---|---|
| [UniLab，2026-05-28，§3.2](https://arxiv.org/html/2605.30313v3) | CPU 批量物理和 GPU 学习通过缓冲和同步协同。标准 PPO 采用同步周期，APPO 另有异步校正 | 可比较整批 CPU 仿真与 GPU 仿真加低频 CPU 复核。计算传输、策略交接、等待和过期样本。不能预设某种分工总是更快 |
| [Yang 等，2026-09-10](https://arxiv.org/abs/2609.11356) | 分析归约次序、部分和精度、融合乘加及分块形状对 GPU 位模式的影响，研究按算术等价类约束调优 | 内核都能各自重复，也可能相互不等。需钉住分派和编译选项，或对允许的变体逐项验证 |
| [MFPG-PPO，2026-10-01，§4–5、表 6](https://arxiv.org/html/2610.02505v1) | 在固定控制周期下联合调整物理步长、迭代和几何，用控制变量和跨保真相关性分配每轮采样预算 | H2 先固定模型及样本量，隔离单类数值干预。按真实墙钟、外部质量和数据量分开比较，不能把节约高保真样本等同于节时 |
| [Rose，2026-11-02](https://arxiv.org/abs/2611.02705) | 分析执行图的空闲窗口，重叠工作并用 MPS 调整进程 GPU 计算资源 | 对同步训练，结算关键路径、尾部等待与进程干扰。CPU 编排或多流并发本身不构成新方法 |
| [Detent，2026-11-07](https://arxiv.org/abs/2611.10611) | 对语言模型推理和强化学习采样，固定引起批依赖的少数内核选择量并保留快速路径 | 可借鉴其分派审计方法。机器人还有接触集合、热启动、奖励锁存和物理容量共享，不能照搬其速度或保证 |

## 9　软件、实现与维护者记录

### 9.1　Warp 和 CCCL 提供了哪些能力

[NVIDIA Warp 1.20.0 的确定性执行文档](https://github.com/NVIDIA/warp/blob/v1.20.0/docs/user_guide/execution_and_performance/deterministic_execution.rst#L356-L381)区分两类操作。浮点累加在支持的路径上记录各项，按目标和线性线程索引排序，再归约。需要使用原子计数器返回值来预留位置时，使用计数、排序、分段前缀扫描与重放。由此可得三个限制。

1. [确定性写入在内核结束后生效](https://github.com/NVIDIA/warp/blob/v1.20.0/docs/user_guide/execution_and_performance/deterministic_execution.rst#L668-L675)。若 Newton 的下一阶段仍在同一内核中且需要立即读取前一步更新，不能直接依靠自动改写。此时应找出真正竞争写入的目标，比较世界内唯一写者、固定树、分阶段执行等方案。
2. [普通图回放会对固定容量记录缓冲区排序](https://github.com/NVIDIA/warp/blob/v1.20.0/docs/user_guide/execution_and_performance/deterministic_execution.rst#L432-L470)。即使有效接触很少，记录上界也可能决定耗时和峰值显存。异步重放不会像直接执行那样抛出所有溢出异常。必须核对容量、有效记录、告警和输出完整性。不能通过截掉约束获得表面速度。
3. [Warp 本身已给出逐输出唯一写者的确定性方案](https://nvidia.github.io/warp/v1.20/user_guide/execution_and_performance/deterministic_execution.html)。[NVIDIA CCCL 3.1 的 CUB 归约](https://developer.nvidia.com/blog/controlling-floating-point-determinism-in-nvidia-cccl/)已有固定树及跨 GPU 的分桶累加模式。单个受支持的求和算子获得保证，并不自动覆盖接触排序、编译器收缩、网络矩阵乘法与随机数生成。

H3 还有一处容易遗漏的边界。[CUB Top-K 开发文档](https://nvidia.github.io/cccl/unstable/cub/device_topk_requirements.html)把入选集合、并列时的选择和输出排序分开。若两个候选同分，按当前物理槽号打破并列，换槽后就可能换人。应先按策略内部稳定世界 ID 建立逻辑顺序，再按精度放入执行桶。需要测试全同分、阈值两侧只差一个浮点单位和精算配额边界。上述开发文档不代表任意已安装版本都支持同一套接口。

### 9.2　MJWarp 快速路径与原子定序

[4.1.0 版官方说明](https://mujoco.readthedocs.io/en/4.1.0/mjwarp/index.html#determinism)将重复性保证限定在相同 GPU、相同世界数和缓冲区不溢出等条件下。后续开发分支加入 [#2063 的逐世界 Newton 迭代](https://github.com/google-deepmind/mujoco_warp/pull/2063)、[#2118 的片上求解](https://github.com/google-deepmind/mujoco_warp/pull/2118)及 [#2146 的小型稠密椭圆锥支持](https://github.com/google-deepmind/mujoco_warp/pull/2146)。不能使用后来加入的分派逻辑解释 4.1.0 正式版测到的耗时。

以开发提交 [8748ed3 的入口条件](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L9919-L9936) 为例，ATOMICS 会排除该 megakernel，ALL 包含这一位。仅开约束排序不会触发这一条排除条件，但仍须通过[稠密性、自由度、行容量和对齐条件](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L10544-L10587)及[求解入口检查](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L13165-L13175)。这个守卫能证明存在实现限制，不能证明每个模型都会出现数值分歧。实际派发的内核与首差位置必须单独记录。详细条件见[求解器分析](solver.md)。

**尚未合入的优化也构成公开先例。** [#1425](https://github.com/google-deepmind/mujoco_warp/pull/1425) 提过定序增量更新。[#1933](https://github.com/google-deepmind/mujoco_warp/pull/1933) 提过稠密锥 Hessian 逐元素单写者、固定梯度范数、变更行位图和稀疏收集。[#1932](https://github.com/google-deepmind/mujoco_warp/pull/1932)、[#1935](https://github.com/google-deepmind/mujoco_warp/pull/1935) 和 [#1937](https://github.com/google-deepmind/mujoco_warp/pull/1937) 分别涉及执行器与接触、刚体接触力及外力收集等环节。

[#1933 的对照表](https://github.com/google-deepmind/mujoco_warp/pull/1933#issuecomment-6811540477)给出旧基点 60dbbdf5、RTX PRO 6000 Blackwell、8,192 个世界、三次交错运行的中位数。humanoid 主干的 ATOMICS 约为 1.79M 世界步/s，单独加入 #1933 后为 2.55M，一组七项补丁合用达到 9.55M，主干 NONE 为 9.58M。组合结果不能归功于一项补丁，ATOMICS 也不等于 ALL。该试验早于新的片上路径，不含 PPO。[维护者关闭讨论](https://github.com/google-deepmind/mujoco_warp/pull/1933#issuecomment-6827527148)说明当时倾向使用 Warp 的内置能力。提出固定次序或把一项归约改为单写者，单独看均不足以主张新颖性。

### 9.3　图捕获容量与传感器是独立风险

- [MJWarp #2090，2026-12-05](https://github.com/google-deepmind/mujoco_warp/issues/2090) 报告在 RTX 5090、MJWarp 4.1.0、Warp 1.20.0、稀疏 humanoid、njmax=300、ALL 下，512 个世界图回放约 53.4 ms/步，直接执行约 10.7 ms/步。1,024 个世界时排序工作区大小触及 32 位维度限制。[维护者回复](https://github.com/google-deepmind/mujoco_warp/issues/2090#issuecomment-7461449756)及 [Warp #2308](https://github.com/NVIDIA/warp/issues/2308) 讨论了该问题。它不能用于断言稠密 Go2 在同一世界数下也会失败。
- [Newton 1.9.0，2026-12-10 发布](https://github.com/newton-physics/newton/releases/tag/v1.9.0) 的 [SolverMuJoCo 说明](https://newton-physics.github.io/newton/1.9.0/solvers/mujoco.html#determinism)将 RUN_TO_RUN 映射到 MJWarp ALL，并警告记录容量引起的额外成本。[升级 PR 的 L4 测量](https://github.com/newton-physics/newton/pull/5750#discussion_r4763625797)显示不同模型的成本差异很大。排序单项与完整模式来自不同基准程序，不可相减解释单一模块的贡献。
- [Newton 1.9.0 求解器支持表](https://newton-physics.github.io/newton/1.9.0/concepts/determinism.html#solver-support)说明 Steel 用固定的每世界约束行预留次序，代价接近默认；但 BODY_PARENT_F 仍由原子操作汇总接触力矩，未纳入保证。其他刚体求解器也有先写接触私有槽再按刚体有序收集的实现。H1 的终点应包括力、事件和标签，不能在关节状态一致处停止。

## 10　把新颖性判断转成可证伪的对照

| 要辨别的原因 | 最小配对试验 | 何时应收窄主张 |
|---|---|---|
| H1 快速路径退出，还是定序本身耗时 | 同一源码基点、同一输入、同一预算。先记录实际内核，再将便宜模式固定到通用路径，分别与便宜模式的片上路径及完整模式的通用路径比较。在满足容量的前提下单独扫容量和直接执行/图回放 | 若没有确认实际派发或无法锁定同一路径，只能报整组配置的差异。若首差早于 Newton，先处理接触生成或后处理，不能归给 Hessian |
| H2 值得精算的误差能否提前识别 | 完整同状态分叉，统一力读取时刻、指令和动作噪声。按相同成本比较固定中档、随机、接触距离、局部积分误差与学习风险。随后分别续跑，检验实际更新和独立评价结果 | 若只接近原步长，换参照或任务后失效，只可主张逼近特定训练实现。若简单规则持平，保留简单规则 |
| H3 新伙伴是否改变学习结果 | 固定目标策略，分别只改共卡进程、物理槽、伙伴组成、宽度、迁移时刻。比较全卡竞争和每份策略独立选点后再组批。记录选择位图、回填顺序和恢复后首差 | 若静态分组一样快，或预测与重排增加的时间超过物理节省，动态分派收益尚未成立 |

**可争取的共同贡献**是让每个学习器先按自身训练风险和资源配额确定计算需求，再由运行时改变物理执行布局，在不破坏其精度决策与训练前缀的条件下缩短达到同一外部质量门槛的时间。评估应同时报告任务门槛、各阶段成本、未达标比例与额外显存。不同硬件、求解方程、数值预算或计时窗口中的速度比不能相乘，也不能充当本系统的端到端结果。
