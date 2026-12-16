# GPU 接触求解器的确定性与执行代价

[返回 RoboFidelity](../README.md) · [系统文献](systems-literature.md) · [调度设计](scheduler.md) · 源码审查与候选实现设计 · 2026-12-16

**先区分“没有派发”和“数值不稳定”。** 在本次审查的 MuJoCo Warp 主干上，开启确定性原子归约会关闭两种 Newton 大内核。普通大内核的一条路径确有浮点原子加法。小型稠密模型使用的片上内核另有实现，主要累加在单个线程内完成，跨线程求和使用分块归约。两者共用资格判断。仅凭这一判断，无法推断片上内核一定会产生不同结果，也无法推断它已经具备完整确定性。

最先要验证的是一个成本很低的替代解释。保留确定性排序和其余确定性计算，仅让符合条件的小型稠密模型尝试片上执行。如果简单的派发调整已满足要求，就应把它列为强基线，进一步寻找学习质量和任务调度上的收益。

> **证据状态**　本章依据上游固定版本源码、公开测试与历史 V3 实现。文中的 H 是实验候选，尚未在本项目实现或验证。上游报告的基准、历史项目观测与静态推算分开标注。本章不提供新硬件测试成绩。

## 1　版本边界与已有先例

主干分析固定到 [MJWarp `8748ed3e449fb3b8541b706fe42b5a438f8e7902`](https://github.com/google-deepmind/mujoco_warp/commit/8748ed3e449fb3b8541b706fe42b5a438f8e7902)，提交时间 2026-12-16 12:08 UTC。下文对 Warp 原生归约的分析固定到 [Warp v1.20.0](https://github.com/NVIDIA/warp/tree/v1.20.0)。不同版本的代码生成和派发条件需要分别核对。不能把开发分支的性能归到已发布的 4.1.0。

| 版本或合并日期（UTC） | 可核实的变化 | 与本研究的关系 |
|---|---|---|
| 4.0.0 | [标志定义](https://github.com/google-deepmind/mujoco_warp/blob/v4.0.0/mujoco_warp/_src/types.py#L308-L323)已有 ALL，但[接触排序](https://github.com/google-deepmind/mujoco_warp/blob/v4.0.0/mujoco_warp/_src/collision_driver.py#L1154-L1157)和[约束排序](https://github.com/google-deepmind/mujoco_warp/blob/v4.0.0/mujoco_warp/_src/constraint.py#L5092-L5095)仍为空实现。[稠密摩擦锥项](https://github.com/google-deepmind/mujoco_warp/blob/v4.0.0/mujoco_warp/_src/solver.py#L2908-L3015)保留按接触原子累加及确定性选项 | 历史 V3 针对此版本，不能据 4.0.0 的失败判断 4.1.0 |
| 11-11、11-16 | [#1422](https://github.com/google-deepmind/mujoco_warp/pull/1422) 实现接触与约束排序。[#1879](https://github.com/google-deepmind/mujoco_warp/pull/1879) 以接触的加权虚拟行将稠密椭圆锥曲率并入每世界矩阵乘积 | 约束定序和避免旧版独立锥项原子写回已有先例 |
| [4.1.0，12-01](https://pypi.org/project/mujoco-warp/4.1.0/) | [官方确定性说明](https://mujoco.readthedocs.io/en/4.1.0/mjwarp/index.html#determinism)将 GPU 上 ALL 的逐位重复保证限定在同 GPU、同世界数、无接触及约束溢出等条件下，包含图捕获与回放。恢复状态还要处理热启动 | 跨世界数、换伙伴、跨架构与完整训练复现分别验证。文档未覆盖某个场景，不代表该场景实测必然失败 |
| 12-02 | [#2063](https://github.com/google-deepmind/mujoco_warp/pull/2063) 将每世界 Newton 迭代放入一个线程块的循环，允许先按阶段运行，活跃世界减少后交接给普通大内核 | 上游明确讨论模型、GPU 资源、未完成世界数和 Warp 版本对交接及舍入的影响。仅固定随机种子不足以固定执行路径 |
| 12-11 | [#2118](https://github.com/google-deepmind/mujoco_warp/pull/2118) 对小型金字塔锥模型引入片上路径，使用寄存器、共享内存、原生数据搬运与异步复制 | 片上小矩阵求解、每世界独立退出已经实现 |
| 12-14 | [#2146](https://github.com/google-deepmind/mujoco_warp/pull/2146) 将片上路径扩展至稠密、最多 32 个速度自由度的椭圆锥模型。锥中间区用虚拟行，条件允许时复用已有分解 | 与冻结 Go2 的模型类别匹配。实际走哪条路径取决于下文的全部条件 |

### 历史 V3 能证明哪些内容

- [原始首差对照](../results/terrain_memory/p08/acceleration_v3/README.md)中，8181 和 8182 两组 512 世界输入在 4.0.0 默认路径第 1 子步已出现速度差。只固定行序时均推迟到第 88 子步。再固定摩擦锥和求解器梯度归约后，前 100 子步未再观察到速度差。[单独固定锥项的消融](../results/terrain_memory/p08/acceleration_v3/raw-cone.json)也通过相应的 12 动作对照，因此不能推断所有定序措施都必要。
- 在另一台 RTX 5080 Laptop 的 [4.1.0 开关对照](../studies/v3/paired_timing.json)中，4,096 世界、210 子步、每次图推进 10 子步，NONE、CONSTRAINT、两项排序、ALL 的八块计时中位数依次约为 162.68、188.59、190.94、575.43 ms。按块配对的 ALL/CONSTRAINT 中位数约为 3.05。两个开关在 [8015 混合奖励短测](../studies/v3/03_本机对照与复现.md)中的目标训练记录也匹配。**这些测量使用的发行版不含本章讨论的片上路径**，无法把 3.05 倍差距解释为关闭该路径的损失。
- [冻结策略的 CPU 先导](../studies/adaptive/02_先导实验与推导.md)在同一组 5,120 个留出世界时刻上，仅改足力读取及重算方式，位置、速度、观察、动作不变，仍有 121 个换支位和奖励位置不同。比较求解器时必须固定读出语义，另外隔离测量误差。局部梯度差和长期控制退化是两个不同的命题。

### 上游速度数据的正确读法

[#2146 原表](https://github.com/google-deepmind/mujoco_warp/pull/2146)使用 RTX PRO 6000 Blackwell、Warp 1.20.0、8,192 世界，对比主干 `666d4a34` 与该 PR，三轮交错后取最好值。单位为每秒所有世界合计物理步数。

| 上游模型 | 原主干 | PR 分支 | 作者报告增幅 |
|---|---:|---:|---:|
| speculative_newton | 30,520,464 | 39,295,250 | 28.8% |
| aloha_pot | 5,136,939 | 5,586,668 | 8.8% |
| aloha_sdf | 2,167,874 | 2,258,750 | 4.2% |

这些是模型特定的物理步进数据。表中没有 Go2、完整 PPO、ALL 与 H 的直接对比。作者还报告两种反例，在 L40S 上，35 自由度稠密椭圆锥人形的双 warp 方案慢 18%，强制稀疏的 aloha_sdf 慢 6%。因此需要量化寄存器溢出、访存与线程块驻留数，模型适用域本身就是研究结果。

### 不应遗漏的未合并方案

2026 年 11 月的 [#1933](https://github.com/google-deepmind/mujoco_warp/pull/1933) 已试过稠密锥每元素单写、固定梯度归约、稀疏广义力按自由度收集及分组同步。作者给出了 [RTX PRO 6000 的对照与组合栈成绩](https://github.com/google-deepmind/mujoco_warp/pull/1933#issuecomment-6811540477)，并说明列表占用和小批量性能代价。[维护者的取舍](https://github.com/google-deepmind/mujoco_warp/pull/1933#issuecomment-6827527148)是优先采用 Warp 内置确定性原子机制。

同系列还有 [#1932 执行器与稀疏接触](https://github.com/google-deepmind/mujoco_warp/pull/1932)、[#1935 接触力与其他内核](https://github.com/google-deepmind/mujoco_warp/pull/1935)、[#1936 腱与柔性体](https://github.com/google-deepmind/mujoco_warp/pull/1936)、[#1937 外力收集](https://github.com/google-deepmind/mujoco_warp/pull/1937) 和 [#1940 减少排序搬运](https://github.com/google-deepmind/mujoco_warp/pull/1940)。未合并的设计也是先例。比较时要锁定对应父提交和配套改动，不能把整套补丁的效果归到单个内核。

## 2　官方如何决定调用哪个求解器

[选项枚举](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/types.py#L329-L344)中 `NONE=0`、`CONTACTS=1`、`CONSTRAINT=2`、`ATOMICS=4`、`ALL=7`。前两项控制排序，第三项请求确定性原子计算。只有同时理解求解器路径和标志的组合，才能解释计时差。

1. **上层分流。** [`solve`](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L13126-L13158)先处理零自由度、按岛排列的约束和零容量等场景。当前[岛求解的条件](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/island.py#L2333-L2356)会排除稠密模型和任意非零确定性掩码。多树稀疏任务中，仅仅打开排序就可能同时切换求解器。
2. **普通和片上大内核共用的条件。** [`_megakernel_supported`](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L9919-L9936)要求 Newton、受支持的规模与锥类型，排除 DISCRETE 积分器、睡眠、启用的绕轮摩擦约束和包含 ATOMICS 的掩码。稀疏椭圆锥还受增量 Hessian 条件限制。
3. **片上附加条件。** [`_solve` 的首次派发](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L13161-L13176)要求迭代上限非零、无外部 skip、无原始无滑移近端外循环，并通过两组资格判断。[片上判断](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L10544-L10561)要求 CUDA、满足单块因子分解规模限制，椭圆锥还要求稠密、速度自由度不超过 32。稠密 J 的基址与行跨度须按 16 字节对齐，末维步幅为 4 字节，行容量要在预算内。命中后调用 `_solve_onchip` 并直接返回。
4. **片上未命中的后备。** [普通大内核或分阶段执行](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L13288-L13324)仍检查公共条件。符合普通大内核条件的椭圆锥路径可先分阶段迭代，再根据[可驻留容量](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L9867-L9897)接管剩余世界。若 ATOMICS 使公共条件失败，则这两种大内核都不进入，依配置走图条件循环或分阶段循环。

由此可知，0、1、2、3 **不因 ATOMICS 被排除**，仍要检查其余条件。4、5、6、7 均被公共判断排除。ALL 比 CONSTRAINT 慢时，可能同时包含接触池排序、确定性归约缓冲区，以及切换求解器三项代价。需分别控制。

### 对冻结 Go2 计算一遍静态门槛

历史输入为 18 个速度自由度、19 个位置坐标、12 个控制量、66 个几何体、三维椭圆锥、稠密 Newton、Euler 积分、共享仿真每世界 `nconmax=32`、`njmax=160`。原始物理子步 0.2 ms，反馈读出 2 ms，策略每 20 ms 决策一次。原项目 Newton 迭代上限 100、线搜索上限 50、容差 $10^{-8}$。参见[历史输入检查](../scripts/p08/v3_solver_test.py#L44-L77)与[求解器模型限制](../scripts/p08/v3_reduce.py#L121-L138)。

下表按主干 [填充规则](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/io.py#L3074-L3089)、[单块上限](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/types.py#L47)和[片上容量计算](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L10525-L10585)推算。令 $\mathrm{down4}(x)=4\lfloor x/4\rfloor$。

| 数量 | 算式 | 结果 |
|---|---|---:|
| 填充后的速度维度 | $4\lceil18/4\rceil$ | 20 |
| 线程块 | $18\leq32$，每世界一个 warp | 32 线程 |
| 共享存储预算 $B$ | $8192(1+32/32)/2$ | 8,192 字节 |
| 可以保留行值的行数 $R_v$ | $\min(160,\mathrm{down4}(0.5B/44))$ | 92 |
| 固定占用 $C$ | $4((2\times4+1)\times20+4)$ | 736 字节 |
| 可以保留 Jacobian 的行数 $R_J$ | $\mathrm{down4}((B-C-44R_v)/(4\times20))$ | 40 |
| 该模型的行容量门槛 | $4\max(R_J,R_v)$ | 368 |

**静态结论**是 `160 ≤ 368`。若按通常连续布局，J 的行跨度为 80 字节，满足行对齐。实际分配指针、外部选项、图捕获和运行时派发仍未验证。40、92 是每世界片上保存的行数，368 是这个模型代入派发规则得到的容量界。它们与实际活跃行数 `nefc`、全批接触池大小均是不同量。[片上包装函数](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11675-L11746)会为超出片上行值容量的部分准备全局工作区。片上求解不等于全程没有全局读写。

**边界实验**应分两组。第一组固定 `njmax=160`，用可实现的接触状态使 `nefc` 从 40 行以下到以上、从 92 行以下到以上。第二组保持物理状态相同，单独调整容量，对照 256/257 的排序选择与 368/369 的片上资格选择。按数据对象实际容量确认；如果构造器填充或模型无法达到某个行数，就记录真实取值并使用专用测试场景。不得通过截断有效接触来制造加速。

## 3　逐处辨认不确定性来源

| 位置 | 源码依据 | 需要验证的风险 |
|---|---|---|
| 接触与约束行分配 | [刚性接触分配](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/constraint.py#L3615-L3655)使用整数计数器取得连续地址。[约束定序入口](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/constraint.py#L8127-L8136)随后可执行排序 | 原子整数加的最终计数相同，各线程拿到的地址仍可能不同。先验证接触集合和容量，再验证行序。先溢出后排序无法补回缺失接触 |
| 约束内部排序 | [接触与约束比较键](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/sort.py#L145-L237)、[行排名](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/sort.py#L561-L620)、[约束重排](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/sort.py#L1155-L1237) | 对这里的 160 行容量，低于[阈值 256](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/sort.py#L41)，接触池即使未排序，约束阶段也可计算世界内规范位次。因此 CONSTRAINT 单独通过某些场景是合理假设；全局接触顺序和自定义读出仍需另测 |
| 普通大内核的活跃列表 | [`_megakernel_worlds`](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L9899-L9910)按整数原子计数分配剩余世界槽 | 列表顺序可能变化。只要数据按正确世界 ID 访问，单凭列表顺序不同不能断言物理数值不同。另须测依赖全批完成数的路径交接 |
| 普通大内核的浮点累加 | [工厂绑定](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L9978-L9984)和[稠密完整重建分支](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L10192-L10207)调用 [`gradient_full` 对应的函数](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L5388-L5419)，将各自由度的梯度平方原子加到同一世界的标量。另有[稀疏增量 Hessian](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L4864-L4926)的原子写回 | 有实质浮点次序风险。需在具体模型和路径上核实是否调用、是否发生冲突、是否改变收敛判断 |
| 片上内核 | [线程私有 Hessian 和广义力](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11219-L11243)、[虚拟锥行](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11323-L11345)、[列累加和梯度平方和](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11346-L11367)、[线搜索](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11537-L11613)、[输出写回](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11658-L11672) | 在该固定提交的片上专属函数体中未见直接 `wp.atomic_*` 调用。它使用局部累加、共享行缓存和 `tile_reduce`。需检查被调函数、编译产物、访存和同步，不能从静态阅读推出逐位保证 |
| Warp 归约底层 | [v1.20.0 单 warp 路径](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/native/tile_reduce.h#L324-L359)调用[固定偏移 shuffle 归约](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/native/tile_reduce.h#L221-L240) | 满 warp 下的偏移为 16、8、4、2、1。多 warp 路径的[另一个原子加](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/native/tile_reduce.h#L281-L319)统计活跃 warp 数，是整数计数。不能仅按 atomic 指令条数评估数值风险 |
| 执行器与外力 | [执行器转广义力](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/forward.py#L4635-L4664)及[派发](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/forward.py#L4804-L4817)在确定性模式下按速度自由度数设置记录上限 | 核查是否多个执行器写相同自由度、是否有腱耦合或外力汇合。即使一对一执行器没有实际浮点冲突，记录和排序仍可能收费 |
| 传感与训练 | 历史项目的 [`contact_sum`](../scripts/p02x/gpu.py#L62-L69) 通过浮点原子加汇总同足接触，[力历史和换支判据](../scripts/p06/support.py#L17-L48)再形成训练标签 | 引擎开关不自动覆盖训练侧自定义内核。单足只有一个接触点时与多点接触时分别统计；比较世界与足内按规范键分段求和，并保持采样时钟、坐标和力符号一致 |

[官方求解器回归](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver_test.py#L828-L893)在对照分阶段与片上实现时使用数值容差，迭代次数绝对差小于 2，另对靠近零力边界的行状态区别处理。[图捕获交接测试](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver_test.py#L983-L1015)显式关闭片上路径，以核查普通大内核交接。另有[确定性测试](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/determinism_test.py#L434-L489)对 ATOMICS 做重复检查。三者分别有价值，但组合起来仍不能证明本研究候选 H 的片上全链路跨布局确定性。

### CUDA Graph 的工作区风险

[MJWarp #2090](https://github.com/google-deepmind/mujoco_warp/issues/2090)记录了一个有复现条件的外部报告。在 MuJoCo/MJWarp 4.1.0、Warp 1.20.0、RTX 5090 上，官方人形模型强制稀疏 Jacobian、`njmax=300`、ALL，1,024 世界捕获报工作区整数范围错误，同规模 eager 可执行。报告中稠密路径可重复至 4,096 世界。此例不能外推成“超过 1,024 个世界必然失败”。

[维护者回复](https://github.com/google-deepmind/mujoco_warp/issues/2090#issuecomment-7461449756)和 [Warp #2308](https://github.com/NVIDIA/warp/issues/2308)指出，特定确定性 scatter 内核在捕图时需要按最坏记录容量准备排序，而 eager 可按实际发出的记录量处理。稀疏 Hessian 的记录上界量级为 $N_{\rm world}\,n_{j,\max}\,S(S+1)/2$，其中 $S$ 是约束 Jacobian 单行的最大非零数。其他内核也可能先触发限制。显卡有剩余显存并不能排除单个工作区的索引限制。

应把编译、捕获失败、内存不足、整数上限、物理接触容量不足以及普通数值分叉分开计数。对照 eager、显式稠密和较小分片。按该提交 [AUTO 在 32 个速度自由度以上倾向稀疏](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/io.py#L752-L759)，[显式稠密上限为 60](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/io.py#L1035-L1038)。可用稠密和可进椭圆锥片上层是两项不同的条件。

## 4　候选实现与最小验证

### H1　低成本确定性

RF-01 的 A–H 使用以下身份。每个程序构建独立模型和图，明确记录 MuJoCo Core、MJWarp、Warp、CUDA、编译选项、GPU、原始 XML 和生成后选项。版本所需依赖不兼容时分层报告。禁止将历史钩子跨版本直接套用。

| 臂 | 求解器设置 | 主要问题 |
|---|---|---|
| A | 官方 4.0.0 默认 | 历史速度与重复噪声 |
| B | 4.0.0 加项目 V3 | 定序原型的适用边界 |
| C | 官方 4.1.0 CONSTRAINT | 低成本官方排序 |
| D | 官方 4.1.0 ALL | 已发布完整确定性参考 |
| E | 固定主干默认 | 主干最高吞吐候选及其重复噪声 |
| F | 固定主干 CONSTRAINT | 无需 ATOMICS 的强竞争方案 |
| G | 固定主干 ALL | 共同派发判断下的参考 |
| H | **候选，尚未实现**。在 G 基础上只为已通过资格检查的片上专属内核尝试单独放行，其余确定性设置与 G 相同 | 最小改动能否保留可复现性并回收开销 |

**H 的边界。** 保留全程 ALL 位掩码、接触与约束排序、其他阶段的确定性原子处理。仅在片上入口独立评估共用条件，实验时对已审计的稠密小模型暂时豁免该入口的 ATOMICS 排除条件。其余限制全部保留。不满足时原样执行 G。不得全局覆盖 `_megakernel_supported`，也不得把 ALL 改成 CONSTRAINT 再称为 H。若实际未进入目标内核，标记未命中，不能算 H 通过。该候选为自定义实现，不继承官方保证。

**第一组反证**使用同一输入快照固定质量矩阵、排序后的 J、D、参考加速度、接触信息、平滑力及热启动。只比较实际求解器前后，先分清不同求解路径的舍入差与同路径重复分歧。对每条路径做重复、独立分配、Graph 重捕获与 replay。再从完整积分状态重放整步，覆盖真实碰撞与传感。不同实现之间比较基准状态误差、残差、接触时刻与冲量；同一实现承诺的域内才检查逐位一致。

**第二组反证**以主干 3（两项排序）和 4（单独 ATOMICS）为诊断补臂，确认耗时来自派发、全局排序、执行器还是求解器外部。额外设置同一排序与相同确定性配置、强制只走分阶段的执行对照。H 若只需局部放行即通过，不应再主张重新发明归约算法。若 G 和 H 的端到端耗时接近，则优先追踪求解器之外的热点。

### RF-02 与 RF-03　首差定位和性能审计

1. 先记录实际进入的 `_solve_onchip`、普通大内核交接或分阶段路径，保留捕图和回放清单。Python 包装调用次数不等于设备实际迭代数。记录每世界 `nefc`、`solver_niter`、线搜索告警、接触池峰值与每阶段耗时。
2. 固定一个目标学习器的 512 个世界，在 512、2,048、4,096 个世界中只换宽度、位置或同批伙伴，分开测同布局重复、改接触密度和选择性重置。加入仅改变其他世界收敛难度的对照，查看普通大内核是否在不同轮次接管。比较前还原学习器与局部世界身份，接触按几何对、局部碰撞点和规范键还原，不能把临时地址变化视为物理变化。
3. 记录首次分歧的世界、子步、Newton 轮和阶段。依序比较接触候选与地址、有效行、J 与 D、初始加速度、约束分类、锥项、Hessian、梯度平方和、搜索方向、步长、停止谓词、加速度和下一状态。对未发生首差的试验只报告已覆盖长度。寄存器探针会改变编译和访存，诊断构建与原始计时构建分开，先确认症状在两者都存在。
4. [历史首差脚本](../scripts/p08/v3_first.py#L15-L60)只检查前 36 行并验证未超出。大接触场景须扩展记录范围，不能直接套用。[历史约束定序](../scripts/p08/v3_order.py)、[锥归约](../scripts/p08/v3_reduce.py)、[提前收敛](../scripts/p08/v3_solver.py)和[融合内核](../scripts/p08/v3_fusion.py)提供设计参照。要覆盖前述 40、92 行片上边界，另加多点足部、滑移、限位、轻载接触和通用形态。
5. 物理一致而学习不一致时，继续检查采样到的力、辅助标签、换支与锁存、即时奖励、下一状态价值、结束掩码、GAE、乱序、梯度向量、Adam 矩和网络权重。[历史签名](../scripts/p08/v3_worker.py#L34-L63)覆盖选定检查点及去时钟日志，不包含每个子步和所有梯度。要验证迁移还需专门保存完整状态。
6. [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)用于检查主机等待、图边界和跨流依赖。[Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)用于检查寄存器、局部内存溢出、共享存储、占用、DRAM 流量、分支和原子访问。反查生成的 CUDA、PTX 和机器码。单看全卡忙时不能诊断吞吐瓶颈。最终计时关闭探针，以相同输入和随机交错次序报告冷启动、热态、完整训练耗时及峰值显存。

### H2　学习风险分配与 RF-04

第一轮优先试**步长不变、同批不同求解容差**。这条路线可以避开不同子步数造成的批次拆分，还能保留原有力读出时钟。要先核对所选版本是否支持相同数组语义。

- [选项定义](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/types.py#L1225-L1241)中 `tolerance` 和 `ls_tolerance` 是数组，`iterations` 与 `ls_iterations` 则是整数。片上内核[按世界索引取容差](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11097-L11098)，[Newton 判断](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11420-L11435)使用[原始终止条件](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L9648-L9660)。逐世界迭代上限若要另设，需要其他实现手段，不可把整数上限当作现成的逐世界数组。
- [模型转换](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/io.py#L1081-L1101)默认将主容差下限设为 $10^{-6}$。历史 Go2 [显式填回 XML 的容差](../scripts/p02x/gpu.py#L124-L131)。先用两档固定容差比较，再比较相同精算配额下的随机、物理判据与学习风险选择。既查实际迭代节省，也查是否有求解中止和控制退化。
- [线搜索阈值](https://github.com/google-deepmind/mujoco_warp/blob/8748ed3e449fb3b8541b706fe42b5a438f8e7902/mujoco_warp/_src/solver.py#L11505-L11508)含 $g_{\rm tol}=\mathrm{tolerance}\,\mathrm{ls\_tolerance}\sqrt{\mathrm{search\_dot}}/\mathrm{scale}$。修改主容差同时改变线搜索。须单列固定线搜索参数与保持两容差乘积不变的对照。即使乘积相同，搜索方向会改变，仍不能保证实际阈值完全一致。
- 捕图前为每世界分配固定地址的容差数组，验证其长度与物理世界编号一致。若沿用长度为 1 的广播数组，所有世界将共享同一个值。拟由 GPU 在同流更新数组内容，核查读回的实际生效值。先在无额外学习器的回放中验证，后测真实 PPO。当前只是设计，不代表接口、捕图或收益已验证。

用同一完整状态和同一动作，分别评估廉价与精算方案相对独立参考的误差。在学习侧同时观察换支奖励、标签、归一化优势、更新后策略差异和独立控制质量。只要高成本路径尚未证明能降低目标误差，就不能把“粗精差大”直接等同于“必须精算”。先在固定物理步长下检验容差，如果节省很小，再评估分步长、分桶及其真实调度成本。

### H3　预算隔离、恢复与 RF-05–06

**反例。** 当全卡只给风险最高的四分之一世界精算，新增一个高风险学习器会挤掉原有学习器的精算名额。两条路径分别逐位可重复，目标策略的物理更新仍可能改变。

[调度参考实现](../robofidelity/scheduler.py)描述了学习器内部先分配再合批的机制，CPU 层面的配额与执行顺序检查不等同于 GPU 训练迁移验证。建议按学习器独立选择精度，平局按局部 ID。选择器和阈值版本在同一轮内冻结，跨学习器只合并已选定路径的物理工作。CPU 处理低频任务加入、退出、快照与少量双精度抽检。GPU 保持每动作内的物理循环、精度选择、索引还原和反馈，不在每个 0.2 ms 子步进行主机往返。异步校准需要按明确的逻辑轮次生效，不能让 CPU 任务完成顺序改变决策。

在更新边界迁移时，验证 `qpos`、`qvel`、`qacc_warmstart`、控制与外力、历史与传感器、指令计数、足力窗口、换支与锁存、随机状态、优化器、精度预算及选择器状态。再核验迁移后第一步和后续 PPO 更新。跨形态时重新判断稠密、稀疏、岛求解与寄存器资源条件，记录真实未命中和回退。固定精度与自适应方法之间比较成本与质量；同一自适应规则在布局变化后单独核查精度表与训练前缀。

## 5　结果怎样改变设计决策

| 观察 | 研究结论与下一步 |
|---|---|
| H 未派发或只触发回退 | 记录资格或接口限制，不报告片上速度 |
| H 同路径稳定，快于 G，且质量不劣于参考 | 支持受限模型的低成本执行假设；仍需和 F、两项排序及更强的官方方案比较 |
| 简单放行 H 已有全部收益 | 将其视作兼容性改进或基线，单独重写 CUDA 缺少依据 |
| H 在排序完成后仍出现首差 | 定位最早不同的输入、归约、访存或分支，再决定是否需要专用内核。未定位前不宣称浮点原子是原因 |
| 真实耗时由外部排序或自定义读出主导 | 优先研究按模型访问冲突选择必要定序、稀疏工作区成本与多点力反馈，不将性能损失归到 Newton 一处 |
| 自适应减少迭代但 GPU 墙钟不降，或独立控制表现变差 | 不能主张训练加速成立。保留固定精度强基线，单独报告可预测的误差机制 |
| 完整训练需要更少 GPU 时间，换伙伴与恢复仍可重现自身结果 | 才支持低成本确定性、学习风险分配与动态调度三者联合的系统主张 |
