# D54 Go2 加速实验的证据与复算

[结论、成本口径和四条路线](../../docs/acceleration20.md) · [预算与留出反例](../../docs/speed-budget.md) · [训练包和后续进展](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-speed-20261220)

## 实验身份

均为独立程序，未改动行为筛选、固定精算位及覆盖试验的冻结源或运行参数。D54 RTX PRO 6000 Blackwell，CUDA 编译器 12.8，Torch 2.8.0，Warp 1.20.0，MuJoCo 与 MJWarp 4.0.0，Go2 18 自由度刚体、3 维椭圆锥接触、0.2/0.4 ms 数值步长、2 ms 反馈、20 ms 控制。共享同一张卡，不含独占计时。A 的程序运行时从本地已校验的官方源码生成专用变体，不回写安装包。上游实现的版权及许可见 [NOTICE](../../NOTICE.md) 与 [MJWarp 许可](../../docs/third-party/mjwarp-LICENSE.txt)。

| 内容 | 证据 | 复核边界 |
|---|---|---|
| 条件图时钟 | [512](gpu/stages-512.json)、[2048](gpu/stages-2048.json)、[4096](gpu/stages-4096.json) | 每项 200 子步，9 个字段末点匹配。intervals 为标签索引和微秒，active 为每次 Newton 未结束世界数，包含等待；只有修正实际 Cholesky 发射位置后的分段用于报告 |
| 同步 PPO 更新 | [容差](gpu/update-N_q50.json)、[步长](gpu/update-L_q50.json) | 使用 957001–957008 四轮预检，取第 2、3 轮。每个阶段记录 CUDA 流与主机区间，二者不能相加。物理图是完整 solver 所在的前向图 |
| 9 组求解路径 | [512](gpu/kernel-512.json)、[2048](gpu/kernel-2048.json)、[4096](gpu/kernel-4096.json) | 每个计时块有同组初值的 fixed；每份解有 9 次独立于计时的动作核验和 18 个计时末点。计时不含 JIT 和准备，切勿外推总训练 |
| 3 组 PPO 变体验证 | [h64](gpu/kernel-h64.json)、[cone3](gpu/kernel-cone3.json)、[combo](gpu/kernel-combo.json) | 同策略、同投票、同物理预算，比较完整控制器、优化器和逐轮 PPO 字段。检查点由 Release 提供 |
| 动态总预算 | [开发头](budget/heads.json)、[留出表](budget/report.json)、[名额序列](budget/schedule.json)、[前沿](budget/frontier.svg) | 52 份历史探针包的压缩误差与工作量。模型按 8 个起点开发、8 个起点留出。每个时刻最多 16 个原世界，映射数只用于 GPU 负载 |
| 调度 | [两点资格检查](gpu/qualification-c02-high-384-1.json)、[128](gpu/pool-c02-high-128-1.json)、[384](gpu/pool-c02-high-384-1.json) | 每组 20 个独立输入，成对反序各一次。毫秒数按样本取中位数后求和。基准包含排序、同步读回、状态准备和恢复；未现场训练新策略 |
| 真实 4 轮 PPO | [整拍](gpu/pulse-batch.json)、[独跑](gpu/pulse-solo.json)、[全精](gpu/pulse-fine.json)、[全粗](gpu/pulse-coarse.json)、[周期](gpu/pulse-period.json)、[错相](gpu/pulse-offset.json)、[无事件](gpu/pulse-raw.json) | 每个学习器的实际积分数等于 512 × 50 × (动作时刻数 + 其中的精算时刻数)。单跑首次写出原始完整记录后，汇总缺少 json 导入；修正后用 --receipt 读原件，保留实际训练源摘要 |
| 负载与控制 | [成本快照](gpu/account.json)、[复验登记](gpu/confirmation.json) | 原两队列有、无额外 GPU 测量的非随机窗口。原有 26 波共用 16 个起点。每小时交付量包括所有未达标训练和八次外评，不含发布 |
| 后续分批发布 | [D54 发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-speed-20261220) | 训练包为 pulse、kernel 和 r1–r4 各方法。r1-paired.json 至 r4-paired.json 逐块累计，confirmation-complete.json 是最终复验。quality-panels.zip 和 quality.json 对应 120 组冻结控制器。上传后校验 SHA-256、长度、远端字节区间，失败时保留原件 |

## 可复核命令

在仓库根目录先执行无 GPU、无 SSH 的核验。

~~~bash
python -B -m unittest discover -s tests -p 'test_rf_speed*.py'
python -B tools/rf_speed_figure.py --check
python -B tools/check.py
~~~

需要复现 D54 时使用新的可写实验目录 W。已有 4.0.0 且两套输入已校验的环境见[复算说明](../../docs/reproduce.md)。B 和 D 依赖已解包的原始行为实验目录 B。使用原来相同的相邻目录布局，W、behave18 和 balance20 的父级相同。D 的固定高档回读还依赖 audit20/support 下两份相同 seed 的原记录。已在运行的实验目录不要重复发任务。

~~~bash
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"/{lib,results,run,logs,upload}
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler -fPIC -shared robofidelity/speed_stamp.cu -o "$W/lib/stamp.so"
for width in 4096 2048 512; do
  python -B tools/rf_speed_trace.py "$W" "$width" --repeats 5
  python -B tools/rf_speed_solver.py "$W" "$width" --blocks 18
done
CUDA_VISIBLE_DEVICES=-1 python -B tools/rf_speed_budget.py --base "$B" --out "$W/budget"
for u in 128 384; do
  python -B tools/rf_speed_pool.py "$W" "$u" --blocks 2
done
python -B tools/rf_speed_train.py "$W" pulse-solo protected --lanes 1
python -B tools/rf_speed_train.py "$W" pulse-batch protected --lanes 8
CUDA_VISIBLE_DEVICES=-1 python -B tools/rf_speed_quality.py "$W"
~~~

[CUDA 计时器](../../robofidelity/speed_stamp.cu) · [物理分段](../../tools/rf_speed_trace.py) · [PPO 计时](../../tools/rf_speed_update.py) · [求解特化](../../robofidelity/speed_solver.py) · [内核计时](../../tools/rf_speed_solver.py) · [名单共享执行](../../tools/rf_speed_pool.py) · [实际训练](../../tools/rf_speed_train.py) · [复验](../../tools/rf_speed_follow.py) · [闭环质量](../../tools/rf_speed_quality.py) · [成本核算](../../tools/rf_speed_account.py) · [发布程序](../../tools/rf_speed_publish.py)

## 自动执行

rfsp_confirm 按登记顺序串行执行新增 GPU 作业，与既有两条队列物理隔离到不同进程但共享 GPU。rfsp_quality 用八个 CPU 工作者复用既有终局权重。rfsp_publish 单独发送和核验。先导和复验进程只按工作量及一致性条件停止，不按日期停机。脚本不对未通过一致性的结果记成功。仓库原有专用发布权限失效时，保留尚未核验的文件。研究结论以有明确回执的任务为准。

## 复验补充

- [共同阈值的相位枚举](gpu/phase.json)和[逐组时刻下界](gpu/coupling.json)分别由 [phase](../../tools/rf_speed_phase.py) 和 [coupling](../../tools/rf_speed_coupling.py) 从同一份保留输入生成。公共时钟与错相调度对各学习器保持相同的精算边缘概率。枚举相位复用了输入，不能作为独立重复。
- [闭环敏感性结果](gpu/quality.json)来自 120 组真实 CPU 仿真。原始轨迹诊断摘要在 [quality-panels.zip](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-speed-20261220/quality-panels.zip)。保留所有未过的控制条件，独立命令与正式 1,152 例评分分开。
- [首块复验](gpu/r1-paired.json)对应[全精](gpu/r1-fine.json)、[周期](gpu/r1-period.json)、[私有投票](gpu/r1-protected.json)、[全粗](gpu/r1-coarse.json)、[同量置换](gpu/r1-matched.json)。每份逐策略每段精算计数见 high；时钟见 clock_s。每次执行都重新训练，置换组复用投票组的精算总量，重新分配时间位置。该对照不维持相同轨迹。
- 第一块结束后第二块已自动按反序接续。[发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-speed-20261220)上的 r2-paired、r3-paired、r4-paired 将包含各自截至该块的累计结果。完成判定同时检查四块汇总、quality、原始件和 index，不以日志中的启动行判断。
