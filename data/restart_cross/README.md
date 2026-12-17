# 两套已有模型的直行重启交叉评测

[结论和同卡对照](../../docs/restart-cross.md) · [中文对照表](tables.md) · [12 次逐项指标](runs.csv) · [配对统计和指纹](summary.json) · [各次原始评分记录](records/) · [评测前的设计](../../docs/restart-diagnosis.md)

## 设计和输入

只测一个问题。采用按均方速度奖励停稳并奖励对角换支的两套 Go2 控制网络。用同一张 RTX 5080 Laptop GPU、同一组指令和同一套评分方法，分别在两种物理求解顺序下测试。每项重新构造机器人仿真实例和计算图。两份网络均已训练 512 轮，本轮没有训练更新。这里的重复次数是同一策略重复评测的次数。

- [原始训练包和权重清单](../v3_long/control/restart_diagnostic.json)保留了评测前的设计，里面的未执行标记描述生成清单时的状态。新执行证据以本目录为准。[原始配置](evaluation-repair.json)来自 [3ae68421af29](https://github.com/kaiwen123-yang/MCP-RL/blob/3ae68421af29ebf2884a30bfa7b9813e993b8c2c/experiments/terrain_memory/p02x/evaluation-repair.json)，与原版相同。指令生成函数读取此文件，实际直行条件由[停走指令](../../scripts/p03/cmd_eval.py)和[转弯时序](../../scripts/p04/e12_eval.py)实现。
- 文件名按训练、评测、复测序号排列。原始求解顺序为 `stock`，固定约束行和求和顺序为 `fixed`。例如 `stock-fixed-1` 表示旧模型在定序评测器上的第一次独立执行。第一轮先补交叉组合，第二轮调转顺序，第三轮再次换序。进程内依次运行，图和物理实例都重新生成。
- 每项 384 个世界，含 320 个停走位置和 64 个不停对照。每个位置执行 12 秒，先转弯，放行后保持直行。指标见[评分定义](../../docs/control.md)。严格通过分母 320，完整运行和跌倒分母 384。组内按世界编号配对，左右各 32，每一类共 64 个位置。停走位置和重复执行均不算独立训练。
- 原版控制网络来自早期独立训练，新版控制网络直接取自新版**独立**训练。没有使用合批训练另生成的权重，也没有用同权重自动复用评分。所有 12 次都调用原始 [simulate](../../scripts/p04/e12_eval.py) 和 [locked_score](../../scripts/p07/panel.py)。
- 在不改变冻结文件的情况下，将机器人网格路径映射到校验过的本地输入，临时 NPZ 不做压缩。原始轨迹评分后释放，保留 320 个停走位置的逐例判据、首次终止时刻、首秒位移和机械功，另保留全部 384 个世界的完成与失败汇总、初始动作摘要和四个连续数组摘要。记录的 qpos、qvel 和垂向足力为 500 Hz，归一化动作为 50 Hz。摘要相同只涵盖保存的这些数组，不表示逐个 0.2 毫秒物理子步或所有求解器内部量相同。

## 如何读表

[逐项指标](runs.csv)中 `passed` 为严格通过，`settled` 为最后 0.2 秒停稳，`speed` 为放行后重新达速，`switch` 为首秒有序对角换支，`position` 和 `progress` 分别检查实际位置和速度积分。`median_post_cm` 与 `median_post_J` 为放行首秒投影位移及关节绝对机械功的中位数。五类工况从短停、长停、下压力、关节指令偏差到复合扰动。`loop_s` 为 600 次动作的主循环，`elapsed_s` 还含实例构造、临时数据、评分与轨迹指纹计算，不含环境准备、首次 Python 导入与结果发布。这里不做训练速度比较。

[配对统计](summary.json)中，`change_weights_same_evaluator` 固定评测器换模型，`change_evaluator_same_weights` 固定模型换评测器。差值方向均为定序侧减原始侧。每一格先按相同的复测序号、世界逐对比较，然后对三次技术重复取平均。另列每格三对重复之间成功判定改变的例数。两个评测器下的权重差之差是描述性交互量。`stable_subset` 列出六次旧模型评测均通过且六次新模型均失败的位置和反向情况，按结果筛选，仅用于定位故障。

## 不用显卡复核

在项目根目录运行 `python -B tools/restart_results.py`。只使用标准库，核对控制网络与指令矩阵绑定，从逐例判据重建联合通过、按条件得分、反复测试差异、同一位置的变化方向和计时。可用 `--export` 重新生成两份汇总。离线复查依赖已抽取的评分数据，不从头仿真。

## 本机重跑

需要 Linux 子系统、适配的 NVIDIA 驱动和已安装的同版本环境。此次使用 WSL Ubuntu 22.04，Python 3.13、NumPy 2.5.5、PyTorch 2.13.0+cu130、MuJoCo Core 4.0.0、MuJoCo Warp 4.0.0、Warp 1.20.0。[下载程序](../../tools/restart_weights.py)只从清单中的公开发布件读取两份已冻结的权重，也支持本地归档目录。输入均按 SHA-256 校验。确认显卡空闲再运行。新测使用独立输出目录，避免与此处已发布数据混用。

~~~bash
python -B tools/restart_weights.py
python -B tools/assets.py --download --only go2 --install
export RF_FIXTURE_ROOT="$PWD/assets/go2"
# 全新输入目录仅需准备一次冻结源码副本
mkdir "$RF_FIXTURE_ROOT/repo"
git archive HEAD scripts experiments | tar -xf - -C "$RF_FIXTURE_ROOT/repo"
cp -n data/restart_cross/evaluation-repair.json "$RF_FIXTURE_ROOT/repo/experiments/terrain_memory/p02x/"
export PYTHONPATH="$RF_FIXTURE_ROOT/repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CODEX_HOOK=0 W61_SLOTS=local-dev-5080 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WARP_CACHE_PATH="$HOME/.cache/warp" TMPDIR=/dev/shm
python -B -u tools/restart_eval.py local/restart/replay-01
~~~

脚本要求本地 5080 环境。该本机标记由[开发机范围检查](../../scripts/p08/v3_scope.py)识别，不创建服务器票或任何后台任务。重复运行相同输出路径会核对并跳过已有记录，整轮新评测应换新路径。原求解器本身会受并行顺序影响，新评测的逐例结果可能变化。
