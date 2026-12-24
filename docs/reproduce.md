# 如何复核这份研究

> **离线复算入口。** 核对当前 D54 工作请读[计划](plan.md)和[交接](handoff.md)。历史脚本只按对应研究版本复算，不能恢复正在运行的任务。12 月 24 日的[跨机器人与显卡验证](validation.md)属于后续规划，尚无新增运行入口。

## 先区分证据范围

- 原三机型 [long23](long23.md) 按原版本、原裁判和[登记摘要](../data/long23/registration.json)复核。[Go2 Warp 数据](../data/long23/warp-false.json)的 `rows` 按规模、名单、顺序区分。仅对 `eligible` 为真的行按 `median(scalar) / median(warp)` 算核加速，保留[开启融合乘加的失败](../data/long23/warp-true.json)。这两份文件没有灵巧手或跨架构成绩。
- [首区组汇总](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-long23-20261223/block1.json)按 [cost](../tools/rf_report23.py) 读取。`training_s` 是冷启动训练，`eval_s` 是 24 批裁判进程时间之和，`actual_s` 已包含训练至最后一批裁判返回的墙钟。`delivery_s` 是各身份首次连续确认的返回时刻。复算同等人数用时取约定人数对应的顺序统计量。租机预算用完整占用时长，不再重复加外评。
- 新架构须重新构建、记录版本与首差。相同任务按卡内基线比较，单列直接迁移与限额校准。开发集、未调参机型、留出 GPU 和组合的结果分别保存。离线检查只核对已存输入和逻辑，不证明新 GPU 可运行或新任务达标。

12 月 17 日直行交叉评测的 12 份实测记录独立保存在[交叉评测目录](../data/restart_cross/README.md)。使用 `python -B tools/restart_results.py` 离线重算逐项成绩、同模型复测变化及对照。

完整停走对照可单独执行 `python -B tools/control_results.py`。逐项核对 12 项末评签收、36 份评测绑定和 3,840 个旧新配对位置。[数据与复算说明](../data/v3_long/control/README.md)

[项目首页](../README.md) · [证据索引](history/README.md) · [发布包](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-basis-20261216) · [SHA-256 及逐文件清单](../data/bundles.json)

## 1　只用 Python 标准库复核，适合第一次打开仓库

在仓库根目录使用 Python 3.12 或 3.13，保留断言。WSL 的 Python 3.10 缺少部分校验接口，复算数值也会和存档出现差异。下列离线命令不需要网络、密钥、模型或 GPU。可选的原始数据复算与隔离检查见[开发接续](handoff.md)。

~~~shell
python -B tools/check.py
python -B -m robofidelity.scheduler
python -B -m robofidelity.onchip
python -B -m unittest discover -s tests -v
~~~

第一条命令查验 MCP-RL 快照的 Git blob、SHA-256、历史数值结果、两份摘要复算、Python 语法、调度与静态估算测试及本地链接。后三条提供预算反例、Go2 的片上资格静态估算和详细测试。没有为 H 候选运行 GPU。单项复核入口如下。

| 命令 | 返回的证据 |
|---|---|
| `python -B scripts/p08/v3_paper_check.py` | 原六进程与 F 的稳态和含启停比为 4.63849 与 4.58468，24 个种子各有 14 份定序记录 |
| `python -B scripts/p08/v3_results_test.py` | 既有开发机首差、开环重放、混合奖励、计时与 Graph 摘要。production_qualified 为 false |
| `python -B studies/v3/audit_records.py` | 不加参数只审计本仓库中已保存的短测布局，重建相遇配对和工作量。--live 等选项仅供旧环境拥有者，默认不开启 |
| `python -B studies/v3/verify_local.py` | 检查 8 种物理路径、7 种单轮 PPO、3 种 12 轮复位、平衡计时、干预和双形态 CPU 恢复记录 |
| `python -B studies/adaptive/verify.py` | 检查先导统计、跨参考、虚拟更新和卡时算术。只读 JSON 时不重新计算接触力 |
| `python -B studies/adaptive/card_budget.py --help` | 工作量、波数及预计训练时间，不能派发任务 |

对比哈希不代表重新读取了 D57 的全部权重张量。V3 短测原件仍保留在[原项目发布页](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-3ae68421af29)，按 [audit.json](../results/terrain_memory/p08/v3_paper/audit.json) 的 release_evidence 字段追溯。原来与论文投稿、设备部署及控制实验相关的历史说明均有时间边界。

### 512 轮长期基线

先执行 `python -B tools/long_results.py` 和 `python -B tools/long_plot.py`，复核两类时钟、逐轮签名、检查点摘要绑定、学习曲线和图表。这两项已纳入 `tools/check.py`。如果持有历史原始 tar，可另行[用 CPU 读取权重](../data/v3_long/README.md)，无需连接实验主机。普通复核不会访问服务器。

## 2　按需取用输入

Git 只存紧凑结果、源代码和数据身份。Release 提供两个压缩包。Windows 原生可以校验及解包，深度复算需 Linux 或 WSL 的 POSIX 模块。

~~~shell
python -B tools/assets.py --download --install
python -B tools/assets.py
python -B studies/adaptive/verify.py --raw
~~~

- [go2-inputs.zip](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-basis-20261216/go2-inputs.zip) 含适配的 XML、16 个网格、控制轨迹、两份 8011 检查点、原本地夹具所需的历史物理基准及证明、第三方说明。目标目录为 assets/go2。
- [learning-panels.zip](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-basis-20261216/learning-panels.zip) 含 sensitivity_v1.npz、sensitivity_sync.npz、sensitivity_check.npz。依次是直接读取、coupled 等时刻重算和 peak 等时刻重算。目标目录为 assets/panels。
- 可以只下载学习面板，使用 `python -B tools/assets.py --download --install --only panels`。已经手动取得压缩包时使用 `python -B tools/assets.py --from-dir ZIP所在目录 --install`。先验整个压缩包和所有成员大小及摘要再安装，已存在的输入仅复核，不自动覆盖。
- 如果仅执行轻量测试，不需要下载。原始文件在 gitignore 中，避免每次克隆重复传输数据。

## 3　重新计算学习分析与预算选择

CPU 复核曾使用 WSL2、Python 3.13、NumPy 2.5.5、PyTorch 2.13.0+cu130、MuJoCo Core 4.0.0，单线程、禁用 CUDA。版本清单见 [requirements-cpu.txt](../requirements-cpu.txt)。不要求安装 CUDA 版 PyTorch 才能阅读结果，换构建后需独立判断近邻并列和数值误差。

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -B tools/assets.py --download --install
python -B tools/budget_replay.py --check
python -B tools/replay.py --quick
python -B tools/replay.py
~~~

- [budget_replay.py](../tools/budget_replay.py)只需 NumPy、Torch 和面板。它从动作生成后、物理动作前可见的输入重建风险估计。每份策略前 16 条用于开发，后 16 条用于检验。两个风险序列先各自计算，再回放私有配额和全局排名。跨进程风险预测器本身尚未验证。
- [replay.py](../tools/replay.py)查验完整输入，按原策略运行 analyze、reference_check 与 virtual_step。默认使用全新临时输出，产生的 7 份 JSON 逐字段与存档比对，整数与身份严格匹配，浮点容差为相对 1e−6、绝对 1e−10。需要保留复算产物可以传 `--out local/replay-01` 指向新目录。--quick 只复算 aligned.json。
- 虚拟 Adam 仅在内存中按矩与梯度求增量，未改检查点。CPU 先导、历史 GPU PPO 与未来自适应长训属于三种独立实验。
- 如果要重新创建三份 NPZ，按 [collect.py](../studies/adaptive/collect.py) 的实验顺序在全新输出目录运行以下命令。GPU 不参与。

~~~bash
export ROOT="$PWD" RF_FIXTURE_ROOT="$PWD/assets/go2"
export PYTHONPATH="$PWD/scripts" CUDA_VISIBLE_DEVICES=-1 CODEX_HOOK=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEST=$(mktemp -d)
python -B "$ROOT/studies/adaptive/collect.py" "$DEST/sensitivity_v1.npz"
python -B "$ROOT/studies/adaptive/collect.py" "$DEST/sensitivity_sync.npz" aligned finer
PROBE_POLICY=peak python -B "$ROOT/studies/adaptive/collect.py" "$DEST/sensitivity_check.npz" aligned
~~~

跨库、编译器或硬件的重跑不保证 NPZ 数字逐位不变。先比较真实数组、时钟、首差和任务事件。不要用新结果覆盖既有样本。关于峰值奖励与平均奖励混杂、测力时刻及不同数值参照，读[第二轮推导](../studies/adaptive/02_先导实验与推导.md)。

## 4　历史代码与新接口的边界

- [scripts/p08](../scripts/p08/) 是从原仓库读取的冻结代码。原程序用于同一套模型、脚本、文件哈希和运行环境。新项目没有把旧的队列、发布流程或已有服务器任务注册为可重新启动的作业。不要在新机调用 fast_launch、v2_switch、v3_after 等历史派发器。
- 可在空 W61 环境下用 `PYTHONPATH=scripts python -B -m p08.v3_after_test` 运行 12 个模拟调度回归，包含临时目录与模拟凭证。它不能代替真实基准。冻结快照只带本研究和离线分析所需的依赖，未移植旧实验平台的全部发布、W61 和 W63 运行模块。历史实验若确需恢复，应使用[原始冻结代码树](https://github.com/kaiwen123-yang/MCP-RL/tree/3ae68421af29ebf2884a30bfa7b9813e993b8c2c)及相应历史运行资产。
- [studies/v3](../studies/v3/) 的 GPU 探针是 5080 开发机历史方法。采用 MuJoCo Core 4.0.0、Warp 1.20.0 及**分别安装的** MJWarp 4.0.0/4.1.0，4.1 对照只替换 Warp 仿真层。脚本保留设备、版本与旧实验身份保护。标准 CPU 复算不依赖这些 GPU 环境。CPU 恢复探针另需带匹配 Humanoid XML 的 mujoco-warp，模型校验见 [resume_probe.py](../studies/v3/resume_probe.py)。
- 如需重建历史 WSL 目录，原运行时代码要求脚本所在仓库与模型目录相邻。设 RF_FIXTURE_ROOT 指向解包得到的 assets/go2。可以把冻结 scripts 和 experiments 通过 git archive 导出到该目录的 repo 子目录。仅给历史探针设置 PYTHONPATH 指向该 repo/scripts，保留本地 WSL 和设备保护。使用独立可写输出路径；不要修改冻结脚本或伪造 W61 票据。**此过程不是新机执行方式。**
- [robofidelity](../robofidelity/) 包含 CPU 参考、GPU 求解和训练模块。静态核验不会自动派发新训练。[RF-01–06](history/README.md)是早期设计，实际队列查[当前计划](plan.md)。
