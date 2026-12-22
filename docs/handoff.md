# RoboFidelity 交接 · 接手时先查什么

**交接目标。** 目标是让 Go2、G1 和 Franka 的独立训练在同一张显卡上更早交付合格策略。先看[首页](../README.md)、[研究定位](../RESEARCH.md)、[验收配置](../config/acceleration.json)、[当前计划](plan.md)、[最近日志](../logs/daily/README.md)。这里说明怎样查现场。新实验建议不构成启动指令。

## 1　认准版本与机器

- 在 G 盘主仓先运行 `git rev-parse --show-toplevel`、`git status -sb`、`git log -1 --oneline`。再查本机 `local/workspace.md`。H 盘旧仓与归档保持原样。联网时 `git fetch origin`，用 `git rev-list --left-right --count HEAD...origin/main` 核对。只有主工作区干净且仅远端领先时才做 `git pull --ff-only`。保留并行改动。离线时记录版本与未核对项，恢复连接再同步。
- GitHub main 保存研究决策、代码和日志。D54 的 `/root/autodl-tmp/robofidelity-20261217` 是本轮任务根目录，下文路径均相对它。其 `repo/` 是按文件部署的运行副本，没有 Git 历史。文档同步与程序部署分开，运行依据为各计划锁定的文件和摘要。D57 只用于历史 P08/V3 复核。
- 现场回答“发生了什么”，[计划](plan.md)回答“获准做什么”，[研究约定](../RESEARCH.md)回答“怎样才算成功”。冲突时查验同一任务的输入、版本、时间和回执。不能用一条新日志或一个旧的启动说明改变目标。

## 2　先只读核对，不启动第二份

在 D54 的项目根目录执行以下只读命令。先看实际 tmux 窗口和子进程，再读各份状态表与任务详情。窗口存在不表示正在计算，等候依赖的进程也不等于卡死。

~~~sh
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command} #{pane_dead}'
ps -eo pid,ppid,stat,etime,comm
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
sha256sum next22/cpu.json next22/device/plan.json cross22/bench/plan.json
cat next22/status.md next22/device/status.md cross22/bench/status.md
cat next22/upload/status.json cross22/upload/status.json
~~~

| 计划文件 | 本轮登记 SHA-256 |
|---|---|
| `next22/cpu.json` | `eeae070caded406b7ce6c0a6c110ebd3412e006879e772aae8ab4ee2109a56f8` |
| `next22/device/plan.json` | `f37e3479f1f46dd462863c76c9b7ffbc23f7b1c682cc95ea63572b7540e55efd` |
| `cross22/bench/plan.json` | `6bc96a2b8427ea937bfe074a1c5fdcfe9c0e5be81339cded7f9350ce9fe9f76f` |

## 3　按实际依赖读回执

**新增第三段 [route22](route22.md)。** 在同一项目目录另查 `route22/status.md`、`state/`、`receipts/`、`logs/` 与 `upload/verified.json`，均相对 route22。计划摘要 `5f040c61cb220564cd012a1f002ac3972d729af30ac7c5e4c3d3e5efaa6a778a`。rf_route72 等待 cross22/bench/lanes-complete.json 中 plan 与上表第三行相同且设备空闲，原始 next22 与 cross22 的计划均复查。rf_route_report 等待本批终态生成 report.json，rf_route_ship 将回执和报告送至[独立发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-route-20261222)。CPU 对照另计，未计作 GPU 完成。负结果也保留。不要重发仍在运行的任务。

| 任务与会话 | 查哪里 | 判断规则 |
|---|---|---|
| 旧任务交接 | `next22/handoff/ready.json`、`next22/logs/park3.log`、behave18 的 analysis 和 balance20 的 checks | 交接已经发生。核对 c04、b01 边界与六个旧所有者的身份、启动时钟、暂停状态。原交接器 rf22_park 正常结束，不再运行。不要补写旧 finished.json |
| 主机分析 rf22_bias、rf22_bias_report | `next22/state/`、`next22/r2/match/`、`next22/gates/r2.json` 和 `next22/gates/r3.json` | 只数 80 个 bias 任务，不能拿 98 个主机任务总数作 R2 分母。R2 必须同时是 frozen 和 complete。R3 独立核对。冻结前不打开新阶梯的评测成绩 |
| 设备 rf22_device | `next22/device/` 的 state、logs、clocks、receipts 和对应训练输出 | 34 项前置 + 26 组训练 + 52 批外评。每份裁判回执核对 8 个身份、检查点、64 或 128 轮、4.0.0 和 0.2 ms。按策略读三工况和连续通过。passed 可能仅表示作业成功返回 |
| 独占对照 rf_cross_bench、rf_cross_report | `next22/device/lanes-complete.json`、`cross22/bench/` 的 state、logs、receipts、lanes-complete.json 与 report.json | 上游终态中 plan 的值要等于上表原设备计划指纹，还要 GPU 空闲。24 项不等上批上传结束。检查每份状态、首差、B1 重复和相对时间。B3 仍需另外实证 |
| 发布 rf22_ship、rf_cross_ship | 分别核对 `next22/upload/`、`cross22/upload/` 中的 status.json、verified.json 与 index.json | 对照两个不同的 [next22 发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-next22-20261222)、[cross22 发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-cross-20261222)。第一批索引要等主机和设备均出终态，另一批看自身报告。核对各资产编号、字节、摘要及实际读回方式 |

- 主机与设备可并行，GPU 训练与同卡裁判互斥。E12 要同时满足该组训练就绪和 R2 冻结。cross22 的 24 项在前，route22 内的 24 项宽度对照在后。任务名 `b1-e10` 的小写 b1 表示第一组起点，不能当作大写 B1 的 V3 基准成绩。
- G1、Franka 的初版目录是 `cross22`，校准版是 `cross22b`。首版回放因批宽错误失败，修正后读 `replay2`。先前 park、probe、bias_gate 的失败保留，对照 park3、confirm、cross2、bias_report。不要因看到早期报错直接重发。
- 进程退出或有终态文件时，逐个检查 done、negative、failed、skipped、blocked。发布状态 active、retry 或 partial 不能当成完整交付。出现漏件先核对所属发布器、原始文件和后续依赖。没有上传并核验的原件、训练输入、待评权重、断点及首差不得当成可清理副本。按既定约定回收已验证且无后续用途的临时重复件，不重复归档。
- 排障先保留原任务 ID、源文件指纹、错误日志、退出码和最后可恢复点。计划指纹异常、同一任务仍有活跃所有者或任务状态不明时，先定位原因。只有明确授权的恢复才按原登记处理未完成项。不要改在跑的程序和计划、伪造冻结或使用历史启动脚本。
- 报告进度用北京时间和核查时刻。估算余时按剩余匹配块、训练、评测和真实等待分别计算，重叠时间只计一次，上传尾段单列。后台按依赖推进，不设置日期截止，也不等待聊天逐项放行。

## 4　读完结果，下一步在哪里

对照[现行计划](plan.md)逐项回答三件事。跨宽是否同轨，固定档是否合格，含独立评测的同质量用时是否变短。若只完成短测，记录诊断和限制。已下发的[首差与混合执行](route22.md)只用于定位和微测，未授权新增完整长训。旧批次、旧启动路径和历史发布件查[沿革索引](history/README.md)及[完整复盘](acceleration-audit22.md)。

从 G 盘同步文档时，逐项核对[项目约定](../AGENTS.md)、计划、本文、日志和本机说明。D54 只更新确认不会影响任务指纹的交接资料。服务器不持有主仓的完整材料，缺少历史文件时按对应提交和 Release 查证。服务器访问 GitHub 时使用 AutoDL 官方学术加速。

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
