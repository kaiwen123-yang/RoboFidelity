# 接着开发 RoboFidelity

先用 `git status -sb`、`git log -1 --oneline` 确认本地进度。联网后用 `git fetch origin` 和 `git rev-list --left-right --count HEAD...origin/main` 判断双方各有几条独立提交。工作区干净、仅远端领先时，在本地 `main` 上运行 `git pull --ff-only`。双方都有提交时先核对差异，保留本地工作。断网时照常测试、记日志和提交，恢复连接后再核对、推送并读回远端提交号。

## 跨机器人扩展 · 2026 年 12 月 22 日

[本轮方案、对照组与验收边界](cross22.md)。两套训练基线已经完成 32 项原始训练和 16 项难度校准，D54 的两版目录分别是 cross22、cross22b。保留原始失败，不自动追加长训。首版调度回放因物理宽度错误退出，后续以 replay2 为准。

- `rf_cross_bench` 使用 cross22/bench/plan.json，完整 SHA-256 为 6bc96a2b8427ea937bfe074a1c5fdcfe9c0e5be81339cded7f9350ce9fe9f76f。核对 cross22/bench/status.md、state、receipts 和 logs。等待 next22/device/lanes-complete.json 中原计划指纹，且 GPU 必须空闲。不要启动第二份。
- `rf_cross_report` 在本轮完成后汇总时间及首次分歧，`rf_cross_ship` 发布并读回。九个已发布基线包已从 GitHub 逐件核对。后续看 cross22/upload/status.json、verified.json 和 bench/report.json。失败按实际状态保留，不以速度填补不可比项。
- 原 next22 收尾、R2 预测冻结、R3 与 112 项设备任务继续。跨机器人试验原始成绩分机器人、任务版本和种子数报告，历史 4.74 倍不累计。

## 当前 D54 交接优先于以下历史入口

**已发生的交接。** 北京时间 12 月 22 日 19:47:13，D54 的 `next22/handoff/ready.json` 已生成。c04 与 b01 已停在指定边界，第一、第二批发布账本分别确认 44/44 和 18/18。交接进程已正常结束，六个旧队列保持暂停，不要重启。19:47:15 起 `rf22_device` 自动运行，19:51 已从 4.0.0 的首个计时任务切到 4.2.0。下一次先查下列原队列回执，再看上方跨机器人 24 项的实际状态。以[当天实测](../logs/daily/2026-12-22.md)与最新回执区分已运行的验证和仍在等卡的计时。

[12 月 22 日新任务](next22.md)由以下独立会话运行。先查看 `next22/logs/park3.log`、`next22/status.md`、`next22/device/status.md`、`next22/upload/status.json`。初次安装的 park、probe、bias_gate 的失败日志保留，分别以 park3、confirm 及 cross2、bias_report 的新证据为准。

- `rf22_park` 仅暂停旧队列所有者，发布进程继续。识别实际 resume 入口、启动时钟和工作子进程，第一批等 c04-L_guard 的 analysis，第二批等 b01-high 的 checks。交接以 `next22/handoff/ready.json` 为准。不要用旧队列的 finished.json 模拟收尾。不要直接续跑旧所有者，以免和新队列抢卡。
- `rf22_bias` 读取 cpu.json，`rf22_bias_report` 生成 gates/r2.json 和 gates/r3.json。主机 16 路，按每份完成的回执接续。原始输入存于 r2/ck，不清理正在使用的检查点。
- `rf22_device` 读取 device/plan.json。先核对六个旧进程仍然暂停，显卡空闲后再执行。E12 必须等待 CPU 预测冻结。停止新分配可在对应任务根目录建立 PAUSE 文件。已经在运行时不重复启动。若有失败，先看对应日志和原始状态，不重复覆盖已有输出。
- `rf22_ship` 通过服务器现有的限仓库凭据独立上传并核验，详见 [发布工具](../tools/rf_ship22.py)。项目代码从 G 盘主仓库维护，服务器使用文件部署，不在运行中替换已冻结的源文件。工具允许恢复原件，不对旧档案进行清扫。

**状态提示。** 任务表若显示等待 `gates/r2.json#frozen`，实际是等预测程序成功生成冻结凭据，自动处理，无需人工放行。阶段的完成以对应回执和内容为准，不按文件数量或进程退出推定。第六批筛选结束后第五、六、八批保持可恢复暂停，第七批止于 s1-fine_r。发布页是 [rf-next22-20261222](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-next22-20261222)。

## 如何核对自动接续与剩余时间

1. 对照 `next22/cpu.json` 和 `next22/state`，只统计 `bias-*` 的 80 项。按 16 路各自剩余的匹配块估计末项时间。每项有 6 个块，每块含预热和 18 个分支。检查 `next22/gates/r2.json` 的 frozen 与 complete。R2 按 16 个父身份分别发布五年龄数据，另有 forecast.zip，核对 `next22/upload/verified.json`。预测发布可早于整批 index.json。
2. 对照 `next22/device/plan.json`、`state`、`clocks` 和 `receipts`。34 项前置任务之后是 26 个八策略开发组。52 次 E12 各评 8 份策略，固定 4.0.0、0.2 ms、9216 世界。训练与 E12 互斥，外评起点取训练就绪和预测冻结的较晚者。用每个阶段的实际耗时和任务间隙估算。发布与计算并行，只追加未完成的上传、复核和索引时间。
3. `cross22/bench/plan.json` 的 gpu_after 要匹配 `next22/device/lanes-complete.json` 内的原计划摘要，另查空卡。该条件不依赖上批上传结束。按两组正反序计 16 项 Go2、2 项 Newton、6 项跨机型调度。B0 每组需要六波。这里独立对照指执行布局和逐轮状态比较，未登记新一轮 E12。查 `cross22/bench/report.json`、两批各自的 `upload/status.json`、`verified.json` 和 GitHub 发布索引。若为 partial 或有缺件，列明具体任务。已出终态回执只说明队列结束。
4. 修改队列或恢复说明时一并核对 [AGENTS.md](../AGENTS.md)、[计划](plan.md)、本机入口和[当天日志](../logs/daily/)。不按估计时间停进程，不重复启动已在运行的会话。

## 下一步研究

[第五批 38 项复核](fuse20-screen.md)和[长训决定](../data/fuse20/selection.json)已入库。第六批筛选已自动接续。第五批 `rffx_queue` 在两条旧长期队列的 `finished.json` 齐备后执行入选配置。后续核对 `fuse20/done/q*.json` 和两组长训审计，勿重复触发。第六批进度以现场为准，前 30 项快照只供追溯。

**第八批入口**　[首轮证据和协议](blend21.md) · [CPU 干预](../tools/rf_blend_cpu.py) · [GPU 主队列](../tools/rf_blend_queue.py) · [发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-blend-20261221)。D54 单独使用 blend21，核对 rfmix21_cpu、rfmix21_queue、rfmix21_publish 和 logs 下各自的 txt、rc。V3 延长验证会话 rfmix21_stress 完成后正常退出。先检查 results/sustained-audit.json、results/order-model.json、results/effects.json、results/gates.json、upload/status.json 的实际生成情况。CPU 每个策略完成后才发布，开发集每份 20 条、留出每份 36 条。等待 impact21/results/shortlist.json 和 80 份筛选回执时不要重启。正式验收保留相同名单、最快合格基线和重复计时要求。

**第七批入口**　[研究协议与反例](impact21.md) · [主队列](../tools/rf_impact_queue.py) · [分支](../tools/rf_impact_cpu.py) · [最终统计修正版](../tools/rf_impact_effects_v2.py) · [发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-impact-20261221)。D54 独立目录 impact21。先读 logs/queue.txt、logs/cpu.txt、logs/effects.txt、upload/status.json 与 results/gates.json。四个会话 rfi21_queue、rfi21_cpu、rfi21_effects、rfi21_publish 按各自回执退出。CPU 完成后由 effects.bash 调用 v2，原 effects-v1 仅保留等待器运行记录，勿从旧入口重新启动。dry 的零事件测试失败由 dry2 补测，正式登记与原六批不变。GPU 等待时先核对 cost21/results/selection.json 与 64 份短训回执，不重复启动。

**第六批入口**　[精算宽度、真实成本与接触求解](cost21.md) · [登记](../data/cost21/plan.json) · [执行程序](../tools/rf_cost_queue.py)。先读 D54 cost21/logs/queue.txt、相应退出码、results/gates.json、results/selection.json 和 upload/status.json。未发生的阶段没有回执。主会话 rfc21_queue，上传 rfc21_publish。不得把等待中的会话当作卡死，先查前置条件。所有原五批目录和程序保持原样。

**第五批入口**　[第五批方案与结果](fuse20.md) · [条件队列](../tools/rf_fuse_queue.py) · [预检和运行登记](../data/fuse20/plan.json)。fuse20 是单独的开发目录，禁止复用旧作业目录写入。保留原始四批。先看 fuse20/logs/queue.txt、fuse20/logs/control.rc、fuse20/results/pilot-audit.json 与 fuse20/upload/status.json，核对已有进程和回执后再决定任何重启。控制程序结束后原 tmux 窗口会正常退出。等待进程没有 GPU 使用记录是正常现象。

从[研究目标](../RESEARCH.md)、[验收条件](../config/acceleration.json)、[执行计划](plan.md)和[最近的工作日志](../logs/daily/README.md)恢复进度。2026 年 12 月 20 日的接续基线为 `6714c83`。此后的进度以最新提交、实验登记及同一任务的实测回执为准。

当前检验逐环境求解能否降低同等控制质量下的训练和独立评测成本。先核对[五项短程布局试验](../data/accel20/layout-audit.json)，再看两组反序 24 轮训练的名单、状态和耗时。微测相对同名单串行节时 24.90%，相对全精仅 1.64%。[换席顺序反例](gain-results.md)和[长期结果](go2-balance20.md)仍须保留。短训不能证明相对最快合格固定档缩短了达标时间。

## 联网时核对 D54

项目根目录为 `/root/autodl-tmp/robofidelity-20261217`，运行代码在 `repo/`。训练身份由各自登记和原始回执确定。先只读查看 tmux、子进程、最新训练记录和上传回执。已有进程运行时保留现场，不能仅凭本地目录为空就重开作业。

| 队列 | 计划和判断依据 | 根目录下的发布状态 | 已发布文件 |
|---|---|---|---|
| behave18 | [新种子与追加对照](../data/behavior/README.md) | `behave18/shipping/status.json` | [行为验证](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-behavior-20261218) |
| balance20 | [精算分配](../data/balance20/README.md) | `balance20/shipping/status.json` | [分配对照](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-go2-balance-20261220) |
| joint20 | [联合对照](../data/joint20/plan.json) | `joint20/upload/status.json` | [联合对照](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-joint-20261220) |
| accel20 | [逐环境执行](../data/accel20/plan.json) | `accel20/upload/status.json` | [逐环境执行](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-accel-20261220) |
| fuse20 | [线搜索与双流](../data/fuse20/plan.json) | `fuse20/upload/status.json` | [试训及条件评测](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-fuse-20261220) |

用各目录 `run/<任务>/blocks.jsonl` 和 `complete.json` 核实实际训练，再核对外评与发布状态。上传进程活跃只反映上传器状态。[自动衔接程序](../tools/rf_accel_queue.py)要求 `joint20/logs/queue.rc` 成功且 `joint20/results/complete.json` 存在才进入下一阶段。缺少任一项时先核查日志，保留现有队列。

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

## 12 月 22 日的小规模验证

原八批入口不变。D54 单独的 `study22` 只在 CPU 上执行登记的 12 个身份、4 个优化顺序、5 个同预算分支。`rf22_study` 的入口为 `tools/rf_exchange_study.py`，查看 `logs/study.txt`、`logs/study.rc`、`results/complete.json`。读取 [登记](../data/study22/design.json) 后再核对完成状态。若已有运行，勿重复启动。仅在原始材料完整且来源指纹一致时允许按缺项接续。新版 V3 驻留与 CUDA 双流入口只供小范围验证，不挂接原八批，不生成长期等待任务。详细证据见[当日日志](../logs/daily/2026-12-22.md)。

`rf22_publish2` 接替本次研究首个发布进程，使用同一个 `study22/upload/verified.json`。D54 在每个大包上传后核对 GitHub 摘要并抽查字节，小件全部读回。主工作区用 `python -B tools/rf_exchange_readback.py` 流式读回大包，逐件核对，保存 [凭据](../data/study22/readback.json)。四个顺序与汇总件验完后 D54 发布器自行退出。离线复算用 `tools/rf_exchange_audit.py`，首参为包含四包和索引、登记、模型及汇总件的目录，次参为输出文件。

V3 主机复核入口为 `tools/rf_resident_replay.py`，输入为第八批的六份 pool 和 sustained 记录。主机结果不作为 GPU 计时。`tools/rf_resident_probe.py` 供人工单次验证，只读原交接快照。第五批筛选决定以 `fuse20/results/selection.json` 为准，`tools/rf_fifth22.py` 可在 D54 的 CPU 环境中按原顺序重验两个区组，结果写到独立输出文件。

`rf22_single` 是仅含八条 CPU 分支的补充测量，使用 [single-plan.json](../data/study22/single-plan.json) 和 [support.json](../data/study22/support.json)，单独写入 `study22/results/single.json`。只补原来缺失的两项换人选择，各四个优化顺序。发布工具为 `tools/rf_exchange_supplement.py`，同一 Release 的 `single-support.zip` 单列，和四个主实验数据包分开验收。
