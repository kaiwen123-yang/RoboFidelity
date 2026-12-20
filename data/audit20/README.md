# 2026 年 12 月 20 日 · Go2 复核数据和复算入口

[阶段判断](../../docs/go2-dec20.md) · [按种子比较](../../docs/go2-screening.html) · [三工况原始成果](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-behavior-20261218) · [补充检验和两段视频](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-go2-20261220)

## 数据来源和统计单位

| 文件 | 如何查 |
|---|---|
| [初始清单](inventory.json) | 以 4efe977 为基点读取 61 个提交、537 个树、1,298 个文件对象的完整 47,732,202 字节，逐个重算 Git 身份。当前树 1,151 个文件。十个 Release 的 284 件是首次盘点快照，之后发布的成果另计。重算对象身份不能代替逐行语义审查 |
| [旧包清理记录](retired.json) | 以资产 ID 关联 GitHub 整件 SHA-256、本机已有文件、服务端留存或 D54 上传回执。87 件有现成本地同摘要文件，198 件有直传回执，两者部分重叠。另核对服务端文件与仓库内的 quality-explorer.html。没有再次下载所有远端大包 |
| [成员清单](legacy-members.json)和[清理回执](removed-members.json) | 值依次为发布件 ID、成员 SHA-256、字节数。旧包与其中解压出来的文件分开计算。60 个重复包共 4,068,351,574 字节，433 个旧输入共 2,323,395,743 字节。只涉及已经结束且不再被当前队列读取的 368 个历史面板、64 个首轮数组和 1 份失稳数组。既有训练所需 worlds18、gain18、quality18/targets、模型、脚本、环境、评分记录和恢复依赖保留。后续重做历史研究时可按 ID 恢复，不要重复建包 |
| [25 波完整快照](go2.json) | rows 按训练种子列出 512 轮 7 类互斥结果、三种工况、跌倒、384 轮预报与 0.32 秒探针。summary 以训练种子配对，成本按完整波次算。原记录由 [snapshot](../../tools/rf_behavior_snapshot.py) 重读 200 个真实评测节点，验证评分与计时摘要并重新执行评分逻辑 |
| [持续偏差](persistence.json)和[同事件等级的名额拆分](residual.json) | 每个轴、每个阶段分别以 8 个新起点开发、8 个留出。同一批策略在两个轴上重用，比较时不能把位置数当独立策略数。events 依次是存在换支差异的轨迹数、其中计数相同的轨迹数、逐拍差的绝对值和、先按轨迹加总再取绝对值的和 |
| [后验预警回测](alert.json) | training_counts 为前六个 64 轮段的训练换支数，exchange 为末轮其他条件已通过但缺换支的场景数。二者单位不同。目标阈值 480，另外检查所有不足一半成功的策略 |
| [足力](support.json) | 12 份指定权重、每份 36 个命令。只在完整停走案例的重启后 1 秒判读。strict、short、long、relax 分别指 21、11、31 个点和足力读数乘 1.1。最后一项同时影响承重与卸载，不能解释为只放宽了承重线。单位为判定存在换支的轨迹数 |
| [8015](legacy.json)、[941003](screen.json)、[视频回执](delivery.json) | 命令 8015 的 0 号轨迹。samples 各列为动作端点毫秒、高度米、倾角度、世界 x 坐标米。视频每帧显示动作终点，第一帧为 0.02 秒。终止后冻结。视频与 32 条轨迹是新 CPU 诊断，正式 GPU E12 使用另一套评测场景 |
| [第一块通道干预](channels-first.json)、[第二块反例](channel-counterexample.json)、[三噪声复验计划](channel-replication-plan.json) | 首次 104 份策略固定命令族与噪声，共三路。另按有跌倒与同方法对照配 14 对，命令 921705，每策略确定性一次及三份噪声各四路，共 364 组。先前 8015 命令只在此新控制器集合上作为统一诊断 |
| [持续误差确认计划](validation-plan.json) | 第一批 12 组各 128、384 轮共 24 个探针压缩包，分两个干预轴，后续 c03–c06 为新起点局部验证。未改 GPU 训练算法 |

## 可重复命令

在现有仓库根目录运行以下离线检查即可核对快照关系、文档链接和历史复算。完整测试不需要连接服务器。

~~~shell
python -B tools/check.py
python -B tools/rf_go2_explorer.py --check
python -B -m unittest discover -s tests -p test_rf_go2_dec20.py -v
~~~

重算分叉试验时，B 为按[行为数据说明](../behavior/README.md)整理的只读实验目录。需有训练组相应的 records、analysis、review、scores、模型、checks 和探针包。只使用第一、二块的 12 个共有方法，复现 25 波快照时从输入目录排除尚未纳入的 c02-high。每个输出使用新位置。Python 3.12，NumPy 2.3.2，CPU 仿真另需 Torch 2.8.0 和 MuJoCo 4.0.0 及原项目模型。官方评测器与基准不在这些命令里重新训练。

~~~bash
export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B tools/rf_behavior_snapshot.py "$B" scores-review.json
python -B tools/rf_go2_persistence.py "$B" persistence-review.json
python -B tools/rf_go2_residual.py "$B" allocation-review.json
python -B tools/rf_go2_alert.py "$B" exchange-review.json --snapshot
~~~

训练输入的完整记录单位曾与评测器不一致。历史 [receipt 适配](../../tools/rf_behavior_receipt.py)把每学习器每轮子步乘 512 后再用于全程核对，原始收据保留。12 月 19 日 [restore](../../tools/rf_behavior_restore.py)补全跨组判断所需的档位常量。新逻辑不改这些冻结文件。出现已存在但不完整的结果时，先核对所属进程、输入摘要、时间和退出码，不要覆盖或从头发第二份作业。

## D54 自主执行和结束条件

| 会话 | 作用与结束条件 |
|---|---|
| rfb_resume、rfb_recheck、rfb_ship_d54 | 原 GPU 训练、独立 CPU 复核和 Release 传输。两块筛选都完整后，用原始 screen 函数决定候选。上传失败保留原件。训练组按整包、成员和远端回读核验后清理，末轮权重与重启依赖继续保留 |
| rf20_admit | [新接续入口](../../tools/rf_behavior_admission.py)不争抢原训练进程。等待原程序完成筛选并准入第三块，再逐项重算名单、顺序和种子，登记剩余整块。第 4–8 块计划文件的 started 表示登记时间，实际计时只认每波训练收据。前四个确认块与后两个额外块分开分析。旧程序对第三块仍按原时间窗检查，已经运行的内存程序未被注入或重启。仅在旧复核因历史日期上限退出时，接续同一份复核，其他错误不冒充成功 |
| rf20_channels、rf20_replicate | 14 个 CPU 工作进程按原完整训练收据接收 624 组干预，另一个队列按原探针和干预进度调整并发，进行 364 组有选择的机制复验。二者均以有限清单和证据完成为终点 |
| rf20_fresh、rf20_alert | 对获准的 4 个新种子块分别验证局部收益和提前报警。预警使用 384 轮以前的日志前缀和第 384 轮，晚于训练结束的记录不进入前瞻分母。若筛选无候选则停止。不会依据预警挑选或停止策略 |
| rf20_delivery | 只传两个已固定摘要的视频、channels.json 和 screening-complete.json。专用 Release 传输完成后读回资产身份和字节区间，仅自动移除核过的服务器视频副本。其余新增结果由各独立队列在同一 Release 分件提交 |

程序日志在项目根目录下 log 与 audit20。新任务没有按日期停机的参数，原筛选和旧复核的剩余日历条件及接管范围如上。GitHub 专用授权有独立到期边界，失败时保留未核验数据，不能把本机关闭当成传输成功。文件创建、进程结束和权重更新都不等于外评通过。
