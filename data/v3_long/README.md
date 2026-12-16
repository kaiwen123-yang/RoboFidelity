# V3 512 轮证据包

**最终控制评测**　[结论与分析](../../docs/control.md) · [逐项结果](control/tables.md) · [逐例证据与校验](control/README.md) · [十二项计算签收](control/receipts.json)

[实验解释](../../docs/v3-long.md) · [逐个策略的结果](runs.csv) · [学习曲线窗口](windows_8013.csv) · [整卡效率](summary.json)

冻结训练源 [3ae68421af29](https://github.com/kaiwen123-yang/MCP-RL/commit/3ae68421af29ebf2884a30bfa7b9813e993b8c2c)，[计划](../../experiments/terrain_memory/p08/v3_campaign.json)的 SHA-256 为 `4ead98631b4dcd3e487ff673232cf1fb035ec1bef0d11714e1e2919a1bff5246`。这是原系统已执行的工程实验。新的 RF-01–06 没有启动。

| 阶段 | 原结果与签收 | 重算检查点证据 | 原始发布件 |
|---|---|---|---|
| 独立参考 | [结果](reference.json) · [独立复核](reference.audit.json) | [36 个文件](reference.weights.json) | [参考 tar，34,129,920 字节](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p04-dev-3ae68421af29/P04-dev-P8-v3-reference-0000.tar) |
| F | [结果](long-F.json) · [独立复核](long-F.audit.json) | [36 个文件](long-F.weights.json) | [F tar，204,339,200 字节](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p04-dev-3ae68421af29/P04-dev-P8-v3-long-F-0000.tar) |
| A | [结果](long-A.json) · [独立复核](long-A.audit.json) | [36 个文件](long-A.weights.json) | [A tar，34,068,480 字节](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p04-dev-3ae68421af29/P04-dev-P8-v3-long-A-0000.tar) |

## 文件与核查层次

- 阶段同名 JSON 是服务器 result.json 原始字节，包含所有训练的记录、签名和文件指纹。audit.json 含原 accepted 绑定、W61 结束与返回码、发布件 ID、大小、SHA-256、rank 时钟、资源和首末记录的独立统计。GitHub 校验为发布 API 元数据对照，不冒充对整个 tar 的重新下载。
- 每份训练都重算 512 条 progress.jsonl 的规范化日志摘要。保留 8013 的 [coupled](coupled.jsonl)、[peak](peak.jsonl)、[swap](swap.jsonl)、[band](band.jsonl) 各一份去除无关字段的完整序列。相同处理在不同布局的序列逐行相同才会共用。每份规范序列的类型化 SHA-256 必须同时对应所有相关阶段的原始结果。其他 20 份在 F 中没有独立配对，保留首末统计和签名。
- 对 8013 每个处理读取第 1 和 64 的正整数倍至 512 共九个检查点。weights.json 记录复核时实际读到的文件和摘要，不包含模型权重。独立读取的是原始工单目录内单个文件，在本机 CPU 解析；服务器只提供已完成文件的大小和字节。未在服务器运行验证代码。
- 同一算法的配对判据是每份处理的九组字段分别相同，去除运行时间等无关元数据的各轮日志相同。梯度范数不等于完整梯度向量，签名并不覆盖每个物理子步、完整重置历史或每一步积分缓存。
- runs.csv 的 paired=1 表示纳入公共对照，最后一轮与末 32 轮均值分列。windows_8013.csv 的 speed_mae 单位 m/s，损失、梯度范数和速度等为块内均值，事件为块内总次数。汇总脚本先核全部报告，后生成 CSV 和图。

## 离线重算

在仓库根目录执行，不需要 SSH、GPU、PyTorch 或新下载。

~~~shell
python -B tools/long_results.py
python -B tools/long_plot.py
~~~

只有显式使用 --export 才刷新对应派生文件。原始计算见 [v3_worker](../../scripts/p08/v3_worker.py)、[v3_wave](../../scripts/p08/v3_wave.py)、[v3_selection](../../scripts/p08/v3_selection.py) 和 [独立复算](../../tools/long_results.py)。

如果已经取得上表的原始 tar，可在 Linux/WSL 使用 CPU 版 PyTorch 重读。脚本先按包 SHA-256 核对，再重算包中各份训练的 512 轮日志摘要，只反序列化 8013 的 checkpoint，不落盘解包。用 Windows 历史驱动 SSH 流式读回的可选入口需要显式配置受控的旧主机，普通复算无需该入口。此次实测采用 SSH 直接读回原训练目录、在本机验算，没有重新下载已发布的归档。

~~~bash
python -B tools/verify_long_checkpoints.py reference --tar-dir /path/to/published-archives
python -B tools/verify_long_checkpoints.py long-F --tar-dir /path/to/published-archives
python -B tools/verify_long_checkpoints.py long-A --tar-dir /path/to/published-archives
~~~

离线脚本还会重新计算最终 Actor 指纹，并验证每个优化器状态的步数和所有已记录字段的类型化签名。加载方式为 weights_only 和 CPU 映射。默认不保存权重，--save 只能新建检查证据文件。
