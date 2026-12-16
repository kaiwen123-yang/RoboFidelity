# 机器狗停走末评证据

[结论](../../../docs/control.md) · [五张中文表](tables.md) · [训练证据](../README.md) · [十二项计算签收](receipts.json)

## 复核范围

本目录是原项目两轮工程数据的二次分析。两版每版 12 份评测，各 384 个场景，每份 320 个停走和 64 个无停车指令的对照。停走部分按训练处理、转向安排和世界编号一一配对。无停令只随整组报告完成与首次终止，不虚构逐例配对。三个新版训练布局只执行了 12 次评测。每份对应三种布局核对过的末权重。

| 来源与粒度 | 文件 |
|---|---|
| 旧版四份独立训练的初始状态、权重、首轮和末窗 | [训练包摘要](historical-starts.json) · [每 64 轮窗口](historical-training.json) |
| 旧版末评 | [12 项签名与原汇总](historical.json) · [3,840 行停走数据](historical.csv) |
| 新版末评 | [评分文件摘要](shared.json) · [3,840 行停走数据](shared.csv) · [每项完整结果及回执所在目录](../) |
| 终局 | [逐项签收](receipts.json) · [训练吞吐](../summary.json) · [原项目发布页](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-3ae68421af29) |
| 离线复算输出 | [按训练处理](totals.csv) · [按十二项评测](comparison.csv) · [再按五类工况](conditions.csv) · [训练对照](learning.csv) |

旧版训练源为 [cb4921852235](https://github.com/kaiwen123-yang/MCP-RL/commit/cb492185223528d1cd6bb95f3f61f1c129f7e9f2)。四个训练归档在本机内存中完整核对 SHA-256。核对 512 条更新编号和最终检查点文件摘要，没有反序列化旧模型。另核对[原项目复盘](https://github.com/kaiwen123-yang/MCP-RL/tree/d3ffca81b7d596adde889909c1f026274239de71/results/terrain_memory/p08/iros_review/evidence)的来源表、训练分段、逐项指标与输入矩阵。末评归档每份仅取最后 2 MiB，按归档内成员清单验证结果、汇总与两个评分数组的大小和 SHA-256。发布件 ID、大小、状态和整包摘要来自 GitHub API，未重算十二个大包的完整摘要。

新版使用[冻结源](https://github.com/kaiwen123-yang/MCP-RL/commit/3ae68421af29ebf2884a30bfa7b9813e993b8c2c)。对十二项末评核对资源票、结束状态、返回码和签收摘要。原流程自行上传，本次未等待全流程发布和总回执。逐项保存原始结果字节，复查两个评分数组和汇总的文件哈希。与旧版一样，评分数组仅在本地内存解码，每行导出相关字段。原 500 Hz 物理轨迹与大模型仍在原始发布件。此处没有重新运行物理仿真或从原始足力重新检测接触。

## 复算

普通读者在根目录执行以下命令。默认只读，无网络或第三方 Python 库依赖。它核对证据关系，重算严格成功、跌倒阶段、按组结果和逐例转移，再对照已提交表格。若主动重新生成派生表，给第一条命令加 `--export`。

~~~sh
python -B tools/control_results.py
python -B tools/check.py
~~~

仅在另行复核原始来源时才使用[一次性读取程序](../../../tools/control_collect.py)，需要 NumPy、GitHub CLI。旧版入口 `--historical 本机旧项目路径` 需要上述复盘提交。新版入口 `--shared` 需要已授权的历史主机别名环境变量 `RF_LEGACY_SSH_HOST` 和仍保留的原始目录。程序不覆盖已存在且不一致的证据。服务器只读文件，不提交任务。

## 字段与分母

- `arm` 按代码顺序为均方速度停稳加换支、峰值速度停稳加换支、仅换支、仅平滑。四者共用目标跟踪、辅助预测和平滑损失。对应原始键为 `coupled, peak, swap, band`。转向键 `now, lag30, straight` 分别表示放行即反向转弯、放行 0.6 秒后反向转弯、取消放行后的转弯。
- `world` 为 64 至 383，`group` 包含条件和左右方向。索引、停令、放行和首次终止以 50 Hz 计。首次终止为 600 且原因为 0 表示完整执行，本批出现的提前终止原因为 1，表示跌倒。位置、距离为米，速度为米每秒，绝对机械功为焦耳。
- `before, dense_settled, speed, progress, position_ok` 及 `post_switch_count > 0` 全部为真且完成全程才计入 `exchange_joint`。原始 `settled` 只按 50 Hz 采样，不能代替 500 Hz 的停稳条件。负的换支次数表示窗口不可用。提前终止仍在成功率分母中，缺失连续量保留为 `nan`，不填零。含缺失的组不报连续量均值，CSV 留空。
- `lost` 指旧版通过而新版失败，`gained` 为反向变化，`delta_pp` 为新版减旧版的百分点差。所有配对均在同一任务位置上进行，不能解读为独立随机样本。训练、评分和发布时间各有独立时钟。
