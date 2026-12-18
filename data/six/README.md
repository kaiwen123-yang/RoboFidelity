# 六组长训的证据与复算

[研究设计](../../docs/six-design.md) · [开工签名](campaign.json) · [短程验收](preflight.json) · [学习组过程抽查](progress/) · [当天工作记录](../../logs/daily/2026-12-17.md)

每个处理有八份独立的策略、随机数和优化器。八份共享物理批次，每个决策选一个全批精度。每组只运行一波。训练、归档和末评分别有时钟，分时执行各组训练，全部训练完成后统一外评。以下命令以完成后的目录为输入。任何中间收据都不代表控制达标。

## 已完成的结果

[六组对照报告](../../docs/six-results.md) · [总表](summary.json) · [384 行成绩](scores.csv) · [训练收据](training/) · [外评结果和计时](evaluation/) · [完成标记](finished.json) · [12 月 18 日的复算记录](../../logs/daily/2026-12-18.md)

[六份归档](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-six-20261217)按方法命名，每包 100 个成员。各自的字节数和 SHA-256 见 training/ 下对应 JSON 的 archive 字段。压缩位图按字节低位优先存放，首位对应第 64 号世界。以下命令在仓库根目录运行。第一条不需要训练包；第二条需要 zstd，ARCHIVES 为包含六个 .tar.zst 文件的目录，不解压到磁盘。

~~~bash
python -B tools/rf_six_receipts.py
python -B tools/rf_six_receipts.py --archives "$ARCHIVES"
~~~

## 核验范围

- [训练导出](../../tools/rf_six_export.py)按单个处理读取指定更新之前的进度，包括起点、每 64 轮指标、每份检查点、精算总数、按位置的频数、被配额强制的选择和警告。在 D54 用 CPU 重新读权重，核 Adam 步数及控制网络指纹，验证分值回放能重建整份名单。训练完成后另存每组 100 文件的原始证据包。
- [评测入口](../../tools/rf_six_evaluate.py)把八个控制器 × 三类指令放入一个 9,216 世界的固定原档仿真。各控制网络仍按每次 384 个世界推理。判据复用 E11 原有速度与密集停稳计算、E12 换支检测和 500 Hz 位置投影。合成输入先核查三个面板的紧凑评分和原始完整评分。第 512 轮每组对三个面板各抽一份，用同一批记录再运行冻结完整评分器，逐位置核对八类判据。结果文件保存紧凑位图、触发时间、终止原因、换支次数与轨迹散列，未保留每一个积分子步。
- [汇总入口](../../tools/rf_six_report.py)从压缩位图与逐例判据重新计算成功、跌倒及配对差，按相同训练种子比较。观察时钟按轮次对应的训练进度加当次及更早各次评测处理耗时计算，不含队列中其他组；确认点用下一次仍达标的评测。先按每个种子构造达标时间，没达标的记作右删失，限制均值在各组共同可观察的时限内计算。共同时间表下的种子重抽样只是描述性敏感度，不能量化跨独立硬件波次的波动。
- 训练数据按整批八份策略记完整秒数。控制任务以世界 ID 配对，独立训练起点才是统计单位。学习组的标定使用历史开发面板，不计前期生成该面板的成本。完整验证额外复算的时间计入本轮外评处理时长，压缩、传输和发布不计入训练，不能拿每份分摊卡时当作单个任务完成延迟。

## 复算命令

在仓库根目录用 Python 3.10+ 可做不需要显卡的检查。最后一条命令重算所有指标并逐项核对已签入的汇总和表格。

~~~bash
python -B -m unittest discover -s tests -p 'test_rf_six*.py'
python -B tools/check.py
python -B tools/rf_six_report.py
~~~

## 计算入口

完整重训使用 Linux、[原始模型与学习面板](../../docs/reproduce.md)、MuJoCo Core / MJWarp 4.0.0、Warp 1.20.0、Torch 2.8.0+cu128、NumPy 2.3.2、Python 3.12.3。执行环境启用独立 GPU，设置 CODEX_HOOK=0、专用的 WARP_CACHE_PATH 和单线程 BLAS，不需旧平台运行凭证。下面给出独立复现实验的入口。OUT 应为新的根目录，TMPDIR 留出至少 2 GiB 临时空间。

~~~bash
python -B tools/rf_train.py --output "$OUT/reference" --solver fixed --seed 8441 --updates 12 --probe
for a in high low periodic random event learning; do
  count=2
  if [ "$a" = learning ] || [ "$a" = high ]; then count=12; fi
  python -B tools/rf_six_train.py --arm "$a" --updates "$count" --out "$OUT/verify-$a"
done
python -B tools/rf_six_campaign.py "$OUT" --start
python -B tools/rf_six_finish.py --job packages --base "$OUT/full" --rc "$OUT/failure-marker" --out "$OUT/records" --log "$OUT/package-log"
python -B tools/rf_six_finish.py --job evaluate --base "$OUT/full" --rc "$OUT/failure-marker" --out "$OUT/scores" --log "$OUT/eval-log" --tmp "$TMPDIR"
~~~

末两条也可作为有依赖的有限队列等待验收文件。异步启动时 rc 应指向任务完成后写入返回码的文件。每个完整训练档案解压后，与 campaign.json、preflight.json 放在同一根目录，使用 rf_six_export.py --base 该目录 --arm 处理名 --out 新目录 作核验。禁止用不含完整模拟状态的中间检查点拼接出连续运行的声明。
