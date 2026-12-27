# 同场景下的旋转、掉落与握持

[15 秒并排回放](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-dev27-20261227/hand-pairs27.mp4) · [逐帧状态](https://github.com/kaiwen123-yang/RoboFidelity/releases/download/rf-dev27-20261227/hand-pairs27-poses.npz) · [评分、身份与摘要](../data/review27/video.json) · [生成程序](../tools/rf_pairvideo27.py) · [原手部试验](handshare26.md) · [两序结论](overnight27.md)

每一对使用同一策略身份、同一评测场景，不同训练轮次。来自六份同卡固定共享训练，训练步长 5 ms，控制周期 50 ms。加载原始 GPU 训练权重，再在 1 ms 原生 MuJoCo 独立复算。两侧的手指和方块按保存的关节、刚体位姿和速度逐帧绘制。每个例子播放 5 秒，失败后固定最后一帧，保留失败时间。没有插入推测动作。右上角 I、M、R、T 是食指、中指、无名指和拇指在控制采样时刻的接触位。底部接触变化和末段握持连续拍数右边是该项最低要求。

**单个动作片段、单次考试、连续合格是三件事。** 顶部显示这个保存点全部 64 例的结论。画面左上角是所选场景的结论。每个保存点还要与相邻一次考试共同判定是否交付。这三对按已知失败原因挑选，不能估算出现概率。

| 视频窗口 | 对照输入 | 为什么值得看 |
|---|---|---|
| 0–5 秒 | 2693225，面板 2，案例 15。448 对 512 轮 | 都成功 57/64。前者有 3 次掉落，选中案例 1.15 s 掉落，仅转动约 19.0°。后者零掉落、选中案例转过 186.9°。第 512 轮单次达标，但未取得相邻两次通过 |
| 5–10 秒 | 2693205，面板 1，案例 8。384 对 512 轮 | 同一场景从转动 189.8° 退到 67.2°，均未掉落。全部 64 例从成功 35 次降到 21 次。保持住物体和学会旋转须分开 |
| 10–15 秒 | 2693222，面板 2，案例 7。384 对 512 轮 | 两次全体成绩都达标。选中案例虽然从 308.0° 增至 363.6°，末段只连续握持 6 拍，低于要求的 10 拍，故右侧单例失败。转角按有支撑时的有符号转角求和，不能用最后一个姿态反推 |

重跑六个检查点的两套 32 例面板，共 384 条场景记录。全部逐例及汇总字段都与原始签收匹配，仅排除耗时。重新从保存的状态核对转角、掉落、指尖集合和末段握持。FFprobe 核对 300 帧、20 Hz、15 秒。GitHub 的 MP4 和 NumPy 位姿包逐字节读回。图像用于诊断，正式控制仍看原裁判，不能把换指位抖动当作经过证实的独立手指技能。

## 同一场景的第二个问题

预先固定继续检查本页三个身份、两套评测中相同的编号和同一场景。保持原始排序，均取 512 轮，在[第一批共享六份](handshare26.md)和[新一批共享六份](palm27.md)间比较 5 ms 与 2 ms 训练。第一批使用原始学习器，第二批用通过两序短测的梯度图。两边输入、控制时钟和 1 ms 原生评分需要逐项验证。若某批未能完成或不能重现，不改挑其他成功身份。该检查和六份布局内的执行复现分开。

[逐场景统计](../tools/rf_handshift27.py)按原身份、评测场景种子和场景编号匹配全部五个保存点。每个时点 768 对，按掉落、越限、支撑转角、接触集合变化、末段保持的顺序找第一项未通过条件，同时保留实际掉落和越限频数。以每组 6 份策略为单位在组内重抽，重复测验和 64 个场景不增加训练身份。三对视频只为检查具体物理行为。

~~~sh
python -B tools/rf_handshift27.py INPUT NEW-SCENES.json
CUDA_VISIBLE_DEVICES=-1 python -B tools/rf_pairvideo27.py step INPUT/handshare26 INPUT/palm27 NEW-POSES
CUDA_VISIBLE_DEVICES=-1 python -B tools/rf_pairvideo27.py render DATA MESH NEW-POSES NEW-VIDEO
~~~

## 重放方法

按 [原版环境](handoff.md)用现有的 4.2.0 手部环境和模型，不借助 GPU。SOURCE 是已核验解压后的 handshare26。DATA 是 data/hand26，MESH 是与 [visual.json](../data/hand26/visual.json) 匹配的原显示网格目录。记录和渲染各用一个新的路径。若直接使用已发布的位姿，把文件放在独立的重放目录，命名为 poses.npz，同目录用 [video.json](../data/review27/video.json) 作为 pairs.json 即可跳过 record。

~~~sh
CUDA_VISIBLE_DEVICES=-1 python -B tools/rf_pairvideo27.py record SOURCE PAIRS
CUDA_VISIBLE_DEVICES=-1 MUJOCO_GL=osmesa LP_NUM_THREADS=2 python -B tools/rf_pairvideo27.py render DATA MESH PAIRS OUTPUT
~~~

复算看策略网络摘要、每个场景和逐帧数组。不同的 FFmpeg、OpenGL 和字体版本不要求压缩出完全相同的视频文件。
