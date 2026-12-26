# 来源、归属与数据边界

- RoboFidelity 独立保存学习质量与物理计算研究。项目源自同一项目所有者的 [kaiwen123-yang/MCP-RL](https://github.com/kaiwen123-yang/MCP-RL)。各文件原始 Git blob、SHA-256、来源提交和研究批次见 [data/sources.json](data/sources.json)。项目尚未另行指定全仓库开源许可。下列上游许可各自适用于相应部分。
- [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp/tree/v4.0.0) 的相关数值表达与改写保留原注记。包括 [v3_solver.py](scripts/p08/v3_solver.py) 的 Newton 判据等。Copyright 2025 The Newton Developers。[Apache 2.0 原文](docs/third-party/mjwarp-LICENSE.txt)。本项目的行序、锥归约、融合、静态资格推算及诊断为研究实现。没有将未合并的上游补丁作为项目独创成果。
- Go2 模型资源取自 [Unitree Robotics 的 unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/assets/robots/unitree_go2/xmls)，固定提交 1425b15f73bd4095f0df53709d7c389c3eb9e790。[上游许可证](docs/third-party/unitree-LICENCE.txt)。输入包附许可证及说明。16 个 OBJ 逐一与上游 Git blob 对照。G1-project-go2.xml 是原项目适配的 Go2 研究模型，名称中出现 G1 也不代表它是人形 G1。文件保存历史资产引用，读取时重映射路径并按原实验移除传感器块。Humanoid 来自安装的 MJWarp 测试数据。
- 两份 8011 权重仅作为受控仿真分析输入，按原项目[已登记的训练身份和摘要](results/terrain_memory/p08/acceleration_v2/weights.json)核对。输入面板是基于原项目本地实验计算的数值记录。它们不构成硬件控制资格。
- 论文与外部系统数据在相关章节链接到原始论文、仓库和官方记录。未随仓库分发第三方论文全文。原系统的部署地址标识、目录和工单格式仅在历史原件中具有含义，项目不携带登录凭据。

- LEAP Hand 三份 XML 来自 [Google DeepMind MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground/tree/f295d3dd9d63c4f32fa79abc0a7e11e0da05c0a4/rss2025/mujoco_playground/_src/manipulation/leap_hand/xmls)，保留[上游 Apache 2.0 许可](data/hand26/LICENSE)。RoboFidelity 删除了未参与物理的视觉网格和纹理，调整 XML 排版。原始与派生摘要及移除项见[清单](data/hand26/manifest.json)。未引入上游训练策略、纹理或视觉网格。

- 诊断视频的视觉几何来自 [MuJoCo Menagerie 的 LEAP Hand](https://github.com/google-deepmind/mujoco_menagerie/tree/a1fdbbd299fac0ac63c22b273f7eda270aed728b/leap_hand)，Copyright 2023 Ananye Agarwal，[许可原文](data/hand26/menagerie-LICENSE.txt)。支架与装配采用上述 Playground 固定版本。渲染仅恢复视觉几何，增加方块面标记、调整外观与照明。模型名称、版本和对象标识见[视觉输入清单](data/hand26/visual.json)。训练与独立评分没有加载展示用网格。
