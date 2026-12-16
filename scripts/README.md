# 继承的 V3 研究代码

本目录保留 [MCP-RL 冻结源](https://github.com/kaiwen123-yang/MCP-RL/tree/3ae68421af29ebf2884a30bfa7b9813e993b8c2c/scripts) 中 V3、此前的加速对照和复现依赖。离线复核脚本 v3_paper_check.py 来自后续的 [7fbcb3a48](https://github.com/kaiwen123-yang/MCP-RL/commit/7fbcb3a48727e69b28033416f4b096cb395d8304)。每个源文件的 Git 对象由 [sources.json](../data/sources.json) 记录。

- 物理路径见 [约束排序](p08/v3_order.py)、[锥矩阵](p08/v3_reduce.py)、[优化实验](p08/v3_solver.py)、[融合内核](p08/v3_fusion.py)。
- 多学习器路径见 [共享仿真](p08/v2_batch.py)、[训练循环](p08/fast_vector.py)、[CUDA Graph](p08/v3_many.py)。
- 诊断与证据见 [子步定位](p08/v3_first.py)、[性能分析](p08/v3_profile.py)、[一致性](p08/v3_validate.py)、[计时](p08/v3_wave.py)、[签名](p08/v3_worker.py)。
- 旧环境调度器只供审查，不要作为新仓库的服务入口。其外部部署目录、其他任务及发布模块在原项目。部分源码以文件摘要锁定，统一换行、重排或格式化代码会破坏复现。

新研究代码见 [robofidelity](../robofidelity/) 与 [tools](../tools/)。从 [复现说明](../docs/reproduce.md) 开始。
