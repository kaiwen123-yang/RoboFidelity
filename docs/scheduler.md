# 先在策略内分配精度，再按模型合批

[参考实现](../robofidelity/scheduler.py) · [单元测试](../tests/test_scheduler.py)

## 这份实现回答什么

在固定风险分数、固定每策略预算和固定局部世界编号下，其他策略的增删、重排、风险变化或本次执行批宽的改变，能否抢走目标策略的精算名额？这里的 CPU 参考实现把名额预先分给每个策略，能够在调度层排除这种竞争。调用者提供风险分数和计算函数。

Python 3.10 及以上即可运行，以下命令从项目根目录执行，仅使用标准库。

~~~sh
python -B -m robofidelity.scheduler
python -B -m unittest discover -s tests -p test_scheduler.py -v
~~~

演示中的计算函数原样返回世界编号，下面是可复算的反例。A 和 B 都有两个世界，合计精算两个，A 的输入始终不变。

| 情形 | A 的风险 | B 的风险 | 全卡前两名 | 每策略各一名 |
|---|---|---|---|---|
| 初始 | 3、1 | 2、0 | A0、B0 | A0、B0 |
| 只提高 B 的风险 | 3、1 | 5、4 | B0、B1 | A0、B0 |

演示输出的 `global_A` 为 `[[0], []]`，`per_policy_A` 为 `[[0], [0]]`。两种规则使用同样数量的名额。这个反例说明全卡排名可能改变 A 的选择。各策略独立分配并不保证全卡总误差最小。

## 最小可运行示例

~~~python
from robofidelity.scheduler import PolicyBudget, RetryFine, Scheduler

a = PolicyBudget("A", "go2", world_count=3, fine_quota=1)
b = PolicyBudget("B", "arm", world_count=2, fine_quota=1)
s = Scheduler([a, b], actions_per_update=1)
risks = [("B", 1, 2.0), ("A", 2, 0.3), ("A", 1, 0.3),
         ("B", 0, 0.1), ("A", 0, 0.2)]
# 用标量模拟动作开始时的快照，仅用于验证数据流。
before = {(pid, wid): wid + 10 for pid, wid, _ in risks}

def solve(batch):
    for key in reversed(batch.keys):
        if batch.precision == "coarse" and key == ("A", 2):
            yield key, RetryFine("iteration limit")
        else:
            yield key, before[key] + 1

print(s.plan(risks, max_batch_size=2))
out = s.step(risks, solve, max_batch_size=2)
assert [x.value for x in out["A"]] == [11, 12, 13]
assert [x.planned for x in out["A"]] == ["coarse", "fine", "coarse"]
assert [x.used for x in out["A"]] == ["coarse", "fine", "fine"]
assert out["A"][2].fallback_reason == "iteration limit"

# 生产集成时，调用方应先完成本轮学习更新。
s.commit_update()
records = s.checkpoints()  # 每个键对应可单独写入文件的 JSON 字符串
next_group = Scheduler.resume([records["A"]])  # 本次只有 A 继续
assert next_group.completed_updates == 1
only_a = [row for row in risks if row[0] == "A"]
assert next_group.step(only_a, solve, max_batch_size=1)["A"] == out["A"]
~~~

## 算法及约束

1. **标识。** `policy_id` 是这份独立训练的唯一字符串。建议包含实验、处理和种子，并固定字符编码。相同种子的不同奖励实验仍需不同 ID。`world_id` 必须是本策略内从 0 到 `world_count - 1` 的整数，随执行槽位变更而保持不变。每次提供所有策略的所有世界，重复、缺失、越界及未知策略都会被拒绝。
2. **局部选择。** 对策略 $i$ 的 $n_i$ 个世界，将有限实数风险转换为 binary64，按风险降序、局部 ID 升序取前 $k_i$ 个。允许 $k_i=0$ 或 $n_i$。不使用近似相等阈值。浮点相邻值按其实际大小比较，正负零按同分处理。拒绝 NaN、无穷值、布尔值和非数值。风险由上游给定，需固定特征、版本和计算顺序；风险本身发生微小变化时，排名边界附近的决策仍可能翻转。
3. **执行。** `plan` 无副作用，返回一组不可变 `Batch`。每个桶只含一个模型和一种精度。按模型、精度、策略 ID 和局部 ID 排列，依 `max_batch_size` 稳定切块。末批保留实际长度。模型名必须标识兼容的场景、张量形状和求解配置。真正的设备实现还须隔离设备、数值栈和缓冲区。
4. **恢复。** 每个 `solve(batch)` 返回若干 `((policy_id, world_id), value)`，完成顺序可变。当前批次的结果必须逐个对应，无重复、缺失和跨桶串线。`step` 返回按策略 ID 索引的元组，元组下标就是局部世界 ID。`Result` 同时保留请求精度、实际精度和回退原因。
5. **失败回退。** 粗算失败时由求解器包装层返回 `RetryFine(reason)`。只将该世界从同一份动作前快照重新计算一次，不挤占其他世界的原定配额。成功的回退意味着多做了一次粗算和一次精算，总成本必须计入实测。精算仍失败则抛错，调度时钟不会推进。严格预算场景需要预留独立回退额度，此处没有硬成本上限。调用方负责检验结果数值与求解器告警；普通 Python 结果对象由调度器原样转交。
6. **提交。** 每次 `step` 成功增加一个动作计数。达到 `actions_per_update`（默认 32）后，必须由调用者完成更新并显式调用 `commit_update`。仅初始或已提交边界允许 `checkpoints`。每条 JSON 记录包括模式版本、比较规则、身份、模型、世界数、配额、动作数和已完成更新号。`resume` 可取任意记录子集，也可合并来自不同组的记录，要求更新号及每轮动作数相同、身份唯一。批宽属于本次执行条件，不写入记录。

对同一世界集合，局部精算集合满足

$$
F_i=\operatorname{TopK}_{k_i}\{(-r_{iw},w)\}_{w=0}^{n_i-1},
$$

其中 TopK 取字典序最小的前 $k_i$ 项。表达式只包含本策略的数据，执行器的分组发生在集合确定之后，因而改变伙伴不会改变 $F_i$。回退是否一致还取决于每个世界的求解器失败判据能否独立复现。总世界数 $N$ 下，这个参考实现采用全排序，最坏时间为 $O(N\log N)$，额外空间为 $O(N)$。

## 证据边界

单元测试覆盖七个世界的 5,040 种输入顺序、异构模型、交换伙伴、批宽与尾批、精确并列及相邻浮点数、无效输入、乱序输出、单世界回退、更新边界与重组。验证范围为调度选择、结果身份和元数据。实现为同步单调用方设计。计算函数必须只读不可变快照，失败时调度器无法回滚外部副作用。

这里未运行 GPU、接触仿真或 PPO，无法由这些测试推出训练提速、物理正确、学习收敛或跨布局权重相同。完整迁移还需另行保存机器人积分状态、热启动、控制与外力、传感历史、回合编号、精度预测器、动作噪声、网络、优化器与其他所有影响后续动作的状态，并用相同边界标识绑定。下一步可在相同求解器与工作量下分别验证独立执行、全卡竞争和局部配额，记录首个精度分歧点、回退率、搬运与同步时间、更新偏差和达到同一外部任务标准的 GPU 时间。
