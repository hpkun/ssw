# SSW：S-D-I-T 动态重构阶段 1 原型

本项目研究空中作战分布式杀伤网的动态重构。当前阶段实现目标—感知（S）—决策（D）—打击影响（I）—目标（T）的单跳有向闭合链、同预算空战架构、扰动、五种参考策略，以及逐链生效的 BBM/MBB 仿真。此处的参数为可复现的合成等级参数，不代表真实装备性能。

## 模块

| 文件 | 职责 |
|---|---|
| `models.py` | 不可变平台、功能资源、连接、目标、分配、扰动 |
| `topology.py` | 四组 0/1 矩阵、D 层稀疏索引、闭合链计数 |
| `validation.py` | 部分分配及全局并发容量的统一合法性检查 |
| `air_combat.py` | 200 km × 200 km 编组、四种同预算架构、扰动 |
| `policies.py` | 冻结、局部近邻、局部少改绑、协调 BBM/MBB |
| `simulation.py` | 逐链生效、容量安全切换、多波抢占、精确服务轨迹 |
| `scenarios.py` | 可手算的满载瓶颈腾挪案例 |

`generate_air_combat_architectures(500, seed=42)` 生成四种共享平台坐标与目标的架构。每种含 500 平台、1500 功能资源、400 目标、3000 条启用单跳有向边。每 10 平台固定有 10 个 S、10 个 D、10 个 I；总容量分别为 14、15、14。`verify_equal_budget` 检查同预算与物理半径约束。

`build_topology` 返回 `B_TS/B_SD/B_DI/B_IT`。矩阵只读；`candidate_chain_counts()` 使用预计算桥接结果，因此查询不展开三元候选。`validate_assignments` 允许部分目标未配置，但拒绝失效资源、未闭合链和联合容量超限。

仿真结果 `SimulationResult.trajectories` 保存每个目标覆盖 `[0,H]` 的分段常数服务区间，`activated_rebinds` 保存实际生效事件及逐槽位改变，`capacity_snapshots` 用于通道占用审计。`planning_ms` 是算法墙钟耗时记录；仿真决策时延来自 `ReconfigDelayConfig`，不受墙钟波动驱动。`FrozenBaseline` 保持受扰后仍合法的链；局部策略不调整正常链；协调策略允许深度不超过 2 的正常链腾挪。MBB 仅在有空闲新通道缓冲时保持旧链连续服务，否则按 BBM 切换。

## 运行

所有 Python 命令均在 `ssw` Conda 环境执行：

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
conda run --no-capture-output -n ssw python examples/stage1_sdit_check.py
```

示例只打印四构型矩阵性能与五策略单波、双波冒烟数据，不写盘。测试包括矩阵精确对拍、100/500 节点同预算、确定性瓶颈腾挪、BBM/MBB 服务连续性、预算限制、多波抢占及容量审计。

## 当前边界

阶段 1 使用直接单跳有向连接与同宿主天然协作；不建模真实通信协议、弹药消耗或连续飞行动力学。目标等权，功能资源为整数并发通道。候选规划有有界扫描，协调策略是参考启发式，不能当成全局最优证明。阶段 2 的评价指标、流匹配恢复上限和主分尚未实现；阶段 3 的正式统计实验与图表也尚未实现。
