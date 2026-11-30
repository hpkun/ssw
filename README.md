# 分布式功能网络动态重构评估原型

本项目是第一阶段的小规模研究原型。网络由装备节点、S（感知）/D（决策）/A（执行）功能资源、有向连接和固定的 S→D→A 任务构成。每项任务显式绑定三个资源。统一校验器检查资源类型、节点与资源状态、连接方向，以及所有任务合计后的容量。

## 结构

| 路径 | 职责 |
| --- | --- |
| `src/ssw/models.py` | 不可变的网络、资源、任务与配置模型 |
| `src/ssw/validation.py` | 统一配置合法性检查 |
| `src/ssw/feasibility.py` | 小规模回溯搜索，返回 FEASIBLE/INFEASIBLE/UNKNOWN |
| `src/ssw/policies.py` | 不重构及确定性的 First Fit 参考机制 |
| `src/ssw/simulation.py` | 扰动、决策和配置生效的离散事件仿真 |
| `src/ssw/metrics.py` | F、Y、T_rec、Q(t)、R 与 ΔR |
| `src/ssw/scenarios.py` | 固定 8 节点、12 资源、2 任务案例 |
| `examples/small_demo.py` | 运行结果展示 |
| `tests/` | pytest 自动化测试 |

## 环境与运行

需要 Python 3.10 及以上版本、pytest。本工作区已有 `ssw` Conda 环境。若需从零创建，可运行 `conda env create -f environment.yml`。

在项目根目录的 PowerShell 中运行：

```powershell
conda run --no-capture-output -n ssw python examples/small_demo.py
conda run --no-capture-output -n ssw python -m pytest -q
```

也可以安装为包：`conda run --no-capture-output -n ssw python -m pip install -e .`。示例脚本无需安装包。

## 固定案例与评价定义

初始 T1 使用 `R_S1→R_D1→R_A1`，T2 使用 `R_S2→R_D2→R_A2`。在 0 秒使 `R_S1` 失效；`R_S3` 位于 N7，N7→N2 有向连接允许它接替 T1 的感知环节。策略决策耗时 1 秒，配置转换再耗时 1 秒。两任务权重均为 1，观察期为 10 秒；前 2 秒 Q=0.5，随后 Q=1，因此 R_rec=0.9；不重构时 R_no=0.5，ΔR=0.4。

F 使用独立回溯搜索，按需生成候选配置，不预存资源笛卡尔积。预算耗尽且未穷尽候选时结果为 UNKNOWN，不能解释成不可行。Y 仅在主动配置变化实际生效并恢复扰动中断的任务后为真。Q(t) 为任务权重加权的二值满足度，仿真记录中的任务状态为只读映射；R 按事件间分段恒定状态积分。

## 当前边界

仅支持一次指定资源失效、固定 S→D→A 任务与预设决策/转换耗时。First Fit 是确定性参考机制，无法保证找到所有客观可行的联合重排。精确回溯仅用于小网络，预算可限制搜索。尚未实现 20 项完整指标、500 节点实验、蒙特卡洛、复杂优化、三维可视化、飞行运动学、真实通信协议、弹药消耗或体系结构自动优化。

下一阶段可加入多时刻扰动与节点恢复、更多任务约束、策略比较及搜索剪枝，再按明确的计算预算扩展规模。
