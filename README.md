# 分布式功能网络动态重构评估原型

本项目是小规模动态重构能力评价原型。网络由装备节点、S（感知）/D（决策）/A（执行）功能资源、有向连接和固定的 S→D→A 任务构成。第二阶段增加多场景统计；阶段 3A 增加 20 项指标与三策略对照；阶段 3B 增加连续多波次损毁、在途方案复核和跨波保持评估。

## 结构

| 路径 | 职责 |
| --- | --- |
| `src/ssw/models.py` | 不可变的网络、资源、任务、配置与扰动模型 |
| `src/ssw/validation.py` | 统一配置合法性检查，区分部分配置一致性与完整有效性 |
| `src/ssw/feasibility.py` | 小规模回溯搜索，返回 FEASIBLE/INFEASIBLE/UNKNOWN |
| `src/ssw/policies.py` | 不重构、First Fit 与有限单步腾挪参考机制 |
| `src/ssw/simulation.py` | 单波次与独立的多波次因果离散事件仿真 |
| `src/ssw/metrics.py` | 单场景与多场景指标 |
| `src/ssw/indicators.py` | 阶段 3A 的 A1～D5 共 20 项指标及外层策略计时 |
| `src/ssw/scenarios.py` | 第一阶段案例与固定三任务场景集 |
| `src/ssw/reporting.py` | 独立运行、审计日志及 JSON/CSV 导出 |
| `src/ssw/plotting.py` | 可选的无界面阶跃图与汇总图 |
| `examples/` | 第一阶段及多场景演示 |
| `tests/` | pytest 自动化测试 |

## 环境与运行

需要 Python 3.10 及以上版本、pytest。绘图需要 matplotlib；缺失时仍可导出数据文件，并在返回结果中记录警告。本工作区已有 `ssw` Conda 环境。若需从零创建，可运行 `conda env create -f environment.yml`。

在项目根目录的 PowerShell 中运行：

```powershell
conda run --no-capture-output -n ssw python examples/small_demo.py
conda run --no-capture-output -n ssw python examples/stage2_demo.py
conda run --no-capture-output -n ssw python examples/stage3a_demo.py
conda run --no-capture-output -n ssw python examples/stage3b_demo.py
conda run --no-capture-output -n ssw python -m pytest -v
```

也可以安装为包：`conda run --no-capture-output -n ssw python -m pip install -e .`。示例脚本无需安装包。

四个演示脚本默认把结果保存到 `outputs/<时间戳>_<实验名>/` 并生成图。可使用 `--output-dir 路径` 指定结果根目录、`--no-plot` 仅保存数据、`--no-save` 仅在终端显示。`outputs/` 已列入 `.gitignore`，同秒重复运行会使用 `_01` 等后缀，不覆盖旧结果。

第一、二阶段实验目录包含 `run_meta.json`、`run.log`、`summary.json`、`scenario_metrics.csv`、`timelines.csv`、`assignments_diff.csv`。阶段 3A 对照目录包含 `run_meta.json`、`run.log`、`indicators_20.json`、`indicators_20.csv`、`policy_scenario_metrics.csv`；启用绘图时另有 `figures/fig4_policy_comparison` 与 `fig5_gain_vs_cost` 的 PNG/SVG 文件。CSV 使用 UTF-8 BOM 便于 Windows Excel 打开。绘图仅在外层调用时导入 matplotlib；仿真与指标函数仍无文件副作用。

阶段 3B 使用 `DisturbanceWave` 定义严格递增的连续损毁；新波到达时先施加扰动，再复核单个在途方案，必要时取消并重规划。`stage3b_demo.py` 比较四个固定场景的三策略轨迹、波后恢复比例与跨波功能链保持率。其独立结果目录包含 `multi_wave_summary.json`、`multi_wave_metrics.csv`、`multi_wave_waves.csv`、`multi_wave_timelines.csv`，以及图 6/7 的 PNG/SVG 文件。无有效跨波转移时保持率为 `None`；多波次净韧性增益允许为负。策略耗时只在外层测量。

## 固定案例与评价定义

初始 T1 使用 `R_S1→R_D1→R_A1`，T2 使用 `R_S2→R_D2→R_A2`。在 0 秒使 `R_S1` 失效；`R_S3` 位于 N7，N7→N2 有向连接允许它接替 T1 的感知环节。策略决策耗时 1 秒，配置转换再耗时 1 秒。两任务权重均为 1，观察期为 10 秒；前 2 秒 Q=0.5，随后 Q=1，因此 R_rec=0.9；不重构时 R_no=0.5，ΔR=0.4。

F 使用独立回溯搜索，按可用资源和启用有向连接枚举候选，不预存资源笛卡尔积。预算耗尽且未穷尽候选时结果为 UNKNOWN，不能解释成不可行。Q(t) 为固定任务集合上的权重加权二值满足度，仿真记录中的任务状态为只读映射；R 按事件间分段恒定状态积分。

## 第二阶段评价口径

`Disturbance` 可指定失效资源、节点和有向连接；每次仿真只施加一个扰动对象。`ValidationResult.consistent` 允许省略任务，但要求所有已绑定任务自身合法且合计容量不超限；`valid` 还要求全部任务均满足。未分配任务始终留在 Q(t) 分母中，不占容量；已绑定任务即使失效仍占其绑定资源容量。First Fit 先解除受扰任务绑定，再按任务 ID 修复，且不主动改变未受扰任务。

`ρ_aff` 是扰动瞬间受影响任务的加权恢复比例，无受扰任务时抛出 `ValueError`。`Y` 只在主动配置生效、全部任务恢复并满足 `T_max` 时为真。部分恢复可使 `ρ_aff > 0` 且 `Y=False`。`T_rec` 仅记录时限内的有效主动恢复，包括部分恢复；超时返回 `None`。`T_max` 只约束成功口径，不截断实际 Q(t) 或观察期 H 内的积分。

固定三任务场景集覆盖资源、节点、有向连接失效和双任务受扰后仅恢复一项的情况。批量统计按场景等权，潜在可行率给出 `[K_feasible/K, (K_feasible+K_unknown)/K]`，完整实际恢复率为 `P_act`；平均重构时间仅对时限内有效恢复事件计算，无此类事件时为 `None`。批量输入为空或场景未影响任何任务时抛出 `ValueError`。

## 当前边界

阶段 3A 的固定六场景共用 12 节点、15 资源、4 任务网络。`PrioritySwapReconfiguration` 按任务权重修复，必要时最多腾挪指定数量的健康任务；它和 First Fit 都不保证找到所有客观可行的方案。`stage3a_demo.py` 输出 A1～D5 指标、逐场景追溯 CSV 和同量纲对比图。A1 另报上界及未知率；不适用值为 JSON `null`、CSV 空单元格。C4 仅统计时限内有效恢复，须与 B1/B2 联读；D2 仅衡量配置是否保持。D5 是外层计时代理的实际运行耗时，跨运行不保证逐位相同。

多波次仿真只支持累积损毁和单个在途方案，尚无自动维修复活、并发调度或新任务链。任务仍固定为 S→D→A，决策和配置转换耗时为预设值。精确回溯仅用于小网络，预算可限制搜索。尚未实现 500 节点实验、蒙特卡洛、复杂优化、三维可视化、飞行运动学、真实通信协议、弹药消耗或体系结构自动优化。

后续可加入多时刻扰动与节点恢复、更多任务约束及规模扩展；这些均不属于当前实现。
