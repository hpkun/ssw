# 丁伟等（2026）补网算法的 SDIT 适配实验

## 本地 G/P/TM 预实验脚本

在项目根目录的 PowerShell 中执行以下命令；本仓库只提供脚本，不自动启动 15 次预实验：

```powershell
.\scripts\run_reconstruction_algorithm_pilot.ps1
```

固定参数为 `experiment=compare`、`nodes=136`、`network_seed=1001`、`scenario_seed=901`、`runs=5`、`population=40`、`generations=30`、`candidate_limit=256`、`horizon=120`，使用 `conda run --no-capture-output -n ssw`。实验只含 G、P、TM，各运行 5 次，共 15 次；现有 runner 使用 `network_seed*1000000 + scenario_seed*100 + repeat` 生成算法种子，三种算法共用案例和 `PATCH_DI` 场景。输出固定为 `outputs/reconstruction_algorithm/pilot_compare_136_n40_g30_r5_v1/`；目录名中的 `v1` 是这次预实验脚本配置版本，案例环境仍为 `air_combat_v2`。

首次运行要求输出目录不存在。中断后仅在原目录已存在 `parameters.json` 和 `pilot_run_config.json`，且配置完全一致时续跑：

```powershell
.\scripts\run_reconstruction_algorithm_pilot.ps1 -Resume
```

脚本调用现有 `paper_patching_experiments.py`，由入口执行独立验证和绘图；每次调用另存 `pilot_*.log`。结束时脚本检查 15 条 Pareto 记录和汇总行、每算法 5 个不同重复编号、算法种子、共享故障对象、非空前沿、共同经验参考前沿及候选统计字段，并报告文件数和总大小。预期保留 `parameters.json`、`case.json`、`scenario.json`、`candidate_stats.csv`、`pareto_fronts.json`、`reference_front.json`、`run_summary.csv`、`convergence.csv`、`metrics_summary.csv`、`representative_solutions.json`、`execution_traces/`、`figures/`、配置和日志。若 Python、独立验证或结果检查失败，脚本报错并保留日志与配置，不报告成功。

若首次调用在写出 `parameters.json` 之前失败，脚本按要求拒绝 `-Resume`；先查看日志，再由用户处理该次新建的不完整目录后重新首次运行。脚本不会自动删除或覆盖目录。

`run_summary.csv` 的 HV/IGD 使用三种算法保存的最终前沿构成的共同**经验**参考前沿，并非真实 Pareto 前沿。`candidate_stats.csv` 的 `candidate_count` 是完整枚举数量，`retained_count` 是候选保留数，`sampled` 标识 G 全局候选是否采样；`deadline_exceeded` 和 `deadline_constraint_active` 用于判断 500/800/1200 相对时延阈值是否实际过滤候选。阈值尚未做现实时间量纲校准；若无超时，不应推断时限约束改善了算法结果。

此方向研究 D/I 同时失效后的多目标局部补网。修复区按原始初始拓扑跳数、同类型功能相似度与空间距离筛选；转换矩阵引导原路径继承、种群初始化和定向变异；局部 CL1–CL7 候选由 NSGA-III 搜索。B 的目标为最大 TR、最小 RC、最小 TD；HV、IGD、TRR、ARC、ATD 用于跨运行比较。`P(t)`、实际事件成本和操作时间仅是代表方案执行诊断，不参与 Pareto 排序或第三章 Q/Rb/Er 评价。

默认使用公共 `air_combat_v2` 环境。12 组资源启用成本进入节点级 `activation_cost`，RC 对所用资源去重计费；3 组目标的 `recovery_priority` 主实验均为 1，威胁度仅作元数据。目标时限依类别为 500/800/1200 相对时延单位，候选过滤与 TD 目标共用路径时延公式 `Σ(5 + 0.02 × 边距)`。`candidate_stats.csv` 记录过滤前可运行候选的时延 P50/P90/P95/最大值、超时数、保留数和约束是否激活；若全部满足，激活标记为 false。TD 与第三章操作重构时间 Tr 分别记录。

### 目标时限有效性诊断

使用独立的 136 节点、网络种子 1001、场景种子 901、TM 半径 2、单次小种群短实验读取 `candidate_stats.csv`。下表为每个受影响目标类别在 CL1–CL7 各行上的时延统计范围，单位均为**相对时延**；保留数是这些行的候选数量之和，并非独立运行次数。

| 目标类别 | 时限 | P50 范围 | P90 范围 | P95 范围 | 最大值范围 | 超时数 | 保留数 | 约束激活 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 高价值目标 | 500 | 24.10–41.96 | 24.67–42.91 | 24.90–43.13 | 25.22–43.85 | 0 | 3763 | 否 |
| 有人机目标 | 800 | 24.04–41.64 | 24.57–42.57 | 24.89–42.81 | 25.26–43.92 | 0 | 42360 | 否 |
| 无人机目标 | 1200 | 24.44–42.08 | 24.93–43.04 | 24.98–43.29 | 25.01–44.07 | 0 | 2949 | 否 |

本次短实验的三个目标类别均未发生候选过滤。现有时限属于宽松的相对时延阈值，尚未经过现实时间量纲校准；不能据此宣称时限约束改善了算法结果，也不为制造过滤效果调整阈值。此诊断仅覆盖一个网络和场景种子，正式结论仍需后续预实验。

`parameters.json` 和 `case.json` 保存完整环境配置及逐目标属性，协议签名含环境与实现哈希。`PATCH_DI` 场景仍按原规则选择 D/I 节点；场景元数据把 D 标记为硬毁伤、I 标记为功能压制，两者在当前二值状态中都表现为节点不可用。历史输出不得与 v2 结果合并或续跑。

`G` 使用全局候选样本加全部局部候选；`P` 和 `TM` 使用相同局部候选。`A1=P`、`A4=TM`，`A2` 只启用引导初始化，`A3` 只启用定向变异；半径实验用 R=1/2/3/4，其中 R=2 复用 TM。完整协议为八种配置各 20 次，共 160 次优化运行。G 默认每目标每类型保留 256 个高效能与蓄水池样本，属于显式近似。HV/IGD 的参考前沿是所有保存的最终前沿构成的共同经验前沿，并非真实 Pareto 前沿。

```powershell
conda run --no-capture-output -n ssw python examples/reconstruction_algorithm/paper_patching.py --nodes 136 --seed 1001 --scenario-seed 901 --output outputs/reconstruction_algorithm/single.json
conda run --no-capture-output -n ssw python examples/reconstruction_algorithm/paper_patching_experiments.py --experiment compare --nodes 68 --runs 2 --population 12 --generations 3 --candidate-limit 32 --output outputs/reconstruction_algorithm/smoke
conda run --no-capture-output -n ssw python examples/reconstruction_algorithm/paper_patching_candidate_sensitivity.py --nodes 136 --limits 128 256 512 --output outputs/reconstruction_algorithm/candidate_sensitivity.csv
conda run --no-capture-output -n ssw python examples/reconstruction_algorithm/paper_patching_experiments.py --experiment all --nodes 136 --network-seed 1001 --scenario-seed 901 --runs 20 --population 100 --generations 300 --candidate-limit 256 --output outputs/reconstruction_algorithm/main
```

完整入口结束时重算场景、目标和 HV/IGD，并从落盘文件绘图。绘图与验证现有新目录的命令：

```powershell
conda run --no-capture-output -n ssw python examples/reconstruction_algorithm/paper_patching_experiments.py --plots-only --output outputs/reconstruction_algorithm/main
```

论文原始多功能装备数据、相似度特征和替代置信度权重未给出。本实现采用 SDIT 单功能节点与合成能力比、距离代理量，不能把数值与论文表格直接等同。优化 RC/TD 与实际事件成本/操作时间是不同口径。此前完成的 136 节点 160 次实验保存在 `outputs/reconstruction_algorithm/paper_patching_experiments/`，文件内容和运行签名均未修改；新代码的实现哈希已变化，不应在该历史目录续跑。历史路径见 `outputs/migration_manifest.json`。
