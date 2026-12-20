# 丁伟等（2026）补网算法的 SDIT 适配实验

此方向研究 D/I 同时失效后的多目标局部补网。修复区按原始初始拓扑跳数、同类型功能相似度与空间距离筛选；转换矩阵引导原路径继承、种群初始化和定向变异；局部 CL1–CL7 候选由 NSGA-III 搜索。B 的目标为最大 TR、最小 RC、最小 TD；HV、IGD、TRR、ARC、ATD 用于跨运行比较。`P(t)`、实际事件成本和操作时间仅是代表方案执行诊断，不参与 Pareto 排序或第三章 Q/Rb/Er 评价。

默认使用公共 `air_combat_v2` 环境。12 组资源启用成本进入节点级 `activation_cost`，RC 对所用资源去重计费；3 组目标的 `recovery_priority` 主实验均为 1，威胁度仅作元数据。目标时限依类别为 500/800/1200 相对时延单位，候选过滤与 TD 目标共用路径时延公式 `Σ(5 + 0.02 × 边距)`。`candidate_stats.csv` 记录过滤前可运行候选的时延 P50/P90/P95/最大值、超时数、保留数和约束是否激活；若全部满足，激活标记为 false。TD 与第三章操作重构时间 Tr 分别记录。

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
