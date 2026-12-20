# SDIT 异构杀伤网：第二章建模与第三章评价原型

本项目按第二章 SDIT 建模方案实现合成、离线的网络与动态状态模型，并按《第三章 基于任务效能的杀伤网重构能力评估技术方案》计算任务效能、恢复过程指标和综合评分。节点分为感知 S、决策 D、作用 I 和目标 T；七类有向关系与 CL1–CL7 作战循环共享一套数据结构。第三章评价层只读取第二章状态与事件，不生成网络或重构方案。

## 安装与运行

工作区所有 Python 命令使用 `ssw` Conda 环境：

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
conda run --no-capture-output -n ssw python examples/chapter2_demo.py
conda run --no-capture-output -n ssw python examples/chapter3_demo.py
```

第二章示例在 `outputs/chapter2_demo/seed42.json` 保存版本化数据，并立即读取校验。可用 `--seed` 与 `--output` 指定种子及保存路径。所有参数集中在 [parameters.py](src/ssw/parameters.py)；默认节点数为 `S=27, D=13, I=18, T=10`，即 68 节点。首个样本沿用输入种子；重新生成样本时使用带请求种子和尝试编号的独立标签，避免 `seed+attempt` 与另一个实验种子重合。示例中的节点、边、循环和成本统计均由当前运行数据计算。循环数量达到查询上限时以 `+` 标识截断。

## 代码结构与章节对应

| 模块 | 第二章内容 | 主要对象或接口 |
|---|---|---|
| `models.py` | 2.1–2.2、2.4、2.6 | 静态节点、候选边、循环、网络、动态状态 |
| `parameters.py` | 2.3、2.5–2.6 | 七类边概率、范围、可靠性、成本、时间 |
| `topology.py` | 2.3、2.6.1 | `E_allow`、初始抽样、当前有效边 |
| `loops.py` | 2.4 | CL1–CL7 模板搜索与显式截断标记 |
| `generator.py` | 2.5 | 68 节点随机图、CL1 初始任务配置 |
| `validation.py` | 2.4.2、2.6.4 | 配置合法性、运行可用性、第三章只读视图 |
| `disturbances.py` | 2.6.2 | 随机、关键资源、连接故障 |
| `operations.py` | 2.3.4、2.6.3 | 顺序操作、原子任务切换、三类成本 |
| `simulation.py` | 2.6 | 故障与配置事件、状态快照、按时间查询 |
| `persistence.py` | 2.6.4–2.7 | 版本化 JSON 保存与读取 |
| `cli.py` | 示例 | 固定种子完整流程 |
| `effectiveness.py` | 3.2 | `F_l`、`C_l`、`R_l`、`E_l`、目标效能与加权 `P(t)` |
| `evaluation.py` | 3.3–3.4 | `Er`、`Tr`、`Teq`、`Et`、成本、`Rb`、`Cref`、`Uc`、`Q` |

## 主要口径

`NetworkDefinition` 保存静态节点、允许连接 `E_allow` 和伯努利抽样得到的初始连接 `E0`。`NetworkState` 单独保存节点可用性、资源准备状态、信息连接配置位、连接自身可用位和当前目标循环 `X(t)`。`effective_edge_ids` 计算 `E(t)`：SD、DS、DI、SS、DD 五类信息边需同时满足配置、两端节点可用及连接自身可用；TS 和 IT 是任务功能关联，随实际指定循环同步生效。

`validate_configuration` 分开返回配置结构与容量是否合法、每个目标的当前循环能否运行，并通过 `target_issues` 列出资源失效、绑定缺失、连接未配置等运行故障原因。节点或当前已配置关系的故障仅修改可用状态位，保留原有 `X(t)`；未配置的候选边不能作为连接故障对象，节点与边也不能重复失效。TS、IT 仅在当前 `X(t)` 使用时属于已配置功能关系，可因自身故障失效，但不通过信息建链操作计费。每个目标最多指定一条循环；共享资源按每个目标占一个并发额度计算。

`OperationRequest` 支持资源启用、逐资源任务绑定、逐资源任务解绑、信息连接启用与停用。操作顺序执行，`OperationEvent.effective_time = start_time + duration`。`staged_bindings` 记录准备中的新绑定并预留容量，`released_bindings` 记录已经解除的旧绑定，`pending_loops` 记录待切换循环。只有完整循环所需资源、连接及解绑全部就绪，`X(t)` 才原子切换；准备中的部分循环不计为有效任务。故障成本为零；失效资源的旧绑定清理不计健康解绑费。持续复用已准备资源或已启用连接不会重复收取固定成本。

`SimulationTrace` 保存初始、受损和各操作生效后的状态快照，以及故障与主动事件。`state_at(t)` 可查询指定时刻状态。`simulate(..., params=...)` 必须显式传入与网络一致的参数，轨迹也保存这些参数。`chapter3_state_view` 暴露当前绑定、任务权重、运行状态、资源占用与使用位、节点能力、信息边可靠性和有效边。版本 2 的 JSON 包含准备中绑定和待切换循环；读取时按种子再生成静态网络，并重放故障与操作核对全部快照、事件时间和成本。

## 第三章评价口径

`evaluate_network(network, state)` 仅评价 `X(t)` 中每个目标实际指定的一条循环：`E_l=F_l·C_l·R_l`，其中 `F_l` 复用第二章运行判据，`C_l` 为循环资源能力之积，`R_l` 只乘五类信息边已保存的可靠性。`P(t)` 是目标效能的固定权重均值；候选但未指定的循环不计入。

`evaluate_reconstruction(network, trace, params, observation_window=H)` 要求所有故障属于唯一扰动时刻 `t0`；同一时刻多个故障完成后的最后一个快照定义 `Gd`。最后一个实际应用的配置事件时刻为 `tf`，`Tr=tf-t0`。事件之间 `P(t)` 分段恒定，`Rb=∫[P(t)-Pd]dt/[(P0-Pd)H]` 按真实事件区间求和，`Er=(Pr-Pd)/(P0-Pd)`，有恢复时 `Teq=∫[Pr-P(t)]dt/(Pr-Pd)`、`Et=1-Teq/H`。没有恢复时 `Teq=None`，`Er=Et=Rb=Q=0`。三类成本直接汇总第二章已生效事件；标准单元成本由当前模型参数计算，`Cref=N_aff·c_std`、`Uc=Cref/(Cref+Cr)`、`Q=Rb·Uc`。

基础评价要求 `P0>Pd`、`H>0` 且覆盖最后一个已生效操作；期末与窗口内效能保持在 `[Pd, P0]`。**基础实验采用非下降恢复曲线。**评价模块同时保留对有界非单调恢复过程的直接积分计算能力，以支持后续扩展实验；当前入口不接受过程中超过最终恢复水平或初始效能的轨迹。

固定种子示例同时打印无重构和预设配置事件两组结果，以及逐事件恢复曲线。`examples/chapter3_demo.py` 只用于验证第二章事件与第三章评价接口；其中 `preset_repair()` 只对第一个目标尝试 CL1 预设调整，**不是完整多目标重构算法，示例数值不能直接作为论文正式实验结果**。正式批量实验应逐样本记录有效性与排除原因，不能把超额恢复率截断为 1，也不能静默丢弃不符合基础评价范围的样本。

## 默认参数与边界

初始连边概率按 `TS=.50, SD=.60, DS=.30, DI=.50, IT=.50, SS=.30, DD=.30`，采用 `random() < p` 的伯努利判定。信息边可靠性为 `1/[1+(d/D_r)^η_r]`；特征距离 `D_r` 与最大允许距离分别配置。S/D/I 启用成本为 `2/4/3`，新建任务绑定成本为 `1/2/1.5`，健康解绑成本为绑定成本的 `1.5` 倍。信息建链基础成本 `1`、距离系数 `.5`、主动停用系数 `1.2`；可用 `information_link_enable_cost(edge, params)` 查询单条信息边按距离计算的建链成本。资源启用、任务关系调整和建链分别耗时 `2/1/1` 个仿真步。这些均为合成相对单位，不代表真实装备参数。

第二章支持静态建模、随机初始配置、故障阶段和顺序配置阶段。显式指定操作开始时间时，不得早于最后一次故障；本版不支持故障与正在执行的配置操作交错。一般循环查询可设置上限并明确报告截断；初始分配则使用每个目标在 `E0` 上的全部 CL1，只有全局回溯检查受 `initial_search_budget` 保护，预算耗尽会明确报错，不补入未抽中的初始边。第三章目前完成单次扰动时刻、固定任务集合、固定观察窗口的任务效能和过程评价；第四章实验模块提供独立的重构算法和跨样本统计，但尚未实现超出基础恢复范围的综合评价。

## 第四章空战案例实验（增量）

`src/ssw/experiments/` 实现 68/136/204 节点角色分组案例、实际使用对象上的八种扰动、RA/Greedy/GA/ACO 四种单目标函数基准算法、公共顺序恢复执行器、逐次结果与统计导出，以及从已保存数据独立绘制的图 1—14。原第二、三章效能和评价公式未改变。30 个指定种子为 1001—1030，136 节点由 54S、26D、36I、20T 构成。

```powershell
conda run --no-capture-output -n ssw python examples/chapter4_pilot.py
conda run --no-capture-output -n ssw python examples/chapter4_run.py --output outputs/chapter4
conda run --no-capture-output -n ssw python examples/chapter4_plot.py outputs/chapter4
conda run --no-capture-output -n ssw python examples/chapter4_verify.py outputs/chapter4
```

验收注意：严格初始搜索下，预设 1001—1030 中的 1008、1009、1024 会触发预算不足并停止；不能把它们当作已证不可行，也不能静默换样本。当前已单独保存 27 个严格通过种子的扰动结果，以及明确标注了重抽过程的探索性 30 种子结果。旧版 27 种子部分运行的元数据曾把它标为 `FORMAL`；它不满足完整 30 种子、五阶段协议，当前导出代码已改为标记 `EXPLORATORY`。五网络最大扰动预实验在候选保留量 64 下得到完成时间 95% 分位数 111 步；用当前候选保留量 256 重跑的 50 次算法方案得 122 步，只有 2 次在 40 步内完成全部操作。两次预实验均超过文档建议的 30/40 步观察窗；正式算法比较需先冻结统一观察窗并说明大量截断的口径。

批量入口支持 `--seeds`、`--phases`（1—5）、`--budget`、`--horizon` 和 `--candidate-limit`。默认目标函数评价预算为 5000；算法运行时间 `Tcpu` 与仿真时间 `Tr` 分别记录。GA 使用 50 个体、最多 100 代，ACO 使用 50 蚂蚁、最多 100 轮。随机算法每个网络—故障条件重复三次，统计时先按同一网络合并重复，再对独立网络求均值、样本标准差和双侧 95% Student-t 区间。配对比较另导出固定种子的 Bootstrap 区间和精确符号检验。

候选循环的**总数始终完整枚举并记录**。在数百万循环的主网络上，默认的 `--candidate-limit 256` 为每目标、每模板保留高效能循环及均匀蓄水池样本的明确工程近似，`candidate_loop_stats.csv` 同时记录总数与保留数；算法结果只能解释为该共享候选样本上的基准对照。该近似不等价于对全候选空间求最优。`examples/chapter4_candidate_sensitivity.py` 对不同保留量作单独对照；已观测到 64 与 256 有实际最优目标值差异，因此不能用 64 条样本宣称候选充分。初始网络配置对每个抽样拓扑使用全部 CL1；案例生成器严格区分已证明不可行与预算耗尽，默认在预算耗尽时抛错。只有显式使用 `--exploratory-budget-resample` 才会保存预算耗尽诊断并继续抽样；这类结果必须标为探索性，不能作为无偏正式样本。

实验输出含 `network_summary.csv`、`network_statistics.csv`、`candidate_loop_stats.csv`、`scenario_summary.csv`、`algorithm_summary.csv`、`event_log.csv`、`recovery_timeline.csv`、`convergence.csv`、`condition_statistics.csv`、`disturbance_statistics.csv`、`paired_comparisons.csv`、`network_snapshots.json` 和 `parameters.json`。`chapter4_verify.py` 从导出的 CSV 独立复核运行标识、成本总和、时间窗与分段积分。图表从这些结果独立生成，统一保存为 300 DPI PNG 和 SVG，`figures/figure_manifest.json` 列出实际产生的图。没有合格配对样本时，容量图明确标示缺失，不画空白柱子。`OUT_OF_BASELINE` 等超出第三章基础评价域的样本保留原始轨迹、损伤与成本信息，并记录排除原因；不截断效能，也不静默并入有效评分均值。单种子五阶段试跑共有 96 次运行，其中 67 次超出基础评价域，主要因为重构方案把 `Pr` 提高到 `P0` 之上；这个试跑只能用于工程验收，不能作为正式算法排名或容量敏感性结论。

## 丁伟等（2026）补网算法的独立复现

`src/ssw/experiments/patching.py` 实现论文的三个核心机制：以故障节点或故障边端点为中心，在原始初始拓扑上按跳数、功能相似度与空间距离筛选修复区；用失效资源到同类型候选资源的转换矩阵，引导原路径继承、初始种群及定向变异；在修复区内用 NSGA-III 的非支配排序、极端点与截距归一化、参考方向关联和小生境保留搜索任务恢复、资源成本、路径时延的 Pareto 方案。局部候选 CL1–CL7 循环完整枚举。健康原路径资源作为锚点保留；修复区内健康资源还能填充 CL2–CL7 的新增阶段。最终方案交给公共顺序执行器计算实际成本、`P(t)` 和第三章评价。

```powershell
conda run --no-capture-output -n ssw python examples/paper_patching.py --nodes 136 --seed 1001 --scenario B --population 100 --generations 300 --output outputs/paper_patching_seed1001.json
```

默认论文参数为修复半径 `R=2`、相似度阈值 `0.75`、136 节点抽象场景距离阈值 `150`、种群 `100`、进化 `300` 代、交叉概率 `0.7`、变异概率 `0.1`、参考方向 `40`。当前案例目标等权，统一使用论文高优先级档的路径时延上限 `500`；如有具体目标优先级，可据此调整 `max_task_delay`。`--nodes` 为 68/136/204 时距离阈值按案例空间比例缩放。示例的最终执行方案从 Pareto 集中按恢复任务权重最多、资源成本最低、路径时延最低的顺序选取；JSON 也保留完整前沿、修复区、参数、随机种子和算法用时。

这是论文方法在本项目 **SDIT 单功能节点与 CL1–CL7 循环模型** 上的适配，不是论文 32 装备实体、多功能 F2T2EA 案例的数值复刻。论文未给出 `sim` 的特征数据、替代置信度 `αij` 的权重与原始网络数据；实现用同类型能力比代表功能相似度，用能力比与距离接近度各占一半定义 `αij`。论文的 `RC` 使用节点成本和 `1+0.02 ln(1+d)` 链路成本，`TD` 使用每跳 `5+0.02d`；两者是优化目标，和公共执行器的事件成本、重构时间 `Tr` 分开记录。优化用 `task_priorities` 与第三章 `TargetNode.task_weight` 分开，当前未获得可信威胁等级，全部设为 1。现有第四章 RA/Greedy/GA/ACO 对照仍按其实施方案运行；它们与本模块的三目标 NSGA-III 使用不同目标定义，不能直接将两组最优值等同。论文表中的 HV、IGD、ARC、ATD 数值需要原始场景、参考前沿及独立运行协议才能核对。

### 论文相似实验

`examples/paper_patching_experiments.py` 为独立实验入口。136 节点案例固定一个初始实际使用的 D 节点和一个 I 节点同时失效；相关的已配置边先失效，两个节点随后失效，全部事件处于同一时刻。D/I 对按受影响目标数、效能下降和参与度的固定次序选择。`G` 使用全网络资源域，`P` 与 `TM` 使用相同的局部目录；三者固定受影响目标、三目标函数、容量约束、随机种子与预算。G 的全局目录遍历并记录完整候选数，默认每目标每类型保留 256 个高效能及蓄水池样本，再并入全部局部候选，因此 G 必须解释为**全局候选样本上的近似基准**。`A1=P`、`A4=TM`，只新增 `A2`（仅引导初始化）和 `A3`（仅定向变异）；`R=2` 复用 TM，再新增 `R=1/3/4`。完整协议共 160 次优化运行。

```powershell
conda run --no-capture-output -n ssw python examples/paper_patching_experiments.py --experiment compare --nodes 68 --runs 2 --population 12 --generations 3 --candidate-limit 32 --output outputs/paper_patching_smoke
conda run --no-capture-output -n ssw python examples/paper_patching_candidate_sensitivity.py --nodes 136 --limits 128 256 512 --output outputs/paper_patching_candidate_sensitivity.csv
conda run --no-capture-output -n ssw python examples/paper_patching_experiments.py --experiment all --nodes 136 --network-seed 1001 --scenario-seed 901 --runs 20 --population 100 --generations 300 --candidate-limit 256 --output outputs/paper_patching_experiments
conda run --no-capture-output -n ssw python examples/paper_patching_experiments.py --plots-only --output outputs/paper_patching_experiments
```

同一输出目录会按网络、场景、算法开关、半径、种子和代码哈希校验运行签名；重复执行复用已完成的运行，不混合不同参数。输出包括 `case.json`、`scenario.json`、`parameters.json`、`candidate_stats.csv`、`pareto_fronts.json`、`reference_front.json`、`run_summary.csv`、`convergence.csv`、`metrics_summary.csv`、`radius_summary.csv`、`representative_solutions.json`、`execution_traces/` 和 `figures/`。HV/IGD 使用全部最终前沿形成的共同**经验**参考前沿及固定归一化尺度；它不是真实 Pareto 前沿。TRR、ARC 使用预先固定的“先最大恢复效益、再最低成本、最后最短路径时延”代表解规则。ATD 记录搜索 CPU 时间并计入一次完整候选准备时间，与路径延时 TD、事件执行时间 Tr 分开。图表可从落盘文件独立重绘，运行完成时入口还会调用独立 verifier 重算目标值、HV/IGD 与场景一致性。第三章返回 `OUT_OF_BASELINE` 时仍保存原始轨迹和原因，不把该状态当作 NSGA-III 的失败。
