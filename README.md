# 分布式功能网络动态重构评估原型

本项目是分布式功能网络动态重构能力评价原型。网络由装备节点、S（感知）/D（决策）/A（执行）功能资源、有向连接和固定的 S→D→A 任务构成。阶段 3A 提供 20 项指标与三策略对照；阶段 3B 提供连续多波次仿真；第四阶段第 1 轮加入邻接表检索底座和参数化异构网络规模摸底，第 2 轮加入空间坐标、区域电磁压制与实验组 3。

## 结构

| 路径 | 职责 |
| --- | --- |
| `src/ssw/models.py` | 不可变的网络、资源、任务、配置与扰动模型 |
| `src/ssw/validation.py` | 统一配置合法性检查，区分部分配置一致性与完整有效性 |
| `src/ssw/feasibility.py` | 小规模回溯搜索、NC2 链容量必要条件与证据融合 |
| `src/ssw/policies.py` | 不重构、First Fit 与有限单步腾挪参考机制 |
| `src/ssw/simulation.py` | 单波次与独立的多波次因果离散事件仿真 |
| `src/ssw/metrics.py` | 单场景与多场景指标 |
| `src/ssw/indicators.py` | A1～D5 共 20 项指标、策略计时与冻结共享证据区间 |
| `src/ssw/topology.py` | 内部可用资源、节点有向邻接和一步可达索引 |
| `src/ssw/scaling.py` | 参数化异构网络、受控扰动和规模实测 |
| `src/ssw/experiments.py` | 四类攻击梯度与参数化时延敏感性统计实验 |
| `src/ssw/architectures.py` | 严格同预算三构型生成与单波/多波对照 |
| `src/ssw/analysis.py` | 20 项指标秩相关、单因素响应与短板归因 |
| `src/ssw/baselines.py` | 静态拓扑基线、保守比较工具与确定性诊断反例 |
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
conda run --no-capture-output -n ssw python examples/stage4_scale_demo.py
conda run --no-capture-output -n ssw python examples/stage4_exp3_demo.py
conda run --no-capture-output -n ssw python examples/stage4_exp4_5_demo.py
conda run --no-capture-output -n ssw python examples/stage5_feasibility_check.py
conda run --no-capture-output -n ssw python examples/stage5_baseline_check_1bi.py
conda run --no-capture-output -n ssw python examples/stage5_baseline_check_1bii.py
conda run --no-capture-output -n ssw python -m pytest -v
```

也可以安装为包：`conda run --no-capture-output -n ssw python -m pip install -e .`。示例脚本无需安装包。

前七个演示脚本默认把结果保存到 `outputs/<时间戳>_<实验名>/` 并生成图。可使用 `--output-dir 路径` 指定结果根目录、`--no-plot` 仅保存数据、`--no-save` 仅在终端显示。阶段 5 对照脚本只打印表格。`outputs/` 已列入 `.gitignore`，同秒重复运行会使用 `_01` 等后缀，不覆盖旧结果。

第一、二阶段实验目录包含 `run_meta.json`、`run.log`、`summary.json`、`scenario_metrics.csv`、`timelines.csv`、`assignments_diff.csv`。阶段 3A 对照目录包含 `run_meta.json`、`run.log`、`indicators_20.json`、`indicators_20.csv`、`policy_scenario_metrics.csv`；启用绘图时另有 `figures/fig4_policy_comparison` 与 `fig5_gain_vs_cost` 的 PNG/SVG 文件。CSV 使用 UTF-8 BOM 便于 Windows Excel 打开。绘图仅在外层调用时导入 matplotlib；仿真与指标函数仍无文件副作用。

阶段 3B 使用 `DisturbanceWave` 定义严格递增的连续损毁；新波到达时先施加扰动，再复核单个在途方案，必要时取消并重规划。`stage3b_demo.py` 比较四个固定场景的三策略轨迹、波后恢复比例与跨波功能链保持率。其独立结果目录包含 `multi_wave_summary.json`、`multi_wave_metrics.csv`、`multi_wave_waves.csv`、`multi_wave_timelines.csv`，以及图 6/7 的 PNG/SVG 文件。无有效跨波转移时保持率为 `None`；多波次净韧性增益允许为负。策略耗时只在外层测量。

第四阶段第 1 轮的 `stage4_scale_demo.py` 默认实跑 20、50、100、250、500 节点，每档 10 组资源/节点/链路扰动、搜索预算 2000。可用 `--scales 20,50 --replicates 2 --budget 500 --seed 42 --no-plot` 做轻量摸底。默认 500 节点网络含 1500 个独立功能资源、约 4.2 的平均有向出度和 100 项初始任务；它是**参数化异构仿真模型**，并非真实装备或已校准的作战系统。`scale_benchmark.csv/json`、审计日志和图 8/9 记录策略求解耗时、可行性搜索耗时、峰值内存及预算导致的 `P_unk`；`UNKNOWN` 只作为潜在可行率上下界的间隔报告。

## 固定案例与评价定义

初始 T1 使用 `R_S1→R_D1→R_A1`，T2 使用 `R_S2→R_D2→R_A2`。在 0 秒使 `R_S1` 失效；`R_S3` 位于 N7，N7→N2 有向连接允许它接替 T1 的感知环节。策略决策耗时 1 秒，配置转换再耗时 1 秒。两任务权重均为 1，观察期为 10 秒；前 2 秒 Q=0.5，随后 Q=1，因此 R_rec=0.9；不重构时 R_no=0.5，ΔR=0.4。

F 使用独立回溯搜索，按可用资源和启用有向连接枚举候选，不预存资源笛卡尔积。预算耗尽且未穷尽候选时结果为 UNKNOWN，不能解释成不可行。Q(t) 为固定任务集合上的权重加权二值满足度，仿真记录中的任务状态为只读映射；R 按事件间分段恒定状态积分。

## 第二阶段评价口径

`Disturbance` 可指定失效资源、节点和有向连接；每次仿真只施加一个扰动对象。`ValidationResult.consistent` 允许省略任务，但要求所有已绑定任务自身合法且合计容量不超限；`valid` 还要求全部任务均满足。未分配任务始终留在 Q(t) 分母中，不占容量；已绑定任务即使失效仍占其绑定资源容量。First Fit 先解除受扰任务绑定，再按任务 ID 修复，且不主动改变未受扰任务。

`ρ_aff` 是扰动瞬间受影响任务的加权恢复比例，无受扰任务时抛出 `ValueError`。`Y` 只在主动配置生效、全部任务恢复并满足 `T_max` 时为真。部分恢复可使 `ρ_aff > 0` 且 `Y=False`。`T_rec` 仅记录时限内的有效主动恢复，包括部分恢复；超时返回 `None`。`T_max` 只约束成功口径，不截断实际 Q(t) 或观察期 H 内的积分。

固定三任务场景集覆盖资源、节点、有向连接失效和双任务受扰后仅恢复一项的情况。批量统计按场景等权，潜在可行率给出 `[K_feasible/K, (K_feasible+K_unknown)/K]`，完整实际恢复率为 `P_act`；平均重构时间仅对时限内有效恢复事件计算，无此类事件时为 `None`。批量输入为空或场景未影响任何任务时抛出 `ValueError`。

## 当前边界

阶段 3A 的固定六场景共用 12 节点、15 资源、4 任务网络。`PrioritySwapReconfiguration` 按任务权重修复，必要时最多腾挪指定数量的健康任务；它和 First Fit 都不保证找到所有客观可行的方案。`stage3a_demo.py` 输出 A1～D5 指标、逐场景追溯 CSV 和同量纲对比图。A1 另报上界及未知率；不适用值为 JSON `null`、CSV 空单元格。C4 仅统计时限内有效恢复，须与 B1/B2 联读；D2 仅衡量配置是否保持。D5 是外层计时代理的实际运行耗时，跨运行不保证逐位相同。

多波次仿真只支持累积损毁和单个在途方案，尚无自动维修复活、并发调度或新任务链。任务仍固定为 S→D→A；已有参数化时延模型未经实测校准。500 节点实验仅做参数化网络的性能摸底；有限预算的精确回溯不保证给出可行性定论。尚未实现蒙特卡洛框架、复杂优化、三维可视化、飞行运动学、真实通信协议、弹药消耗或体系结构自动优化。

后续可加入节点恢复、更多任务约束及空间/时延要素；这些均不属于当前实现。
## 第四阶段实验组 3

`Node.position` 可选二维坐标；规模生成器按功能簇网格赋予可复现坐标。
`area_jamming` 在圆形区域内压制至少一端落入区域的有向通信链路。
`TransitionDelayModel` 按变更槽位数和平均空间位移计算切换时间，属于**参数化假设模型（非实测装备延迟）**；未提供模型时沿用原有常量切换时延。

```powershell
conda run --no-capture-output -n ssw python examples/stage4_exp3_demo.py
conda run --no-capture-output -n ssw python examples/stage4_exp3_demo.py --nodes 500 --replicates 3 --no-save
conda run --no-capture-output -n ssw python -m pytest -v
```

默认示例在 100 节点网络上分别运行四类攻击的六档强度和参数化切换时延敏感性实验，结果包括 CSV、JSON、审计日志及图 10–12。统计标准差采用重复样本的总体标准差。该网络为参数化异构仿真模型，坐标与时延系数未经真实装备数据校准；实验组 3 不执行大规模精确可行性回溯。

## 第四阶段实验组 4/5

`stage4_exp4_5_demo.py` 生成集中承载、均衡分散和同预算跨簇连边三构型；`verify_equal_budget` 同时核验节点 ID 与坐标、资源数、S/D/A 总容量、启用连接数和任务集合。默认 100 节点档每构型均为 300 资源、420 连边、20 任务；500 节点档为 1500 资源、2100 连边、100 任务。实验组 4 统计四类单波打击和三波连续打击；实验组 5 用标准库计算含并列平均秩的 Spearman 相关、20×20 矩阵和五个单因素响应。零方差或有效配对不足 3 对时相关系数保持 `None`，CSV 留空、热力图灰底标 `-`。输出包含同预算核验、单/多波 CSV/JSON、相关性与敏感性 CSV/JSON，以及图 13–15。

```powershell
conda run --no-capture-output -n ssw python examples/stage4_exp4_5_demo.py
conda run --no-capture-output -n ssw python examples/stage4_exp4_5_demo.py --nodes 500 --replicates 3 --mw-replicates 2 --no-save
```

构型及攻击均为参数化研究模型；相关性描述所选条件集中的共同变化，不能单独证明因果。A2 等同预算下不敏感项、无跨波可用样本的 `S_persist` 与未证明可行的 `UNKNOWN` 按实际结果报告。

## 评价方法强化第 1A 步

`check_necessary_conditions` 按任务需求阈值，统计至少参与一条直接有向 S→D→A 链的可用资源容量。NC2 只能严格排除部分不可行场景；通过必要条件不证明可行。原 `find_feasible_configuration` 的预算与返回语义不变，预算 0 仍返回 `UNKNOWN`。`fuse_feasibility_evidence` 仅接纳经过统一配置校验的完整见证，并在见证与严格不可行证明冲突时抛出异常。

`evaluate_policies_with_evidence` 对每场景共用一次搜索和无重构基线，捕获各策略原本那次调用返回的方案，再冻结共享证据。返回原始与融合后的潜在可行率区间、未知率、证据来源计数，以及 B4 兑现率区间。若融合后已证可行数为 0，B4 两端均为 `None`；仍有未知场景时，区间上下界分别以“已证可行+未知”和“已证可行”为分母。多波见证必须针对对应波后的网络快照重新校验。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_feasibility_check.py
```

脚本用同一批场景、相同预算和随机种子，打印 20～500 节点规模基准与 100 节点高强度攻击切片的前后对照表，不写文件。此步不包含 NC3 最大流；NC2 与见证池可缩小未知区间，但不会把尚未证明的场景强行判为不可行。

## 评价方法强化第 1B-I 步

`baselines.py` 提供最大弱连通分支比例 M1a 和任意跳数有向可达节点对比例 M1b。它们只读取节点存活和有向边启用状态；M1b 的任意跳数定义不同于 SSW 功能链合法性要求的直接单跳或同节点协作。`compare_intervals` 仅在区间严格分离时判高低，重叠区间不视为并列；`rank_by_metric` 单项排序并保留未定义值；多维支配比较只给出逐指标 Pareto 关系，不计算加权总分。缺失指标或样本数不具可比性时返回 `INSUFFICIENT_DATA`。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_baseline_check_1bi.py
```

该脚本只打印 D1–D4c 固定反例，不写盘。D4c 多波反例的 M1a/M1b/M2 取最后一波后的累计网络快照，M3/M4 和跨波过程量取完整观察窗。D4b 的两个内部确定性策略仅服务于诊断，不作为新正式重构算法。此步未进行 100 节点批量对照、报告导出或绘图。

## 评价方法强化第 1B-II 步

`stage5_baseline_check_1bii.py` 在 100 节点参数化网络上打印 B1 三策略与攻击层级、B2 每槽位切换时延跨界、B3a 三构型条件配对扰动、B3b 同攻击规则适应性，以及逐指标排序、M2 区间比较和四维 Pareto 支配结果。默认重复 10 次、可行性预算 2000、种子 42；可通过 `--replicates`、`--budget`、`--seed` 调整，不写文件。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_baseline_check_1bii.py
conda run --no-capture-output -n ssw python examples/stage5_baseline_check_1bii.py --replicates 2 --budget 200 --seed 42
```

B3a 的节点失效集合或物理压制区在三构型间严格共享；只有全部构型均受扰的样本才整体接纳，输出接纳数与尝试数。B3b 的枢纽攻击每构型只作一次指定种子的压力测试，并报告 10 个种子产生的不重复扰动数。单波 M2/B4 全部使用跨策略冻结融合证据；多波 M1a/M1b/M2 取最后一波累计网络快照，其余过程量取完整观察窗。`C_churn`、`S_keep` 同时报告有效样本数，缺值不补 0；四维支配只在样本可比时判断，不捏造单一总体排名。本步未增加报告导出、绘图或第三方依赖。

## 路径 A 第 A-1 步：评价口径审计

`compare_shared_denominator_realization` 仅比较同一冻结证据对象中的策略，以时限内完整成功次数判序；跨场景或跨构型仍使用保守区间比较。B3 四维支配同时要求有效样本索引集合一致。新增正预算非零 `UNKNOWN` 受控切片、100 节点 `hub` 并列破除重复统计，以及融合证据口径下的规范版相关性和六组敏感性对照。旧版相关性、敏感性入口保留原行为。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_a1_audit.py
conda run --no-capture-output -n ssw python -m pytest -v
```

审计脚本只打印 Markdown 表格，不写盘。相关性是存在共享结构和扰动的条件级探索性统计；另用 12 种实际结构配置复核 A2–A5 的变异。`B4` 在存在未知可行性时不作为点值参与相关性。`area_jamming` 的该组对照是等规模空间邻域扰动；`T_rec` 为时限内平均恢复时间。B3a 十样本多维结论只是当前固定样本下的数值权衡，不宣称总体稳定帕累托权衡。D5 的墙钟耗时受系统波动影响；本步没有空间覆盖约束、设计闭环、报告导出或绘图。

## 路径 A 第 A-2a 步：空中作战空间场景层

`air_combat.py` 在固定 200 km 空域生成 10 节点单元：五类平台角色、每单元 30 个功能资源和 2 项初始任务。物理候选有向边严格由**发送端**通信半径决定，启用边从候选边中按每节点固定出度选取并保留任务必需连接；这表示直接单跳、非对称协作，不表示多跳中继或真实装备载荷上限。`verify_air_combat_invariants` 硬验收几何、出度、功能承载、容量配比与初始联合配置。

`generate_fixed_radius_jamming` 按闭圆盘精确禁用命中节点关联的启用边，不扩大半径、不强制产生任务影响。`evaluate_spatial_disturbance_batch` 对**全部样本**计算命中、拓扑和扰动后功能统计；只在受扰子集计算 1A 冻结证据和策略恢复指标。没有受扰样本时，条件恢复字段为 `None`。100 节点角色打击对照每次恰好损毁 10 个节点，其中 AEW_C2 全损为单个确定性样本。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_a2a_check.py
conda run --no-capture-output -n ssw python -m pytest -v
```

脚本只打印四张 Markdown 表，不写盘。30/100/500 节点固定出度仅使**启用边数**线性增长；物理候选边数、边长和跨编组比例随节点密度变化。本步只实现空间网络和通信断联场景层，尚无任务空间覆盖约束、自动设计闭环、报告导出或绘图。

## 路径 A 第 A-2b 步：任务空间覆盖与配对消融

`Task.target_position` 和 `Resource.effective_range` 是可选字段；旧任务无目标坐标时沿用原有配置判据。空间任务的 S/A 槽位统一通过 `coverage_violation_reason` 的闭边界距离判据，D 槽位无需作用半径。合法性校验、拓扑索引、回溯搜索、NC2 必要条件、A4/A5 与原有两种策略共用该判据；搜索预算不足仍返回 `UNKNOWN`。

`generate_air_combat_mission_network` 在 A-2a 同一节点与连接上设置三类参数化任务剖面和 S/A 作用半径。`make_coverage_off_twin` 只清除任务目标坐标，可用于严格配对的 Coverage OFF/ON 消融。`compute_spatial_candidate_selectivity` 按 D 节点乘法计数候选链，报告空间过滤率 φ。独立的 `SpatialNearestReconfiguration` 在总检查预算内按剩余受扰任务均分当前配额，未用完的配额顺延；单任务行为与原实现相同。它按参数化切换时延选方案、保留健康任务配置，但不保证全局最优重构。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_a2b_check.py
conda run --no-capture-output -n ssw python -m pytest -v
```

脚本只向终端打印表 1、表 1b、表 2 和表 3，不写盘。表 1 的温和扰动仍显示 OFF/ON 汇总值一致；表 1b 在相同 100 节点网络与相同节点失效集合下逐步耗损扇区执行平台：`y_cut=60 km` 两组均完整恢复，`95 km` 的 ON 为 `[0,1]` **未决区间**、FirstFit 未完整恢复，`125 km` 的 ON 经 `NC2_single_task` 严格证明不可行，而 OFF 仍完整恢复。`P_act` 受时限和**所有任务**同时有效的要求约束；部分恢复反映在 `P_eff`、任务剖面恢复率和全过程韧性中。空间半径、任务位置与时延系数均为参数化假设，尚非真实装备数据。本步未加入 A-3 设计闭环、报告导出或绘图。

## 路径 A 第 A-3 步：受控系统设计优化闭环与效果提升指标

`design_loop.py` 在相同节点坐标、角色、物理候选边、任务、资源总量及每节点启用出度下生成五种预声明构型：`G_base` 为容量集中与烟囱式配链，`V1` 只分散容量，`V2` 只调整功能互补跨组配链，`V12` 同时改变两者，`V3` 只增加非互补跨组连接，作为阴性对照。每个构型有相同的 300/1500 资源和 500/2500 条启用边（100/500 节点）。自适应打击按**各构型自身**容量排序，避免将基线的重要节点名单套给其他构型。上述模板与指标是受控研究假设，不代表实际装备最优设计。

诊断仅使用 `G_base` 与 `seed_diag`。验证使用独立的 `seed_val`，冻结同组几何/非自适应扰动，并记录子种子与精确扰动指纹的零重叠。验证包含 100 节点轻/重自适应打击、配对区域电磁压制、三波连续扰动，以及 500 节点重度打击。潜在可行率采用 NC2、预算搜索和跨策略合法见证融合的证据区间；`UNKNOWN` 保留未决，不当作不可行。三波工况的潜在可行性针对最后一波后的累计快照，`P_act` 计末波在时限内完整恢复且期末全部任务有效的样本。

运行层提升是主动策略相对同构型 `NoReconfiguration` 的 `ΔR`、受扰任务恢复率、`ΔP_act` 和 `ΔP_eff`。体系层提升是相同策略下变体相对 `G_base` 的潜力区间关系及 `ΔP_pot,low`、`ΔP_act`、`ΔR_rec`、配置变更率差；单波另报相同有效样本索引下的四维支配与全样本二维支配。各维度分别报告，不合成为主观加权分数。阴性对照用于检查“增加跨组边”本身是否误被解释为改进，不能外推到其他随机种子或真实作战条件。

精修补丁在 `SpatialNearestReconfiguration` 的 S、D 候选外层跳过剩余容量不足的资源，保留原有每任务配额分配与单次 `max_candidate_checks=2000` 总上限。验证集采用 `per_changed_slot = 0.05 × (100 / N)`：100 节点为 `0.05`，500 节点为 `0.01`；策略评分与配置生效时延使用同一系数，空间位移系数仍为 `0.025`。这是将并行编组的槽位变更按规模归一化的参数化假设；100 节点独立诊断集仍使用原先时延模型及 4 秒时限。轻度、重度自适应打击与三波验证时限分别校准为 4.6、5.2、5.0 秒，500 节点重打击为 5.2 秒，区域压制仍为 3.8 秒。

固定种子验证中，100 节点重打击和 500 节点重打击的 `V1/V12` 在 `SpatialNearest` 下均达到 `P_act=1`、`ρ_aff=1`，相对 `G_base` 的全过程韧性增量为正；三波工况 `V12` 的时限内完整恢复率高于基线。500 节点的 `FirstFit` 虽可提高全过程韧性，但按全局资源 ID 顺序选取的远距替代方案仍未在时限内完整恢复；`SpatialNearest` 的空间近邻方案按时兑现。`V3` 在自适应打击及三波对照中没有相对基线的完整恢复率或韧性增益。这些结论限于当前固定种子、策略与参数化时限；`T_cpu` 是墙钟测量，复跑可能波动。

现有 `verify_air_combat_invariants` 将 A-2a 分散模板的 `capacity≥2` 资源**个数**固定；A-3 集中模板保持同等功能容量和资源个数，但该个数分布必然不同。A-3 对每个构型调用它，仅对集中模板的这项预期冲突转由本模块的总容量、角色、连接和初始配置硬校验处理；既有校验器及历史模块不变。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_a3_check.py
conda run --no-capture-output -n ssw python -m pytest -v
```

脚本只向终端打印 Markdown 表，不写盘；参数化空间、损毁与时延仍是研究假设，不含真实通信协议、任务优化求解或自动构型搜索。

## 路径 A 第 A-4 步：评价模型与全流程实验汇总导出

`summary_export.py` 调用既有实验函数重新计算 1A、1B、A-1、A-2a、A-2b 与 A-3 的结果，统一生成 20 项指标及两类效果提升定义、证据融合、静态与动态反例、规范相关性与敏感性、空间覆盖消融及设计验证共 **8 张 CSV**，以及 JSON、完整 Markdown 报告和 **7 组 PNG/SVG 图**。CSV 使用 `utf-8-sig`，缺值保持空单元格；报告中的图片及表格链接均为相对路径。数据与图片先在内存中完成，随后统一写入目标目录；参数错误不会创建输出目录。`T_cpu` 与批次墙钟耗时是本机测量值，复跑会波动。

```powershell
conda run --no-capture-output -n ssw python examples/stage5_summary_export.py
conda run --no-capture-output -n ssw python examples/stage5_summary_export.py --output-dir docs_quick --quick --no-plot
conda run --no-capture-output -n ssw python -m pytest -v
```

默认输出为 `docs/evaluation_model_and_experiments_summary.md`、`docs/assets/csv/`、`docs/assets/json/evaluation_summary_bundle.json` 和 `docs/assets/figures/`。`--quick` 缩小重复次数及可行性预算，用于快速校验，不能替代标准全量结果；`--no-plot` 只导出数据与报告。绘图仅在请求时导入可选的 Matplotlib 并使用 Agg 后端；未安装时记录警告，仍导出 CSV、JSON 和 Markdown。相关性为条件级探索性统计；空间、毁伤和时延系数均为参数化假设，受控构型并非自动全局寻优。

## 四级递进动态重构能力综合评估

新增 `comprehensive_eval.py`、`thesis_experiments.py`、`thesis_plotting.py` 与 `thesis_report.py`，分别承担 13 项无量纲二级指标及 WP/WS 综合算子、四大实验套件、八组配图和数据报告导出。单波与多波仿真复用现有合法性检查和事件记录；受扰失效按连续 1→0→1 事件计时，未恢复的新波不重置起点。每个场景的无重构反事实基线只运行一次。带符号 `ΔR` 与工程单位量另行导出，不并入无量纲指标。

```powershell
conda run --no-capture-output -n ssw python examples/thesis_full_evaluation.py
conda run --no-capture-output -n ssw python examples/thesis_full_evaluation.py --quick --output-dir outputs/thesis_drc_quick_check
conda run --no-capture-output -n ssw pytest -q
```

正式模式默认输出 `outputs/thesis_drc_evaluation/`，包括 10 张 UTF-8 BOM CSV、`summary_metrics.json`、`thesis_evaluation_report.md` 与八组 300 DPI PNG/SVG。`--no-plot` 在无 Matplotlib 环境中可只导出数据；缺失 Matplotlib 时绘图请求也会降级。`--quick` 为测试烟检，重复次数与规模组合低于正式实验，不能替代正式统计结果。规划耗时和内存只描述运行评估的本机软件性能；空间范围、毁伤机制与切换时延仍为参数化研究假设。

## 第四阶段补充：独立网络样本、难度梯度与论文配图

`thesis_stage4.py` 在原有 13 项指标、四策略、统一合法性规则之上增加三个实验层次：100 节点五构型的 20 个独立网络几何种子配对比较；500 节点 G_base/V12 的 8 个独立网络种子复核；100 节点每节点出边 3/5/7 × 初始未用高容量资源降级 0/50/100% × 定向失效 4/10/18 节点的 27 格难度网格，每格 8 个网络种子。每个样本均运行 No、FirstFit、PrioritySwap、SpatialNearest 四种既有策略。难度网格的不同处理共享相同网络种子和打击节点集合；降级只作用于初始未绑定资源，且逐项验证初始配置合法。区域压制中心无条件抽样，不按是否伤及任务筛选样本。

固定拓扑攻击集合审计单独列出名义重复数与实际不同失效集合数；条件均值、配对差值、2,000 次 bootstrap 百分位区间和符号检验同时导出。预算搜索、NC2 与已生成的合法终态见证合并为可行性证据，搜索未决不会冒充不可行。统计区间仅描述当前参数化网络生成器与随机种子下的变化，不代表真实装备总体置信界。

```powershell
conda run --no-capture-output -n ssw python examples/thesis_stage4_expansion.py
conda run --no-capture-output -n ssw python examples/thesis_stage4_expansion.py --quick --output-dir outputs/thesis_stage4_quick
conda run --no-capture-output -n ssw python -m pytest -v
```

正式输出目录 `outputs/thesis_stage4_expansion/` 含 8 张 UTF-8 BOM CSV、完整 JSON、`stage4_validation_report.md` 与 13 组 300 DPI PNG/SVG（图 09–21）；与既有图 01–08 合计 21 组论文图。图片来自本项目逐样本数据，涵盖配对效应森林图、独立网络散点图、恢复热力图、难度梯度、可行性证据分解、分段恒定的动态轨迹，以及配对空域节点与压制区示意。`--no-plot` 可只生成表和报告。真实通信、运动学、任务收益质量、装备时延校准和更广泛的随机网络模型尚未实现。
