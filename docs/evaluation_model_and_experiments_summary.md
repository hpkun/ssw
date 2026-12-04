# 分布式杀伤网动态重构能力评价模型与全流程实验汇总

网络种子 42；诊断种子 1042；冻结验证种子 2042。模式：标准全量复现。正文表格保留三位小数；完整列与计算精度见 CSV/JSON。

## 1. 研究背景与总体架构概述

研究对象是节点、资源与有向连接受损后的异构功能网络。原型包含四项核心内容：网络和任务形式化建模、可行性证据判定、因果离散事件重构仿真、结构与运行效果分层评价。规模验证覆盖 500 节点、1500 功能资源；这些是研究实验规模，不代表实装系统性能。

## 2. 动态重构能力形式化评价模型

### 2.1 三层五角色网络与任务链

功能链为感知 S→决策 D→执行 A。五类平台角色为预警指挥、有人多用途、无人感知、无人边缘指控、无人打击。物理候选边与受控启用边分离，使用直接有向连接或同节点协作：

$$E_{\mathrm{active}}\subseteq E_{\mathrm{phys}},\qquad S\rightarrow D\rightarrow A.$$

全部任务联合检查功能类型、节点及资源可用性、有向连接和容量。感知与执行资源须满足目标的闭边界空间覆盖：

$$\|x_r-z_m\|_2\leq L_{r,f},\qquad f\in\{S,A\}.$$

### 2.2 因果离散事件、任务韧性与切换时延

单波记录扰动、决策完成和配置生效时刻；多波在新扰动抵达时复核在途方案，若失效则记录 CANCELLED。配置生效前不产生恢复效果。

$$Q(t)=\frac{\sum_m w_m s_m(t)}{\sum_m w_m},\qquads_m(t)\in\{0,1\}.$$

$$R=\frac{1}{H}\int_0^H Q(t)\,\mathrm{d}t=\frac{1}{H}\sum_i Q_i(t_{i+1}-t_i),\qquad\Delta R=R_{\mathrm{rec}}-R_{\mathrm{no}}.$$

事件区间内 Q 恒定。A-3 验证集使用跨规模归一化的参数时延：

$$T_{\mathrm{act}}=T_{\mathrm{decision}}+T_{\mathrm{base}}+\beta(N)N_{\mathrm{changed}}+0.025\overline d_{\mathrm{shift}},\qquad \beta(N)=0.05\frac{100}{N}.$$

### 2.3 参考策略、预算与冻结可行性证据

参考策略依次为不重构(No)、首次适配(FF)、优先腾挪(PS)和空间近邻(SN)。SN 为受扰任务分配检查配额，并跳过已占满资源；单次候选检查总上限为 2000。NC2 容量链必要条件只能严格证伪；预算回溯和跨策略合法完整见证共同构成冻结证据池。预算耗尽且未证实时保留 UNKNOWN：

$$P_{\mathrm{pot}}\in\left[\frac{F}{N},\frac{F+U}{N}\right],\qquad B4_\pi\in\left[\frac{S_\pi}{F+U},\frac{S_\pi}{F}\right]\quad(F>0).$$

其中 F 为已证可行数、U 为未决数、S 为策略时限内完整成功数；F=0 时 B4 区间未定义。

## 3. 20 项一级/二级指标与两类效果提升指标

表 3-1 汇总 A 潜力、B 恢复、C 韧性、D 代价共 20 项指标，并单列运行层与体系层效果提升定义。[下载完整 CSV](assets/csv/01_indicator_system_20_and_gains.csv)

### 表 3-1　指标定义与量纲

| 编码 | 一级维度 | 二级指标 | 字段 | 数学与物理含义 | 量纲 | 极性 | 区间与缺值规则 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | A 固有重构潜力 | 潜在完整可行率下界 | p_pot_low | F/N；上界=(F+U)/N，U 保留未决 | ratio | ↑ | 融合证据区间；UNKNOWN 不算不可行 |
| A2 | A 固有重构潜力 | 功能资源容量冗余率 | capacity_redundancy | 三功能平均 max(0,(可用总容量-总需求)/可用总容量) | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| A3 | A 固有重构潜力 | 节点功能分布分散度 | node_dispersion | 三功能平均(1-最大节点功能容量/该功能总容量) | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| A4 | A 固有重构潜力 | 单资源局部可达替代率 | local_resource_replacement_coverage | 初始配置中满足类型、单跳与覆盖的单槽位可替代比例 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| A5 | A 固有重构潜力 | 任务关键链路断联可绕行率 | task_link_bypass_coverage | 初始跨节点关键跳可经其他合法资源绕行的比例 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| B1 | B 实际恢复能力 | 实际完整恢复率 | p_act | 规定时限内主动改变配置且全部任务恢复的场景比例 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| B2 | B 实际恢复能力 | 有效重构触发率 | p_eff | 规定时限内至少一项受扰任务恢复的场景比例 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| B3 | B 实际恢复能力 | 平均受扰任务恢复比例 | mean_affected_recovery | 场景等权的受扰任务加权恢复比例均值 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| B4 | B 实际恢复能力 | 已确认可行场景兑现率 | proven_feasible_realization_rate | 已证可行兑现率；证据区间为[S/(F+U),S/F] | ratio | ↑ | F=0 时 B4 区间缺值；U>0 不作点值秩相关 |
| B5 | B 实际恢复能力 | 期末任务效能水位 | mean_final_quality | 观察期终点的任务加权满足度 Q(H) 均值 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| C1 | C 时效与动态韧性 | 平均动态韧性 | mean_r_rec | 全过程分段恒定积分 R_rec=(1/H)∫Q_rec(t)dt 的均值 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| C2 | C 时效与动态韧性 | 平均净韧性增益 | mean_delta_r | 全过程韧性净增益 R_rec-R_no 的均值 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| C3 | C 时效与动态韧性 | 韧性损失挽回率 | resilience_loss_recovery_ratio | Σ(R_rec-R_no)/Σ(1-R_no) | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| C4 | C 时效与动态韧性 | 有效恢复条件平均耗时 | mean_reconfig_time | 时限内有效恢复条件下的扰动至激活时间均值 | s | ↓ | 无定义分母或有效样本时缺值；不可用处留空 |
| C5 | C 时效与动态韧性 | 重构响应超时率 | overtime_recovery_rate | 时限后实际生效而时限内无受扰恢复的场景比例 | ratio | ↓ | 无定义分母或有效样本时缺值；不可用处留空 |
| D1 | D 重构代价与资源状态 | 配置绑定变更率 | mean_binding_churn | 首个生效配置中变更绑定槽数/(3×任务数) | ratio | ↓ | 无生效激活时缺值 |
| D2 | D 重构代价与资源状态 | 正常任务配置保持率 | mean_healthy_preservation | 初始健康任务中保持原绑定的比例 | ratio | ↑ | 无生效激活时缺值 |
| D3 | D 重构代价与资源状态 | 期末最大资源负载率 | mean_post_max_utilization | 期末存活可用资源的最大占用量/容量 | ratio | ↓ | 无定义分母或有效样本时缺值；不可用处留空 |
| D4 | D 重构代价与资源状态 | 期末可用容量裕度率 | mean_post_capacity_margin | 期末存活可用资源剩余容量/总容量 | ratio | ↑ | 无定义分母或有效样本时缺值；不可用处留空 |
| D5 | D 重构代价与资源状态 | 策略平均求解耗时 | mean_policy_compute_ms | 策略 plan 调用墙钟耗时的场景均值 | ms | ↓ | 无定义分母或有效样本时缺值；不可用处留空 |
| 运行提升 | 运行层动态重构效果 | 同构型主动策略相对 No | delta_r / mean_affected_recovery / delta_p_act / delta_p_eff | ΔR=R_π-R_No；ρ_aff 为受扰任务恢复比例；ΔP_act 与 ΔP_eff 为比例差 | ratio | ↑ | 按同场景对照；B4 保留共享分母区间 |
| 体系提升 | 体系层结构设计优化效果 | 同策略变体相对 G_base | potential_relation / delta_p_pot_low / delta_sys_p_act / delta_sys_r_rec / delta_sys_churn / dominance | 潜力区间保守判序；其余为同策略变体减基线；4D/2D 按共同有效样本索引 Pareto 判序 | ratio | 逐维 | 无共同有效样本不判支配；缺值留空 |

运行层与同构型 No 对照；体系层与同策略 G_base 对照。潜力区间仅在严格分离时判序；四维 Pareto 支配需共享有效样本索引，二维判序使用全样本。

## 4. 实验一：可行性证据融合与规范相关性/敏感性

表 4-1 展示原搜索与融合证据在 20—500 节点的对照。[下载完整 CSV](assets/csv/02_evidence_fusion_and_unknown_slice.csv)

### 表 4-1　规模证据收敛

| 节点 | 样本 | 原 P_pot | 原 P_unk | 融合 P_pot | 融合 P_unk | 搜索可行 | 见证补充 | NC2 不可行 | 墙钟/ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 10 | [0.600, 1.000] | 0.400 | [0.600, 0.600] | 0.000 | 6 | 0 | 4 | 33.387 |
| 50 | 10 | [0.600, 1.000] | 0.400 | [0.600, 0.600] | 0.000 | 6 | 0 | 4 | 71.608 |
| 100 | 10 | [0.100, 1.000] | 0.900 | [0.400, 0.400] | 0.000 | 1 | 3 | 6 | 169.302 |
| 250 | 10 | [0.000, 1.000] | 1.000 | [0.300, 0.300] | 0.000 | 0 | 3 | 7 | 576.574 |
| 500 | 10 | [0.000, 1.000] | 1.000 | [0.300, 0.300] | 0.000 | 0 | 3 | 7 | 968.720 |

### 表 4-2　非零 UNKNOWN 与共享分母 B4

| 预算 | 策略 | P_pot | P_unk | P_act | B4 | 共享判序 | 独立区间判序 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 不重构(No) | [0.500, 1.000] | 0.500 | 0.000 | [0.000, 0.000] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 50 | 首次适配(FF) | [0.500, 1.000] | 0.500 | 0.400 | [0.400, 0.800] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 50 | 优先腾挪(PS) | [0.500, 1.000] | 0.500 | 0.500 | [0.500, 1.000] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 500 | 不重构(No) | [0.500, 1.000] | 0.500 | 0.000 | [0.000, 0.000] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 500 | 首次适配(FF) | [0.500, 1.000] | 0.500 | 0.400 | [0.400, 0.800] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 500 | 优先腾挪(PS) | [0.500, 1.000] | 0.500 | 0.500 | [0.500, 1.000] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 2000 | 不重构(No) | [0.500, 1.000] | 0.500 | 0.000 | [0.000, 0.000] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 2000 | 首次适配(FF) | [0.500, 1.000] | 0.500 | 0.400 | [0.400, 0.800] | B_HIGHER | INCONCLUSIVE_OVERLAP |
| 2000 | 优先腾挪(PS) | [0.500, 1.000] | 0.500 | 0.500 | [0.500, 1.000] | B_HIGHER | INCONCLUSIVE_OVERLAP |

![图 S1　可行性证据构成与 B4 区间](assets/figures/fig_s1_evidence_fusion_and_b4.png)

规范融合口径包括 64 个条件、12 种真结构签名。表 4-3 选列核心配对与结构极差；完整 20×20 矩阵见 [下载完整 CSV](assets/csv/04_normative_correlation_20x20.csv)。

### 表 4-3　核心相关性与真结构极差

| 类型 | 指标/配对 | 低值 | 高值 | ρ/极差 | 口径 |
| --- | --- | --- | --- | --- | --- |
| 秩相关 | A1—B1 | — | — | 0.843 | Spearman ρ |
| 秩相关 | A2—A3 | — | — | 0.337 | Spearman ρ |
| 秩相关 | A4—A5 | — | — | 0.193 | Spearman ρ |
| 秩相关 | B1—C1 | — | — | 0.658 | Spearman ρ |
| 秩相关 | C1—C2 | — | — | -0.241 | Spearman ρ |
| 秩相关 | D1—D2 | — | — | 0.228 | Spearman ρ |
| 结构极差 | A2 | 0.606 | 0.873 | 0.268 | 最大−最小 |
| 结构极差 | A3 | 0.764 | 0.952 | 0.188 | 最大−最小 |
| 结构极差 | A4 | 0.667 | 1.000 | 0.333 | 最大−最小 |
| 结构极差 | A5 | 0.250 | 1.000 | 0.750 | 最大−最小 |

![图 S3　20×20 规范 Spearman 相关矩阵](assets/figures/fig_s3_normative_correlation_heatmap.png)

表 4-4 每个正交因素选取绝对变化最大的响应指标，完整 120 行明细见 [下载完整 CSV](assets/csv/05_normative_sensitivity.csv)。

### 表 4-4　六组正交因素的关键响应

| 因素 | 指标 | 低值 | 高值 | 变化量 | 量纲 | 响应 |
| --- | --- | --- | --- | --- | --- | --- |
| 容量冗余提升 | D5 | 0.436 | 0.361 | -0.075 | ms | changed |
| 承载分散对比 | A5 | 0.500 | 1.000 | 0.500 | ratio | changed |
| 跨簇拓扑对比 | D1 | 0.278 | 0.236 | -0.042 | ratio | changed |
| 打击强度递增 | C2 | 0.289 | 0.668 | 0.379 | ratio | changed |
| 仅收紧时限 | B1 | 1.000 | 0.000 | -1.000 | ratio | changed |
| 仅增切换时延 | C4 | 2.000 | 2.679 | 0.679 | s | changed |

![图 S4　逐行归一化色阶及原始变化量](assets/figures/fig_s4_normative_sensitivity_heatmap.png)

**本章实验小结。** 500 节点原搜索未知率 1.000，融合后 0.000；正预算切片保留 5/10 个未决场景。

## 5. 实验二：静态基线不可替代性与构型秩反转

表 5-1 展示确定性诊断反例。[下载完整 CSV](assets/csv/03_static_vs_dynamic_baselines.csv)

### 表 5-1　D1—D4c 核心诊断量

| 条件 | 策略 | M1a | M1b | M2 | Q_final | R_rec | ΔR | C_churn | CANCELLED |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | 不重构(No) | 1.000 | 1.000 | INFEASIBLE | 0.429 | 0.429 | 0.000 | — | — |
| D2 | 不重构(No) | 1.000 | 0.962 | FEASIBLE | 0.714 | 0.714 | 0.000 | — | — |
| D2 | 首次适配(FF) | 1.000 | 0.962 | FEASIBLE | 0.714 | 0.714 | 0.000 | — | — |
| D2 | 优先腾挪(PS) | 1.000 | 0.962 | FEASIBLE | 1.000 | 0.943 | 0.229 | 0.167 | — |
| D3_fast | 首次适配(FF) | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.900 | 0.400 | 0.167 | — |
| D3_late | 首次适配(FF) | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.750 | 0.250 | 0.167 | — |
| D4a_passive | 不重构(No) | 1.000 | 1.000 | INFEASIBLE | 0.850 | 0.850 | 0.000 | — | — |
| D4a_active | 首次适配(FF) | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.850 | 0.600 | 0.167 | — |
| D4b | _MinimalBindingChange | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.900 | 0.400 | 0.167 | — |
| D4b | _ExtraHealthyBindingChange | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.900 | 0.400 | 0.333 | — |
| D4c-1_sequential | 首次适配(FF) | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.880 | 0.300 | — | 0 |
| D4c-1_cancelled | 首次适配(FF) | 1.000 | 1.000 | FEASIBLE | 1.000 | 0.880 | 0.350 | — | 1 |
| D4c-2_M2_在途方案失效被抢占 | 首次适配(FF) | 1.000 | 1.000 | FEASIBLE | 0.714 | 0.714 | 0.000 | — | 1 |
| D4c-2_M3_部分恢复后再遭打击 | 首次适配(FF) | 1.000 | 1.000 | INFEASIBLE | 0.571 | 0.500 | 0.238 | — | 0 |

### 表 5-2　三构型 hub / multi_wave 秩反转

| 扰动 | 构型 | M1a | M1b | M2 | R_rec | ΔR | P_act | FF 反转 | PS 反转 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hub | 集中承载 | 0.800 | 0.638 | [0.000, 0.000] | 0.513 | 0.000 | 0.000 | 10/10 | 10/10 |
| multi_wave | 集中承载 | 0.737 | 0.304 | [0.000, 0.000] | 0.756 | 0.170 | — | — | — |
| hub | 均衡分散 | 0.480 | 0.173 | [1.000, 1.000] | 0.867 | 0.533 | 1.000 | 10/10 | 10/10 |
| multi_wave | 均衡分散 | 0.550 | 0.221 | [1.000, 1.000] | 0.883 | 0.296 | — | — | — |
| hub | 跨簇连边 | 0.800 | 0.638 | [1.000, 1.000] | 0.867 | 0.533 | 1.000 | 10/10 | 10/10 |
| multi_wave | 跨簇连边 | 0.780 | 0.596 | [1.000, 1.000] | 0.880 | 0.293 | — | — | — |

![图 S2　静态连通度与动态韧性分离](assets/figures/fig_s2_static_vs_dynamic_reversal.png)

**本章实验小结。** 同构型 hub 破除并列后的反转计数为 FF 10/10、PS 10/10；静态连通与全过程韧性须分别报告。

## 6. 实验三：空战空间网络、角色打击与覆盖包线

完整结构、压制和角色打击数据见 [下载完整 CSV](assets/csv/06_air_combat_spatial_and_role_strikes.csv)。

### 表 6-1　30/100/500 节点空间网络结构

| 节点 | 资源 | E_phys | E_active | 平均边长/km | 跨组边比 | S容量 | D容量 | A容量 | A2 | A5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 90 | 551 | 150 | 39.290 | 0.253 | 42 | 60 | 39 | 0.802 | 1.000 |
| 100 | 300 | 6028 | 500 | 22.708 | 0.540 | 140 | 200 | 130 | 0.802 | 1.000 |
| 500 | 1500 | 154921 | 2500 | 11.630 | 0.796 | 700 | 1000 | 650 | 0.802 | 0.970 |

### 表 6-2　代表性圆心压制与等数量角色打击

| 条件 | 样本 | p_impact | M1a | R_no | FF R_rec | ρ_aff | FF P_act | P_unk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 后方 r=45km | 1 | 1.000 | 0.960 | 0.733 | 0.947 | 1.000 | 1.000 | 0.000 |
| 中段 r=45km | 1 | 1.000 | 0.870 | 0.733 | 0.947 | 1.000 | 1.000 | 0.000 |
| 前沿 r=45km | 1 | 1.000 | 0.760 | 0.600 | 0.920 | 1.000 | 1.000 | 0.000 |
| 预警指挥 | 1 | 1.000 | 0.900 | 0.333 | 0.867 | 1.000 | 1.000 | 0.000 |
| 有人多用途 | 10 | 1.000 | 0.900 | 0.813 | 0.963 | 1.000 | 1.000 | 0.000 |
| 无人感知 | 10 | 1.000 | 0.900 | 0.837 | 0.967 | 1.000 | 1.000 | 0.000 |
| 随机抽损 | 10 | 1.000 | 0.900 | 0.677 | 0.935 | 1.000 | 1.000 | 0.000 |

覆盖包线配对、渐进耗损与四策略数据见 [下载完整 CSV](assets/csv/07_spatial_coverage_ablation_and_profiles.csv)。

### 表 6-3　Coverage OFF/ON 与紧时限恢复

| 类型 | 条件 | 覆盖 | 策略 | P_pot | P_unk | P_act | ρ_aff | R_rec | P_late |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 扇区渐进耗损 | y_cut=60km | OFF | 首次适配(FF) | [1.000, 1.000] | 0.000 | 1.000 | 1.000 | 0.937 | — |
| 扇区渐进耗损 | y_cut=60km | ON | 首次适配(FF) | [1.000, 1.000] | 0.000 | 1.000 | 1.000 | 0.937 | — |
| 扇区渐进耗损 | y_cut=95km | OFF | 首次适配(FF) | [1.000, 1.000] | 0.000 | 1.000 | 1.000 | 0.903 | — |
| 扇区渐进耗损 | y_cut=95km | ON | 首次适配(FF) | [0.000, 1.000] | 1.000 | 0.000 | 0.882 | 0.857 | — |
| 扇区渐进耗损 | y_cut=125km | OFF | 首次适配(FF) | [1.000, 1.000] | 0.000 | 1.000 | 1.000 | 0.874 | — |
| 扇区渐进耗损 | y_cut=125km | ON | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.000 | 0.636 | 0.691 | — |
| 四策略时限对照 | Coverage ON H=12 Tmax=3.5 | ON | 不重构(No) | [1.000, 1.000] | 0.000 | 0.000 | 0.000 | 0.752 | 0.000 |
| 四策略时限对照 | Coverage ON H=12 Tmax=3.5 | ON | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.000 | 0.905 | 1.000 |
| 四策略时限对照 | Coverage ON H=12 Tmax=3.5 | ON | 优先腾挪(PS) | [1.000, 1.000] | 0.000 | 0.000 | 0.000 | 0.905 | 1.000 |
| 四策略时限对照 | Coverage ON H=12 Tmax=3.5 | ON | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.833 | 0.833 | 0.931 | 0.167 |

![图 S5　空间部署、角色打击与覆盖包线](assets/figures/fig_s5_air_combat_spatial_and_coverage.png)

**本章实验小结。** y_cut=125 km 时 OFF 的 P_act=1.000，ON 的 P_act=0.000；ON 的受扰任务仍有 0.636 的部分恢复。

## 7. 实验四：受控设计闭环与 500 节点规模验证

五构型严格同预算；独立诊断与冻结验证指纹交集为 0。完整记录见 [下载完整 CSV](assets/csv/08_design_optimization_loop_100_and_500.csv)。

### 表 7-1　100/500 节点五构型同预算静态指标

| 节点 | 构型 | 资源 | E_active | S容量 | D容量 | A容量 | A2 | A5 | 跨组边比 | 核心槽 cap≥2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | G_base | 300 | 500 | 140 | 200 | 130 | 0.802 | 0.500 | 0.320 | 0.875 |
| 100 | V1 | 300 | 500 | 140 | 200 | 130 | 0.802 | 0.500 | 0.320 | 0.438 |
| 100 | V2 | 300 | 500 | 140 | 200 | 130 | 0.802 | 1.000 | 0.546 | 0.875 |
| 100 | V12 | 300 | 500 | 140 | 200 | 130 | 0.802 | 1.000 | 0.546 | 0.438 |
| 100 | V3 | 300 | 500 | 140 | 200 | 130 | 0.802 | 0.500 | 0.650 | 0.875 |
| 500 | G_base | 1500 | 2500 | 700 | 1000 | 650 | 0.802 | 0.500 | 0.320 | 0.875 |
| 500 | V1 | 1500 | 2500 | 700 | 1000 | 650 | 0.802 | 0.500 | 0.320 | 0.438 |
| 500 | V2 | 1500 | 2500 | 700 | 1000 | 650 | 0.802 | 0.970 | 0.796 | 0.875 |
| 500 | V12 | 1500 | 2500 | 700 | 1000 | 650 | 0.802 | 0.970 | 0.796 | 0.438 |
| 500 | V3 | 1500 | 2500 | 700 | 1000 | 650 | 0.802 | 0.500 | 0.805 | 0.875 |

### 表 7-2　G_base 独立诊断集短板归因

| 工况 | 样本 | NC2 不可行 | P_pot | P_unk | SN P_act | P_late | R_rec | 容量短板 | 链路短板 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive | 3 | 3 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.643 | True | True |
| jamming | 3 | 0 | [1.000, 1.000] | 0.000 | 0.333 | 0.667 | 0.883 | True | True |

### 表 7-3　100 节点冻结验证与运行/体系增益

| 工况 | 构型 | 策略 | P_pot | P_act | ρ_aff | R_rec | 运行 ΔR | 体系 ΔP_act | 体系 ΔR_rec | 四维支配 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V_A1_adaptive_strike_k10 | G_base | 首次适配(FF) | [1.000, 1.000] | 1.000 | 1.000 | 0.747 | 0.461 | — | — | — |
| V_A1_adaptive_strike_k10 | G_base | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.920 | 0.694 | 0.408 | — | — | — |
| V_A1_adaptive_strike_k10 | V1 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.700 | 0.415 | -1.000 | -0.046 | B_DOMINATES_A |
| V_A1_adaptive_strike_k10 | V1 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 1.000 | 0.728 | 0.442 | 1.000 | 0.034 | A_DOMINATES_B |
| V_A1_adaptive_strike_k10 | V2 | 首次适配(FF) | [1.000, 1.000] | 1.000 | 1.000 | 0.747 | 0.461 | 0.000 | 0.000 | TIE |
| V_A1_adaptive_strike_k10 | V2 | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.000 | 0.724 | 0.438 | 0.000 | 0.030 | A_DOMINATES_B |
| V_A1_adaptive_strike_k10 | V12 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.675 | 0.390 | -1.000 | -0.071 | B_DOMINATES_A |
| V_A1_adaptive_strike_k10 | V12 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 1.000 | 0.736 | 0.450 | 1.000 | 0.041 | A_DOMINATES_B |
| V_A1_adaptive_strike_k10 | V3 | 首次适配(FF) | [1.000, 1.000] | 1.000 | 1.000 | 0.747 | 0.461 | 0.000 | 0.000 | TIE |
| V_A1_adaptive_strike_k10 | V3 | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.920 | 0.694 | 0.408 | 0.000 | 0.000 | TIE |
| V_A2_adaptive_strike_k14 | G_base | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.225 | 0.524 | 0.238 | — | — | — |
| V_A2_adaptive_strike_k14 | G_base | 空间近邻(SN) | [0.000, 0.000] | 0.000 | 0.680 | 0.578 | 0.292 | — | — | — |
| V_A2_adaptive_strike_k14 | V1 | 首次适配(FF) | [1.000, 1.000] | 0.875 | 0.875 | 0.694 | 0.408 | 0.875 | 0.170 | TRADE_OFF_INCOMPARABLE |
| V_A2_adaptive_strike_k14 | V1 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 1.000 | 0.717 | 0.431 | 1.000 | 0.139 | A_DOMINATES_B |
| V_A2_adaptive_strike_k14 | V2 | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.330 | 0.556 | 0.271 | 0.000 | 0.032 | A_DOMINATES_B |
| V_A2_adaptive_strike_k14 | V2 | 空间近邻(SN) | [0.000, 0.000] | 0.000 | 0.750 | 0.606 | 0.320 | 0.000 | 0.028 | TRADE_OFF_INCOMPARABLE |
| V_A2_adaptive_strike_k14 | V12 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.681 | 0.395 | 0.000 | 0.157 | A_DOMINATES_B |
| V_A2_adaptive_strike_k14 | V12 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 1.000 | 0.732 | 0.446 | 1.000 | 0.154 | TRADE_OFF_INCOMPARABLE |
| V_A2_adaptive_strike_k14 | V3 | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.225 | 0.524 | 0.238 | 0.000 | 0.000 | TIE |
| V_A2_adaptive_strike_k14 | V3 | 空间近邻(SN) | [0.000, 0.000] | 0.000 | 0.680 | 0.578 | 0.292 | 0.000 | 0.000 | TIE |
| V_B_paired_ew_jamming | G_base | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.852 | 0.209 | — | — | — |
| V_B_paired_ew_jamming | G_base | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.000 | 0.879 | 0.236 | — | — | — |
| V_B_paired_ew_jamming | V1 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.856 | 0.213 | 0.000 | 0.004 | A_DOMINATES_B |
| V_B_paired_ew_jamming | V1 | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.000 | 0.878 | 0.235 | 0.000 | -0.001 | TRADE_OFF_INCOMPARABLE |
| V_B_paired_ew_jamming | V2 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.854 | 0.211 | 0.000 | 0.002 | A_DOMINATES_B |
| V_B_paired_ew_jamming | V2 | 空间近邻(SN) | [1.000, 1.000] | 0.375 | 0.375 | 0.883 | 0.240 | 0.375 | 0.004 | A_DOMINATES_B |
| V_B_paired_ew_jamming | V12 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.855 | 0.212 | 0.000 | 0.003 | A_DOMINATES_B |
| V_B_paired_ew_jamming | V12 | 空间近邻(SN) | [1.000, 1.000] | 0.375 | 0.375 | 0.884 | 0.241 | 0.375 | 0.005 | A_DOMINATES_B |
| V_B_paired_ew_jamming | V3 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.852 | 0.209 | 0.000 | 0.000 | TIE |
| V_B_paired_ew_jamming | V3 | 空间近邻(SN) | [1.000, 1.000] | 0.000 | 0.000 | 0.879 | 0.236 | 0.000 | 0.000 | TIE |
| V_C_multi_wave | G_base | 首次适配(FF) | [0.750, 0.875] | 0.125 | 0.042 | 0.435 | 0.078 | — | — | — |
| V_C_multi_wave | G_base | 空间近邻(SN) | [0.750, 0.875] | 0.000 | 0.115 | 0.443 | 0.087 | — | — | — |
| V_C_multi_wave | V1 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.416 | 0.059 | -0.125 | -0.019 | — |
| V_C_multi_wave | V1 | 空间近邻(SN) | [1.000, 1.000] | 0.500 | 0.167 | 0.449 | 0.093 | 0.500 | 0.006 | — |
| V_C_multi_wave | V2 | 首次适配(FF) | [0.875, 1.000] | 0.625 | 0.208 | 0.452 | 0.095 | 0.500 | 0.017 | — |
| V_C_multi_wave | V2 | 空间近邻(SN) | [0.875, 1.000] | 0.500 | 0.243 | 0.453 | 0.096 | 0.500 | 0.009 | — |
| V_C_multi_wave | V12 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.415 | 0.058 | -0.125 | -0.020 | — |
| V_C_multi_wave | V12 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 0.333 | 0.467 | 0.110 | 1.000 | 0.023 | — |
| V_C_multi_wave | V3 | 首次适配(FF) | [0.750, 0.875] | 0.125 | 0.042 | 0.435 | 0.078 | 0.000 | 0.000 | — |
| V_C_multi_wave | V3 | 空间近邻(SN) | [0.750, 0.875] | 0.000 | 0.115 | 0.443 | 0.087 | 0.000 | 0.000 | — |

![图 S6　100 节点受控设计闭环](assets/figures/fig_s6_design_optimization_loop_100.png)

### 表 7-4　500 节点 / 1500 资源规模验证

| 构型 | 策略 | P_pot | P_act | ρ_aff | R_rec | 运行 ΔR | 体系 ΔP_act | 体系 ΔR_rec | T_cpu/ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_base | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.704 | 0.579 | 0.294 | — | — | 15.474 |
| G_base | 优先腾挪(PS) | [0.000, 0.000] | 0.000 | 0.152 | 0.591 | 0.306 | — | — | 32.775 |
| G_base | 空间近邻(SN) | [0.000, 0.000] | 0.000 | 0.760 | 0.623 | 0.338 | — | — | 24.255 |
| V1 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.687 | 0.401 | 0.000 | 0.108 | 15.364 |
| V1 | 优先腾挪(PS) | [1.000, 1.000] | 0.000 | 0.000 | 0.680 | 0.395 | 0.000 | 0.089 | 12.544 |
| V1 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 1.000 | 0.727 | 0.441 | 1.000 | 0.103 | 43.802 |
| V2 | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.704 | 0.582 | 0.296 | 0.000 | 0.003 | 27.373 |
| V2 | 优先腾挪(PS) | [0.000, 0.000] | 0.000 | 0.152 | 0.592 | 0.306 | 0.000 | 0.001 | 67.287 |
| V2 | 空间近邻(SN) | [0.000, 0.000] | 0.000 | 0.760 | 0.623 | 0.338 | 0.000 | 0.000 | 24.735 |
| V12 | 首次适配(FF) | [1.000, 1.000] | 0.000 | 0.000 | 0.675 | 0.389 | 0.000 | 0.096 | 30.189 |
| V12 | 优先腾挪(PS) | [1.000, 1.000] | 0.000 | 0.000 | 0.670 | 0.384 | 0.000 | 0.078 | 40.339 |
| V12 | 空间近邻(SN) | [1.000, 1.000] | 1.000 | 1.000 | 0.733 | 0.447 | 1.000 | 0.109 | 36.230 |
| V3 | 首次适配(FF) | [0.000, 0.000] | 0.000 | 0.704 | 0.579 | 0.294 | 0.000 | 0.000 | 16.170 |
| V3 | 优先腾挪(PS) | [0.000, 0.000] | 0.000 | 0.152 | 0.591 | 0.306 | 0.000 | 0.000 | 31.087 |
| V3 | 空间近邻(SN) | [0.000, 0.000] | 0.000 | 0.760 | 0.623 | 0.338 | 0.000 | 0.000 | 24.177 |

![图 S7　500 节点规模验证](assets/figures/fig_s7_scale_500_verification.png)

**本章实验小结。** 500 节点 V12/SN 的融合潜力下界 1.000、P_act=1.000、相对 G_base 的体系 ΔR_rec=0.109；潜力与策略兑现分别解释。

## 8. 方法论边界、假设与数据文件索引

空间位置、通信半径、作用距离和切换时延均为参数化研究假设。UNKNOWN 表示未决；受控预声明构型不等于自动全局寻优；T_cpu 是墙钟测量，随机器负载波动。

### 完整 CSV 数据

- [01_indicator_system_20_and_gains.csv](assets/csv/01_indicator_system_20_and_gains.csv)

- [02_evidence_fusion_and_unknown_slice.csv](assets/csv/02_evidence_fusion_and_unknown_slice.csv)

- [03_static_vs_dynamic_baselines.csv](assets/csv/03_static_vs_dynamic_baselines.csv)

- [04_normative_correlation_20x20.csv](assets/csv/04_normative_correlation_20x20.csv)

- [05_normative_sensitivity.csv](assets/csv/05_normative_sensitivity.csv)

- [06_air_combat_spatial_and_role_strikes.csv](assets/csv/06_air_combat_spatial_and_role_strikes.csv)

- [07_spatial_coverage_ablation_and_profiles.csv](assets/csv/07_spatial_coverage_ablation_and_profiles.csv)

- [08_design_optimization_loop_100_and_500.csv](assets/csv/08_design_optimization_loop_100_and_500.csv)

### JSON 与配图

- [evaluation_summary_bundle.json](assets/json/evaluation_summary_bundle.json)

- [fig_s1_evidence_fusion_and_b4.png](assets/figures/fig_s1_evidence_fusion_and_b4.png)

- [fig_s1_evidence_fusion_and_b4.svg](assets/figures/fig_s1_evidence_fusion_and_b4.svg)

- [fig_s2_static_vs_dynamic_reversal.png](assets/figures/fig_s2_static_vs_dynamic_reversal.png)

- [fig_s2_static_vs_dynamic_reversal.svg](assets/figures/fig_s2_static_vs_dynamic_reversal.svg)

- [fig_s3_normative_correlation_heatmap.png](assets/figures/fig_s3_normative_correlation_heatmap.png)

- [fig_s3_normative_correlation_heatmap.svg](assets/figures/fig_s3_normative_correlation_heatmap.svg)

- [fig_s4_normative_sensitivity_heatmap.png](assets/figures/fig_s4_normative_sensitivity_heatmap.png)

- [fig_s4_normative_sensitivity_heatmap.svg](assets/figures/fig_s4_normative_sensitivity_heatmap.svg)

- [fig_s5_air_combat_spatial_and_coverage.png](assets/figures/fig_s5_air_combat_spatial_and_coverage.png)

- [fig_s5_air_combat_spatial_and_coverage.svg](assets/figures/fig_s5_air_combat_spatial_and_coverage.svg)

- [fig_s6_design_optimization_loop_100.png](assets/figures/fig_s6_design_optimization_loop_100.png)

- [fig_s6_design_optimization_loop_100.svg](assets/figures/fig_s6_design_optimization_loop_100.svg)

- [fig_s7_scale_500_verification.png](assets/figures/fig_s7_scale_500_verification.png)

- [fig_s7_scale_500_verification.svg](assets/figures/fig_s7_scale_500_verification.svg)
