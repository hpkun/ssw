# SSW 实验工程结构

项目只维护一套 `ssw` SDIT 节点、边、CL1–CL7、状态、故障、操作、仿真和任务效能实现。两个研究方向在 `src/ssw/experiments` 内独立组织：

| 包 | 职责 | 可依赖 |
|---|---|---|
| `common` | 角色分组案例、候选目录、容量与配置约束、顺序方案执行 | `ssw` 核心模型与 `effectiveness` |
| `capability_evaluation` | 八类扰动、RA/Greedy/GA/ACO、第三章能力评价、统计、绘图与校验 | 核心层、`common`、`ssw.evaluation` |
| `reconstruction_algorithm` | D/I 同时失效、局部补网、NSGA-III、Pareto 指标、绘图与校验 | 核心层、`common` |

依赖只能从方向包指向 `common` 和核心层。`common` 不导入方向包；B 不导入 A 或 `ssw.evaluation`；核心层不反向导入实验包。`tests/common/test_architecture.py` 自动检查这些边界。

`common.candidate_catalog` 只负责 CL1–CL7 候选的完整计数与显式采样。`common.assignment_constraints` 只负责未受影响任务占用、容量、节点与边可用性及配置合法性。A 的 `CapabilityEvaluationProblem` 使用网络任务效能 `P` 作为单目标；B 的 `PatchingProblem` 保留自身的方案修复和 TR/RC/TD 目标。B 可记录 `P(t)` 作执行诊断，但不计算第三章综合评分。

`common.plan_executor.execute_plan` 接收故障、受损状态、受影响目标和方案，按原有操作顺序生成事件、快照、实际成本和时间。A 的 `recovery_evaluator.execute_recovery` 在此基础上调用第三章评价；B 的代表方案仅保存执行轨迹、事件成本、操作时间和 `P(t)`。

迁移没有修改核心模型、故障选择、候选采样、搜索预算或目标函数。固定种子回归测试保存了迁移前的网络、A 场景/候选/搜索/执行和 B 场景/修复区/候选/Pareto 摘要，逐项验证迁移后等价。历史结果只移动路径，`parameters.json` 等原始文件不改；[迁移清单](../outputs/migration_manifest.json)记录每个文件的旧路径、新路径、大小、时间戳和 SHA-256。新运行请使用各方向的新输出目录，历史运行签名不会因目录迁移而被重新标记。
