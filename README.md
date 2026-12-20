# SSW：一套 SDIT 模型、两个实验方向

本项目使用唯一的 SDIT 节点、边、CL1–CL7 循环、动态状态、故障、操作与仿真实现。`src/ssw/experiments` 下的公共层提供案例、候选目录、约束和顺序执行；两个方向分别研究**动态重构能力如何评价**与**补网重构算法如何改进**。

| 位置 | 内容 | 说明 |
|---|---|---|
| [`src/ssw`](src/ssw) | 核心模型、`effectiveness.py`、`evaluation.py` | [模型和评价口径](docs/core_model.md) |
| [`experiments/common`](src/ssw/experiments/common) | 案例、候选目录、容量约束、方案执行 | [依赖与接口](docs/experiment_architecture.md) |
| [`experiments/capability_evaluation`](src/ssw/experiments/capability_evaluation) | 八类扰动、RA/Greedy/GA/ACO、第三章评价 | [实验协议与命令](docs/capability_evaluation.md) |
| [`experiments/reconstruction_algorithm`](src/ssw/experiments/reconstruction_algorithm) | D/I 同时失效、补网、NSGA-III、Pareto 指标 | [实验协议与命令](docs/reconstruction_algorithm.md) |

所有 Python 命令都在 PowerShell 中通过 `ssw` Conda 环境运行：

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
conda run --no-capture-output -n ssw python examples/chapter2_demo.py
conda run --no-capture-output -n ssw python examples/chapter3_demo.py
```

能力评估入口位于 [`examples/capability_evaluation`](examples/capability_evaluation)，补网算法入口位于 [`examples/reconstruction_algorithm`](examples/reconstruction_algorithm)。新结果分别写入 `outputs/capability_evaluation/` 和 `outputs/reconstruction_algorithm/`；第二章示例保留在 `outputs/chapter2_demo/`。历史文件按方向归档，内容与原元数据均未改；[迁移清单](outputs/migration_manifest.json)记录旧路径、新路径与逐文件 SHA-256。新实验请使用各方向文档中的新目录，不要在历史目录续跑。

第四章能力评估修订版加入确定性初始网络重试、候选全量保留边界、逐种子压缩检查点与严格续跑、目标级效能导出及独立事件回放校验。正式 30 种子实验需先通过三项同源码准入检查；完整命令和数据口径见[能力评估实验说明](docs/capability_evaluation.md)。开发验收只执行短测试和单种子 smoke，不自动运行长批量正式实验。
