# SSW：固定区域联合防空杀伤网动态重构能力评价

本项目以 350 km × 350 km 二维区域中的固定 32 节点环境为研究对象：7 个感知节点、5 个决策节点、8 个作用节点和 12 个目标任务。基础任务路径为 `T→S→D→I→T`，只使用四类必要有向关系。环境参数及来源统一保存在 [`data/air_defense_32.json`](data/air_defense_32.json)。

程序完整枚举任务路径，校验节点状态、关系、能力门槛、时限及全局容量；对同一扰动分别运行 M0、RA、Greedy、GA、ACO，记录执行事件和任务效能，计算四维 17 项原始指标、标准化值、AHP—熵权组合权重、四维得分及门槛约束综合得分 `Q*`。`P(t)` 作为独立的系统效能时间线输出。

## 运行

所有 Python 命令都使用 `ssw` Conda 环境。在 PowerShell 中：

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
$runOutput = "outputs/capability_evaluation/run_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda run --no-capture-output -n ssw python examples/air_defense_demo.py --output $runOutput --seeds 1001 --budget 100 --horizon 30
```

示例会生成逐样本 CSV、环境与权重快照、`verification_report.json` 及六张 300 DPI PNG。输出目录必须为空；每次重跑请使用新的目录。按需增加 `--seeds`、调整 `--budget`、`--horizon` 或 `--alpha`，使用 `--svg` 同时输出矢量图。正式多种子比较应先检查预实验波动，再确定样本量。详见[新模型和实验说明](docs/air_defense_v2.md)。

## 代码与历史材料

`src/ssw/air_defense.py` 维护固定环境、关系、路径和统一校验；`air_simulation.py` 处理扰动与操作；`air_indicators.py` 计算指标与权重；`air_strategies.py` 提供对照方案；`air_runner.py`、`air_verification.py`、`air_plotting.py` 负责导出、复核和绘图。`src/ssw/experiments/capability_evaluation/` 提供对应公开入口。

旧模型源码、测试、示例及文档已移入 [`archive_legacy/`](archive_legacy)。旧实验输出保留原位置，不能与 32 节点新版结果合并统计。
