# SSW：杀伤网全局动态重构能力评价 V2.0.1

本项目以 350 km × 350 km 固定区域的 32 节点、12 任务 SDIT 杀伤网为基准，研究扰动后**全网任务联合配置**的动态重构能力。任务路径为 T→S→D→I→T；模型仅使用 TS、SD、DI、IT 四类有向关系。M0、RA、Greedy、GA、ACO 是评价对照策略，均服从同一全局容量与路径约束。

程序记录规划、部署和逐事件效能演化，计算四维 16 项指标、AHP—熵权组合评分，并独立回放导出结果。环境合成参数不代表真实装备性能；正式比较需固定计算机、Python 环境、算法预算和预先确定的样本量。

## 环境与运行

所有 Python 命令使用 `ssw` Conda 环境。输出目录必须为空；每次运行使用新的目录。

首次在该环境使用源码布局时，先运行 `conda run --no-capture-output -n ssw python -m pip install -e .`。当前工作环境已经可以直接导入 `ssw`。

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
$runOutput = "outputs/run_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda run --no-capture-output -n ssw python -m ssw.cli --output $runOutput --seeds 1001 --budget 100 --horizon 100
```

源码未安装时，可用 `conda run --no-capture-output -n ssw python examples/run_single_case.py --output $runOutput`。`--svg` 可同时导出矢量图。输出包含 `tables/` 逐样本 CSV、`metric_summary.csv`、`paired_comparison.csv`、环境与评价配置快照、权重记录、`verification_report.json` 和六张 300 DPI 图片。

## 代码位置

`src/ssw/models.py`、`environment.py`、`topology.py`、`paths.py`、`constraints.py` 定义环境及统一合法性；`reconstruction/` 定义完整 `GlobalPlan` 和对照策略；`disturbances.py`、`simulation.py`、`effectiveness.py` 处理扰动、事件和效能；`evaluation/` 计算指标与得分；`experiments/` 组织配对样本和导出；`verification.py` 独立复核；`plotting.py` 读取结果绘图；`cli.py` 是正式入口。

详细口径见[架构](docs/project_architecture.md)、[环境](docs/model_environment.md)、[全局重构](docs/global_reconfiguration.md)、[评价方法](docs/evaluation_method.md)和[实验规程](docs/experiment_protocol.md)。旧模型及试验结果已移至 `C:\Users\HPK\Desktop\ssw_legacy_v2_20261222\` 保留，不得与 V2.0 数据混合统计。
