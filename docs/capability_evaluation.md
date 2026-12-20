# 动态重构能力评估实验

此方向使用 68/136/204 节点角色分组案例、A10/A20/A30、B、C05/C10/C15、D 八类扰动，以及 M0、RA、Greedy、GA、ACO 单目标基准。搜索目标是网络任务效能 `P`；方案经公共顺序执行器产生实际事件，再由 `ssw.evaluation` 计算 Er、Tr、Teq、Et、Cr、Rb、Cref、Uc、Q。事件成本、仿真时间 `Tr` 与搜索 CPU 时间分别记录。

默认网络种子为 1001–1030，评价预算为 5000，候选保留量为每目标每模板 256。候选目录遍历并记录完整计数，有限保留量是高效能候选加蓄水池样本的明确近似；不能据此宣称全候选空间最优。随机算法在同一网络与扰动条件下重复三次，统计先合并同网络重复，再对独立网络计算均值、标准差和双侧 95% Student-t 区间。图表与校验器只读取导出文件。

```powershell
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_revision_pilot.py
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_run.py --output outputs/capability_evaluation/main
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_plot.py outputs/capability_evaluation/main
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_verify.py outputs/capability_evaluation/main
```

`chapter4_run.py` 支持 `--seeds`、`--phases`、`--budget`、`--horizon`、`--candidate-limit`。严格初始配置在部分预设种子上可能因搜索预算耗尽而停止；预算耗尽不是不可行性证明，不能静默重抽。仅显式使用 `--exploratory-budget-resample` 才允许探索性重抽，并在元数据中标注。`--formal-approved` 只适用于完整严格协议且前置候选与观察窗验收已完成的情况。

历史 A 文件已移至 `outputs/capability_evaluation/`，原目录名、文件内容与正式/探索性元数据均保留。`outputs/migration_manifest.json` 提供路径映射。新实验输出请使用 `main/`、`pilot/` 或新的自定义目录；不要将旧目录当作新代码的可续跑缓存。
