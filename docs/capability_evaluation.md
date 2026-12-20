# 动态重构能力评估实验

此方向使用 68/136/204 节点角色分组案例、A10/A20/A30、B、C05/C10/C15、D 八类扰动，以及 M0、RA、Greedy、GA、ACO 单目标基准。搜索目标是网络任务效能 `P`；方案经公共顺序执行器产生实际事件，再由 `ssw.evaluation` 计算 Er、Tr、Teq、Et、Cr、Rb、Cref、Uc、Q。事件成本、仿真时间 `Tr` 与搜索 CPU 时间分别记录。

默认空战环境为 `air_combat_v2`：12 组资源的节点级启用成本、容量及能力由公共环境配置写入网络，3 组目标分别保存威胁度、恢复优先级和相对路径时限。主实验 `task_weight=1`，威胁度不参与 `P(t)`。`Cref` 从生成网络中 S/D/I 各类型节点的实际成本求参考均值。路径时延是循环各边的相对传输时延诊断，`Tr` 仍由配置事件时间决定。

新输出的 `parameters.json` 按规模保存完整环境配置，网络快照保存环境和逐目标属性。`network_summary.csv` 的 `group_statistics` 记录 12 组数量、能力、容量、启用成本和初始容量使用率；`scenario_summary.csv` 记录故障组、关系与受影响目标类别；`target_effectiveness.csv` 增加目标类别、威胁度、权重、优先级、时限、最终路径时延及达标标记。环境版本与源码哈希进入协议，旧输出不能续跑，需使用新目录并重新生成准入证据。

默认网络种子为 1001–1030，评价预算为 5000，候选保留量为每目标每模板 256。候选目录遍历并记录完整计数，有限保留量是高效能候选加蓄水池样本的明确近似；不能据此宣称全候选空间最优。随机算法在同一网络与扰动条件下重复三次，统计先合并同网络重复，再对独立网络计算均值、标准差和双侧 95% Student-t 区间。图表与校验器只读取导出文件。

```powershell
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_revision_pilot.py
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_run.py --output outputs/capability_evaluation/main
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_plot.py outputs/capability_evaluation/main
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_verify.py outputs/capability_evaluation/main
```

`chapter4_run.py` 支持 `--seeds`、`--phases`、`--budget`、`--horizon`、`--candidate-limit` 和 `--resume`。初始配置搜索耗尽预算时记录 `SEARCH_BUDGET_EXHAUSTED` 并按 `_attempt_rng(seed, attempt)` 确定性重试，最多 200 次；仍未成功则显式报 `GENERATION_FAILED`，不跳过种子。候选数不超过 K 时完整保留，超过 K 才采样，`sampled` 记录实际情况。新运行使用空目录；续跑校验协议和源码 SHA-256，并验证每份压缩检查点。历史输出不覆盖。

正式准入锁定种子 1001–1030、五阶段、预算 5000、K=1024、H=160、初始搜索预算 100000、最多 200 次尝试。必须先在同一源码下生成 30 种子初始网络预检、五种子 K=128/256/512/1024 候选敏感性、五种子 A30/H160 pilot 三份 `PASS` 证据；`--formal-approved` 本身不能跳过审查。以下长批量命令由使用者依次运行，本项目开发验收只运行短测试与 smoke：

```powershell
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_preflight.py --output outputs/capability_evaluation/revision_v4_generator_preflight
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_candidate_sensitivity.py --output outputs/capability_evaluation/revision_v4_candidate_sensitivity --limits 128 256 512 1024 --budget 5000
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_revision_pilot.py --output outputs/capability_evaluation/revision_v4_h160_a30_pilot --scenarios A30 --candidate-limit 1024 --budget 5000 --trial-horizon 160
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_run.py --output outputs/capability_evaluation/revision_v4_formal --phases 1 2 3 4 5 --budget 5000 --candidate-limit 1024 --horizon 160 --admission-dir outputs/capability_evaluation --formal-approved
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_verify.py outputs/capability_evaluation/revision_v4_formal
conda run --no-capture-output -n ssw python examples/capability_evaluation/chapter4_plot.py outputs/capability_evaluation/revision_v4_formal
```

中断后在相同源码下给运行命令追加 `--resume`。`target_effectiveness.csv` 提供逐运行、逐目标的 `E0/Ed/Eplan/EH`。超过 4 MB 的事件、曲线、收敛表自动压缩为 `.csv.gz`；网络快照超过 4 MB 时写为由 `network_snapshots.parts.json` 索引的 gzip 分片。绘图和校验器兼容原始及压缩格式。默认图表只输出 300 DPI PNG，需要 SVG 时加 `--svg`。校验器从保存的网络和事件独立回放并复算目标效能、成本和第三章指标。场景比较图标注独立网络样本数；容量比较按同种子配对并显示均值、标准差与 95% 区间。正式候选发生采样时结果标记为 `FORMAL_APPROXIMATE`，不能称为全候选最优。

历史 A 文件已移至 `outputs/capability_evaluation/`，原目录名、文件内容与正式/探索性元数据均保留。`outputs/migration_manifest.json` 提供路径映射。新实验输出请使用 `main/`、`pilot/` 或新的自定义目录；不要将旧目录当作新代码的可续跑缓存。
