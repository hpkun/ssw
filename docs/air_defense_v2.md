# 32 节点区域联合防空评价口径

数据源为 `data/air_defense_32.json`，坐标与范围单位为 km，节点响应、关系传输和配置生效时间单位为 s，成本为无量纲相对值。S、D、I、T 节点数依次为 7、5、8、12。T→S 表示探测覆盖，S→D 表示信息上传，D→I 同时要求距离与指挥权限，I→T 表示作用覆盖。只有 S→D 主动建链/释放计入信息连接调整成本，D→I 改变由任务资源解绑/绑定成本体现。

候选路径在空间、健康、能力门槛及任务时限约束下完整枚举。联合配置另行检查同一资源在全部任务中的占用。扰动仅允许当前可用的 S/D/I 节点或当前有效且已被任务使用的 SD 边，不允许 T 节点故障。复合扰动为一个在用 D 节点和一条与其不相连、原本有效且在用的 SD 边同刻失效；无独立组合时场景生成报错。同一场景五种策略共享固定网络、任务和故障对象，种子只控制故障抽样及随机策略。M0 是不重构基线。

任务效能为所选路径 S、D、I 三节点能力系数乘积，必要资源或连接失效时为 0；`P(t)` 是任务权重加权均值。原始指标包括潜力 `RSC/NAR/LCR/ALN`，效率 `Tresp/Tplan/Texec/Vrec`，有效性 `Svalid/TCR/ATR/NER/FTR`，经济与资源协调 `CAI/CBI/CLI/RLB`。原始 NA 保留为空单元格；未响应、未启动规划或未完成执行均不虚构耗时。已确认的结构性失败在标准化效率评分中记 0，意外缺失则使批次报错。方案生成已执行时，即使无有效方案也记录真实 `Tplan`；该墙钟时间不推进仿真时间轴。

M0 只用于自然状态及恢复曲线对照，不参与熵权，`Q` 留空且 `Q*=0`。RA、Greedy、GA、ACO 在所有场景和种子上共享同一套批次权重；同一维度全部指标使用完整、相同的样本行。常数列或全零列差异系数为 0，整维无差异或样本不足时退回 AHP 局部权重。AHP 判断矩阵来自 V1.1 方案，几何组合基准 `α=0.5`。综合评分不按单个样本缺失项重分配权重；最终配置合法且至少一项受影响任务恢复时 `Q*=Q`，否则 `Q*=0`。

配置操作时长、任务最低能力门槛、任务时限及任务关系调整单价是显式场景设定，不冒充文献实测值。节点属性、坐标和任务参数的来源类别记录在 JSON 中。历史模型中的 CL1–CL7、七类关系及连续连接可靠性不参与本版计算。

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
$runOutput = "outputs/capability_evaluation/run_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda run --no-capture-output -n ssw python examples/air_defense_demo.py --output $runOutput --seeds 1001 --budget 100 --horizon 30
```

输出包含 `manifest.json`、`environment_snapshot.json`、`experiment_config.json`、目标与节点状态、候选资源/路径、操作事件、时间、成本、资源负载、17项原始与标准化指标、权重、四维得分、`Q*` 和恢复曲线。校验器独立复算故障合法性、事件时序和成本、最终路径与容量、`P0/Pd/Pr`、恢复覆盖率及 `NER`，并检查其他导出字段与正式评价函数一致；`verification_report.json` 记录样本数、事件数、各项检查和错误。校验失败会写入 `passed=false` 与错误信息并抛出异常。六张结果图默认 300 DPI PNG，`--svg` 另存矢量格式。
