# 32 节点区域联合防空评价口径

数据源为 `data/air_defense_32.json`，坐标与范围单位为 km，节点响应、关系传输和配置生效时间单位为 s，成本为无量纲相对值。S、D、I、T 节点数依次为 7、5、8、12。T→S 表示探测覆盖，S→D 表示信息上传，D→I 同时要求距离与指挥权限，I→T 表示作用覆盖。只有 S→D 主动建链/释放计入信息连接调整成本，D→I 改变由任务资源解绑/绑定成本体现。

候选路径在空间、健康、能力门槛及任务时限约束下完整枚举。联合配置另行检查同一资源在全部任务中的占用。扰动只允许作用于当前存活节点或当前有效边。同一场景五种策略共享固定网络、任务和故障对象，种子只控制故障抽样及随机策略。M0 是不重构基线。

任务效能为所选路径 S、D、I 三节点能力系数乘积，必要资源或连接失效时为 0；`P(t)` 是任务权重加权均值。原始指标包括潜力 `RSC/NAR/LCR/ALN`，效率 `Tresp/Tplan/Texec/Vrec`，有效性 `Svalid/TCR/ATR/NER/FTR`，经济与资源协调 `CAI/CBI/CLI/RLB`。NA 保留为空单元格；未响应时间不记为 0。方案生成墙钟时间 `Tplan` 不推进仿真时间轴。AHP 判断矩阵来自 V1.1 方案，熵权在同批样本内部一次计算，`α=0.5`；最终配置合法且至少一项受影响任务恢复时 `Q*=Q`，否则 `Q*=0`。

配置操作时长、任务最低能力门槛、任务时限及任务关系调整单价是显式场景设定，不冒充文献实测值。节点属性、坐标和任务参数的来源类别记录在 JSON 中。历史模型中的 CL1–CL7、七类关系及连续连接可靠性不参与本版计算。

```powershell
conda run --no-capture-output -n ssw python -m pytest -q
conda run --no-capture-output -n ssw python examples/air_defense_demo.py --output outputs/capability_evaluation/v2_air_defense_32 --seeds 1001 --budget 100 --horizon 30
```

输出包含 `manifest.json`、`environment_snapshot.json`、`experiment_config.json`、目标与节点状态、候选资源/路径、操作事件、时间、成本、资源负载、17项原始与标准化指标、权重、四维得分、`Q*` 和恢复曲线。校验器按保存的环境与事件重新构造状态，检查任务效能、成本、指标及综合评分。六张结果图默认 300 DPI PNG，`--svg` 另存矢量格式。
