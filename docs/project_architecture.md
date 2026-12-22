# V2.0 项目架构

本项目仅研究固定区域 SDIT 杀伤网的**全局动态重构能力评价**。策略是产生不同配置过程的对照输入，评价程序不读取策略内部搜索状态。

`models.py` 定义不可变实体；`environment.py` 加载固定环境与评价配置；`topology.py` 生成 TS、SD、DI、IT 关系；`paths.py` 完整枚举任务路径；`constraints.py` 统一校验联合配置；`disturbances.py` 施加故障；`effectiveness.py` 计算任务与网络效能。`reconstruction/` 定义完整 `GlobalPlan` 及五种策略；`simulation.py` 按串行事件时间轴执行全局差分；`evaluation/` 计算原始指标、标准化、赋权和综合分。`experiments/` 只编排场景、运行和导出；`verification.py` 从导出事件独立复算；`plotting.py` 只读取导出表；`cli.py` 是唯一正式入口。

旧 `air_*` 实现、旧 `capability_evaluation` 转发层和独立重构算法入口不属于 V2.0 活动代码。历史输出不可与本版混合统计。
