# 实验与复核规程

唯一正式入口为 `conda run --no-capture-output -n ssw python -m ssw.cli --output <空目录> --seeds 1001 --budget 100 --horizon 100`。单种子预实验表明 30 秒窗口会截断多种全局部署，100 秒窗口可完整观察该种子下的五类场景；这只是预实验选择，正式窗口应预先声明并固定。同一 seed 和场景下五种策略共享环境与扰动。`Tplan` 是墙钟时间；跨硬件批次不应直接合并效率分数。正式样本量应依据预实验波动确定。

每批输出环境与评价配置快照、manifest、实验配置、权重记录、`tables/` 下逐样本 CSV、校验报告和六张 300 DPI 图。manifest 包含代码/配置 SHA-256、Python 与平台信息。校验器从环境、故障和事件重建状态，独立复算 16 项指标、标准化、权重及 Q*；任何关键不一致使 `verification_report.json` 的 `passed` 为 `false` 并抛出异常。

历史 V1.1、旧算法和开发烟雾输出已完整迁移至 `C:\Users\HPK\Desktop\ssw_legacy_v2_20261222\`，作为只读研究资料；它们使用不同模型或代码版本，不能拼入 V2.0 正式统计。当前 `outputs/` 仅保留 V2.0 预实验。正式批次应使用全新空目录，先通过回放再作论文比较。
