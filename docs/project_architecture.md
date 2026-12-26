# 项目结构与依赖

`configs/default.yaml` 是普通用户的唯一默认配置。`data/benchmark_v1/` 保存十个固定实例、生成配置快照和逐文件哈希，纳入版本管理。`results/` 保存每次运行的独立结果，默认不纳入版本管理。

```text
src/ssw/
  core/models.py              固定实例、解、目标值和校验报告
  core/instance_generator.py  固定种子抽样与 R/C 生成
  core/probability.py         三阶段联合成功概率
  core/objectives.py          原始三目标与统一最小化向量
  core/constraints.py         唯一权威的解合法性检查
  core/feasibility.py         局部候选和全局可行见证
  io/config_io.py             配置校验
  io/instance_io.py           规范化 JSON、schema 与哈希
  io/result_io.py             独立结果目录和表格写入
  experiments/phase1.py      第一阶段流水线
  experiments/summary.py     实例、目标、容量、关系统计
  experiments/plotting.py    从已导出文件绘制基础图
  cli.py、__main__.py         菜单调用的命令接口
run.ps1                       中文日常运行入口
```

`core` 不依赖实验、绘图或命令入口。目标计算与约束检查共用 `probability.py`。实验流水线只调度和保存，不另写目标公式。未来算法只需读取只读 `Instance`、生成 `Solution`、调用 `evaluate_objectives` 与 `validate_solution`。见证解保存在 `results/.../validation/feasibility_witnesses/`，不属于算法输入。

第一阶段没有优化器实现；后续 MOSA、对比算法、Pareto 指标和算子在研究方案确定后再建立模块。旧动态重构实现的清理范围见仓库根目录 `MIGRATION_INVENTORY.md`。
