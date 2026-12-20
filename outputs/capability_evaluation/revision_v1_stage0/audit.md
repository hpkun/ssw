# V1.0 阶段 0 只读审查

- 测试：`conda run --no-capture-output -n ssw python -m pytest -q`，91 passed，11.24 s。
- 68 节点基准：`seed42.json`，S/D/I/T = 27/13/18/10，初始配置全部有效，保存后回放一致。
- 本阶段没有修改源码或既有测试；输出仅保存在独立的阶段 0 目录。

## 保留

- `models.py`：ResourceNode、TargetNode、DirectedEdge、CombatLoop、NetworkDefinition 与 NetworkState 均为冻结数据结构；E_allow/E0及七类有向关系定义清楚。
- `validation.py`：实际绑定、staged预留、released释放共同参与容量检查；准备状态与运行状态分开。
- `disturbances.py`、`simulation.py`：同刻多故障、顺序操作与状态快照已有基础。
- `effectiveness.py`：任务效能集中计算；第二章基准网络可回放。

## 必须修复

- `operations._cost_and_duration`：`TASK_BIND(resource_id=None)`的原子提交额外消耗`assignment_duration`，与修订方案的零时长提交不符。
- `evaluation.evaluate_reconstruction`：`Pr>P0`被拒绝；计划被观察窗口截断时，最后APPLIED事件可能被误记为完整`Tr`。
- `experiments.algorithms.search`：RA随机偏移后扫描排序列表，GA重复repair，ACO用绝对P和未认证方案沉积信息素。
- `experiments.runner`/`verification`：完整状态回放、窗口末效能及候选遍历/抽样证据尚不足。

## 需预实验确认

- `case_study._initial_assignment_case`的512次随机重启可耗尽搜索预算；原定1008、1009、1024种子已有UNKNOWN，不等于不可行。
- 候选池K=128/256/512是否稳定；现有单种子试跑并非正式统计。
- 观察窗40步仅有2/50份计划完成；修订后的统一H应根据修复后pilot的P95确定。
- `Pr>P0`和窗口截断样本需按修订后的第三章口径重算，旧图表不得沿用为正式结论。
