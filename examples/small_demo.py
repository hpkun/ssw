"""运行方式：conda run --no-capture-output -n ssw python examples/small_demo.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.feasibility import find_feasible_configuration
from ssw.metrics import actual_reconfiguration_result, compare_runs, reconfiguration_time
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import small_scenario
from ssw.simulation import run_simulation


def show_assignments(assignments):
    return ", ".join(f"{a.task_id}: {a.s}->{a.d}->{a.a}" for a in assignments)


def show_timeline(result):
    return ", ".join(f"{s.kind.value}@{s.time:g}s Q={s.q:g}" for s in result.samples)


def main():
    scenario = small_scenario()
    net = scenario.network
    print(f"网络：{len(net.nodes)} 节点，{len(net.resources)} 资源，{len(net.tasks)} 任务")
    for node in net.nodes:
        resources = [f"{r.resource_id}({r.function_type},容量{r.capacity})" for r in net.resources if r.node_id == node.node_id]
        print(f"  {node.node_id}: {', '.join(resources)}")
    print("初始配置：", show_assignments(scenario.initial_assignments))
    print(f"扰动：t={scenario.disturbance_time:g}s，{scenario.failed_resource_id} available True -> False")
    disturbed = net.with_failed_resource(scenario.failed_resource_id)
    feasible = find_feasible_configuration(disturbed, scenario.initial_assignments)
    print("场景可行性 F：", feasible.status.value)
    kwargs = dict(disturbance_time=scenario.disturbance_time, horizon=scenario.horizon,
                  decision_delay=scenario.decision_delay, transition_delay=scenario.transition_delay)
    rec = run_simulation(net, scenario.initial_assignments, scenario.failed_resource_id, FirstFitReconfiguration(), **kwargs)
    no = run_simulation(net, scenario.initial_assignments, scenario.failed_resource_id, NoReconfiguration(), **kwargs)
    print("重构后配置：", show_assignments(rec.final_assignments))
    print("实际重构 Y：", actual_reconfiguration_result(rec))
    print("重构时间 T_rec：", reconfiguration_time(rec), "秒")
    print("有重构 Q(t)：", show_timeline(rec))
    print("不重构 Q(t)：", show_timeline(no))
    comparison = compare_runs(rec, no)
    print(f"R_rec={comparison.r_rec:.3f}, R_no={comparison.r_no:.3f}, ΔR={comparison.delta_r:.3f}")


if __name__ == "__main__":
    main()
