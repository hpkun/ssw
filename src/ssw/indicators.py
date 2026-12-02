"""阶段 3A 的 4×5 项指标；仅消费既有纯计算结果。"""

from collections import Counter
from dataclasses import dataclass
from statistics import fmean
from time import perf_counter
from typing import Iterable

from .feasibility import FeasibilityResult, FeasibilityStatus, find_feasible_configuration
from .metrics import (actual_reconfiguration_result, affected_recovery_ratio,
                      compare_runs, reconfiguration_time)
from .models import Assignment, Network, Resource
from .policies import NoReconfiguration, ReconfigurationPolicy
from .scenarios import Scenario
from .simulation import EventKind, SimulationResult, run_simulation


@dataclass(frozen=True)
class IndicatorSpec:
    code: str
    field_name: str
    l1_dimension: str
    l2_name: str
    symbol: str
    direction: str
    note: str


INDICATOR_SPECS: tuple[IndicatorSpec, ...] = (
    IndicatorSpec("A1", "p_pot_low", "A 固有重构潜力", "潜在完整可行率下界", "P_pot,low", "↑", "同时报告上界与未知率"),
    IndicatorSpec("A2", "capacity_redundancy", "A 固有重构潜力", "功能资源容量冗余率", "R_red", "↑", "初始网络存活可用容量"),
    IndicatorSpec("A3", "node_dispersion", "A 固有重构潜力", "节点功能分布分散度", "D_node", "↑", "按功能容量的节点集中度"),
    IndicatorSpec("A4", "local_resource_replacement_coverage", "A 固有重构潜力", "单资源局部可达替代率", "C_res", "↑", "初始网络单槽位替代"),
    IndicatorSpec("A5", "task_link_bypass_coverage", "A 固有重构潜力", "任务关键链路断联可绕行率", "C_link", "↑", "无跨节点跳时不适用"),
    IndicatorSpec("B1", "p_act", "B 实际恢复能力", "实际完整恢复率", "P_act", "↑", "时限内完整恢复"),
    IndicatorSpec("B2", "p_eff", "B 实际恢复能力", "有效重构触发率", "P_eff", "↑", "时限内至少一项受扰任务恢复"),
    IndicatorSpec("B3", "mean_affected_recovery", "B 实际恢复能力", "平均受扰任务恢复比例", "mean ρ_aff", "↑", "按场景等权"),
    IndicatorSpec("B4", "proven_feasible_realization_rate", "B 实际恢复能力", "已确认可行场景兑现率", "η_feas", "↑", "无已确认可行场景时不适用"),
    IndicatorSpec("B5", "mean_final_quality", "B 实际恢复能力", "期末任务效能水位", "Q_final", "↑", "Q(H)，不受时限截断"),
    IndicatorSpec("C1", "mean_r_rec", "C 时效与动态韧性", "平均动态韧性", "mean R_rec", "↑", "观察期内分段恒定积分"),
    IndicatorSpec("C2", "mean_delta_r", "C 时效与动态韧性", "平均净韧性增益", "mean ΔR", "↑", "与无重构对照差"),
    IndicatorSpec("C3", "resilience_loss_recovery_ratio", "C 时效与动态韧性", "韧性损失挽回率", "γ_R", "↑", "分母无韧性损失时不适用"),
    IndicatorSpec("C4", "mean_reconfig_time", "C 时效与动态韧性", "有效恢复条件平均耗时", "mean T_rec", "↓", "秒；须与 B1/B2 联读"),
    IndicatorSpec("C5", "overtime_recovery_rate", "C 时效与动态韧性", "重构响应超时率", "P_late", "↓", "超时后实际生效仍计入"),
    IndicatorSpec("D1", "mean_binding_churn", "D 重构代价与资源状态", "配置绑定变更率", "C_churn", "↓", "无生效激活时不适用"),
    IndicatorSpec("D2", "mean_healthy_preservation", "D 重构代价与资源状态", "正常任务配置保持率", "S_keep", "↑", "仅衡量配置未变动，不声称服务无中断"),
    IndicatorSpec("D3", "mean_post_max_utilization", "D 重构代价与资源状态", "期末最大资源负载率", "U_max", "↓", "无存活可用资源时不适用"),
    IndicatorSpec("D4", "mean_post_capacity_margin", "D 重构代价与资源状态", "期末可用容量裕度率", "M_rem", "↑", "无存活可用资源时不适用"),
    IndicatorSpec("D5", "mean_policy_compute_ms", "D 重构代价与资源状态", "策略平均求解耗时", "T_cpu", "↓", "毫秒；外层代理测量"),
)


@dataclass(frozen=True)
class ScenarioIndicators:
    index: int
    name: str
    feasibility: FeasibilityStatus
    examined: int
    actual_success: bool
    effective_recovery: bool
    late_recovery: bool
    affected_recovery: float
    final_quality: float
    r_rec: float
    r_no: float
    delta_r: float
    reconfig_time: float | None
    policy_compute_ms: float | None
    capacity_redundancy: float
    node_dispersion: float
    local_resource_replacement_coverage: float
    task_link_bypass_coverage: float | None
    binding_churn: float | None
    healthy_preservation: float | None
    post_max_utilization: float | None
    post_capacity_margin: float | None
    affected_task_ids: tuple[str, ...]
    healthy_task_ids: tuple[str, ...]


@dataclass(frozen=True)
class IndicatorReport:
    policy_name: str
    p_pot_low: float
    capacity_redundancy: float
    node_dispersion: float
    local_resource_replacement_coverage: float
    task_link_bypass_coverage: float | None
    p_act: float
    p_eff: float
    mean_affected_recovery: float
    proven_feasible_realization_rate: float | None
    mean_final_quality: float
    mean_r_rec: float
    mean_delta_r: float
    resilience_loss_recovery_ratio: float | None
    mean_reconfig_time: float | None
    overtime_recovery_rate: float
    mean_binding_churn: float | None
    mean_healthy_preservation: float | None
    mean_post_max_utilization: float | None
    mean_post_capacity_margin: float | None
    mean_policy_compute_ms: float | None
    p_pot_upper: float
    p_unk: float
    total_scenarios: int
    feasible_count: int
    infeasible_count: int
    unknown_count: int
    scenarios: tuple[ScenarioIndicators, ...]


class _TimedPolicy:
    """只在外层观察策略调用耗时，不修改确定性的 SimulationResult。"""

    def __init__(self, policy: ReconfigurationPolicy) -> None:
        self.policy = policy
        self.elapsed_ms: list[float] = []

    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None:
        start = perf_counter()
        try:
            return self.policy.plan(network, current)
        finally:
            self.elapsed_ms.append((perf_counter() - start) * 1000.0)


def _available(network: Network) -> tuple[Resource, ...]:
    alive = {node.node_id for node in network.nodes if node.alive}
    return tuple(r for r in network.resources if r.available and r.node_id in alive)


def _capacity_redundancy(network: Network) -> float:
    available = _available(network)
    demand = sum(task.demand for task in network.tasks)
    values = []
    for kind in ("S", "D", "A"):
        capacity = sum(r.capacity for r in available if r.function_type == kind)
        values.append(max(0.0, (capacity - demand) / capacity) if capacity else 0.0)
    return fmean(values)


def _node_dispersion(network: Network) -> float:
    available = _available(network)
    values = []
    for kind in ("S", "D", "A"):
        by_node: Counter[str] = Counter()
        for resource in available:
            if resource.function_type == kind:
                by_node[resource.node_id] += resource.capacity
        total = sum(by_node.values())
        values.append(1.0 - max(by_node.values()) / total if total else 0.0)
    return fmean(values)


def _initial_reachability(network: Network):
    available = _available(network)
    resources = {r.resource_id: r for r in available}
    by_kind = {kind: tuple(r for r in available if r.function_type == kind)
               for kind in ("S", "D", "A")}
    links = {(link.source, link.target) for link in network.links if link.enabled}

    def connected(left: str, right: str, removed: tuple[str, str] | None = None) -> bool:
        source, target = resources[left].node_id, resources[right].node_id
        return source == target or ((source, target) in links and (source, target) != removed)

    return resources, by_kind, connected


def _local_resource_replacement_coverage(network: Network,
                                         initial: tuple[Assignment, ...]) -> float:
    _, by_kind, connected = _initial_reachability(network)
    tasks = {task.task_id: task for task in network.tasks}
    covered = 0
    for assignment in initial:
        demand = tasks[assignment.task_id].demand
        s, d, a = assignment.resource_ids
        covered += any(r.resource_id != s and r.capacity >= demand and connected(r.resource_id, d)
                       for r in by_kind["S"])
        covered += any(r.resource_id != d and r.capacity >= demand
                       and connected(s, r.resource_id) and connected(r.resource_id, a)
                       for r in by_kind["D"])
        covered += any(r.resource_id != a and r.capacity >= demand and connected(d, r.resource_id)
                       for r in by_kind["A"])
    return covered / (3 * len(network.tasks))


def _task_link_bypass_coverage(network: Network,
                               initial: tuple[Assignment, ...]) -> float | None:
    resources, by_kind, connected = _initial_reachability(network)
    tasks = {task.task_id: task for task in network.tasks}
    external = 0
    bypassed = 0
    for assignment in initial:
        demand = tasks[assignment.task_id].demand
        s, d, a = assignment.resource_ids
        for left, right, hop in ((s, d, "SD"), (d, a, "DA")):
            edge = (resources[left].node_id, resources[right].node_id)
            if edge[0] == edge[1]:
                continue
            external += 1
            move_d = any(r.resource_id != d and r.capacity >= demand
                         and connected(s, r.resource_id, edge)
                         and connected(r.resource_id, a, edge) for r in by_kind["D"])
            if hop == "SD":
                move_end = any(r.resource_id != s and r.capacity >= demand
                               and connected(r.resource_id, d, edge) for r in by_kind["S"])
            else:
                move_end = any(r.resource_id != a and r.capacity >= demand
                               and connected(d, r.resource_id, edge) for r in by_kind["A"])
            bypassed += bool(move_d or move_end)
    return bypassed / external if external else None


def _post_resource_state(network: Network,
                         assignments: tuple[Assignment, ...]) -> tuple[float | None, float | None]:
    available = _available(network)
    if not available:
        return None, None
    tasks = {task.task_id: task for task in network.tasks}
    used: Counter[str] = Counter()
    for assignment in assignments:
        for resource_id in assignment.resource_ids:
            used[resource_id] += tasks[assignment.task_id].demand
    maximum = max(used[r.resource_id] / r.capacity for r in available)
    margin = sum(r.capacity - used[r.resource_id] for r in available) / sum(r.capacity for r in available)
    return maximum, margin


def _activation_cost(result, healthy_ids: tuple[str, ...]) -> tuple[float | None, float | None]:
    activation = next((sample for sample in result.samples
                       if sample.kind == EventKind.ACTIVATION), None)
    if activation is None:
        return None, None
    original = {a.task_id: a for a in result.initial_assignments}
    final = {a.task_id: a for a in activation.assignments}
    changed = sum(3 if task.task_id not in final else
                  sum(x != y for x, y in zip(original[task.task_id].resource_ids,
                                            final[task.task_id].resource_ids))
                  for task in result.network.tasks)
    churn = changed / (3 * len(result.network.tasks))
    keep = (sum(final.get(tid) == original[tid] for tid in healthy_ids) / len(healthy_ids)
            if healthy_ids else None)
    return churn, keep


def _mean_defined(values: Iterable[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return fmean(defined) if defined else None


@dataclass(frozen=True)
class _SharedScenario:
    disturbed: Network
    feasibility: FeasibilityResult
    baseline: SimulationResult
    baseline_compute_ms: float | None


def _simulation_kwargs(scenario: Scenario) -> dict[str, float | None]:
    return dict(disturbance_time=scenario.disturbance_time, horizon=scenario.horizon,
                decision_delay=scenario.decision_delay,
                transition_delay=scenario.transition_delay,
                max_reconfig_time=scenario.max_reconfig_time)


def _prepare_shared_scenarios(scenarios: tuple[Scenario, ...],
                              feasibility_budget: int) -> tuple[_SharedScenario, ...]:
    """多策略对照共用客观可行性和无重构轨迹。"""
    prepared = []
    for scenario in scenarios:
        disturbed = scenario.network.apply_disturbance(scenario.disturbance)
        feasible = find_feasible_configuration(disturbed, scenario.initial_assignments,
                                               feasibility_budget)
        timed_no = _TimedPolicy(NoReconfiguration())
        baseline = run_simulation(scenario.network, scenario.initial_assignments,
                                  scenario.disturbance, timed_no,
                                  **_simulation_kwargs(scenario))
        prepared.append(_SharedScenario(
            disturbed, feasible, baseline,
            fmean(timed_no.elapsed_ms) if timed_no.elapsed_ms else None))
    return tuple(prepared)


def _evaluate_indicators_impl(
    scenarios: tuple[Scenario, ...], policy: ReconfigurationPolicy,
    feasibility_budget: int,
    shared: tuple[_SharedScenario, ...] | None = None,
) -> IndicatorReport:
    entries: list[ScenarioIndicators] = []
    for index, scenario in enumerate(scenarios, 1):
        if shared is None:
            disturbed = scenario.network.apply_disturbance(scenario.disturbance)
            feasible = find_feasible_configuration(disturbed, scenario.initial_assignments,
                                                   feasibility_budget)
        else:
            disturbed, feasible = shared[index - 1].disturbed, shared[index - 1].feasibility
        if shared is not None and type(policy) is NoReconfiguration:
            rec = shared[index - 1].baseline
            compute_ms = shared[index - 1].baseline_compute_ms
        else:
            timed = _TimedPolicy(policy)
            rec = run_simulation(scenario.network, scenario.initial_assignments,
                                 scenario.disturbance, timed, **_simulation_kwargs(scenario))
            compute_ms = fmean(timed.elapsed_ms) if timed.elapsed_ms else None
        no = (shared[index - 1].baseline if shared is not None else
              run_simulation(scenario.network, scenario.initial_assignments,
                             scenario.disturbance, NoReconfiguration(),
                             **_simulation_kwargs(scenario)))
        initial_states = rec.samples[0].task_satisfaction
        disturbed_states = next(sample.task_satisfaction for sample in rec.samples
                                if sample.kind == EventKind.DISTURBANCE)
        affected = tuple(task.task_id for task in scenario.network.tasks
                         if initial_states[task.task_id] and not disturbed_states[task.task_id])
        if not affected:
            raise ValueError("no tasks were affected by the disturbance")
        healthy = tuple(task.task_id for task in scenario.network.tasks
                        if task.task_id not in affected)
        rho = affected_recovery_ratio(rec, enforce_time_limit=True)
        late = (affected_recovery_ratio(rec, enforce_time_limit=False) > 0 and rho == 0)
        comparison = compare_runs(rec, no)
        churn, keep = _activation_cost(rec, healthy)
        maximum, margin = _post_resource_state(disturbed, rec.final_assignments)
        entries.append(ScenarioIndicators(
            index, scenario.name or f"scenario_{index}", feasible.status,
            feasible.examined, actual_reconfiguration_result(rec), rho > 0,
            late, rho, rec.samples[-1].q, comparison.r_rec, comparison.r_no,
            comparison.delta_r, reconfiguration_time(rec),
            compute_ms,
            _capacity_redundancy(scenario.network), _node_dispersion(scenario.network),
            _local_resource_replacement_coverage(scenario.network, rec.initial_assignments),
            _task_link_bypass_coverage(scenario.network, rec.initial_assignments),
            churn, keep, maximum, margin, affected, healthy,
        ))
    records = tuple(entries)
    total = len(records)
    feasible_count = sum(r.feasibility == FeasibilityStatus.FEASIBLE for r in records)
    unknown_count = sum(r.feasibility == FeasibilityStatus.UNKNOWN for r in records)
    loss = sum(1.0 - r.r_no for r in records)
    return IndicatorReport(
        type(policy).__name__, feasible_count / total,
        fmean(r.capacity_redundancy for r in records),
        fmean(r.node_dispersion for r in records),
        fmean(r.local_resource_replacement_coverage for r in records),
        _mean_defined(r.task_link_bypass_coverage for r in records),
        sum(r.actual_success for r in records) / total,
        sum(r.effective_recovery for r in records) / total,
        fmean(r.affected_recovery for r in records),
        (sum(r.actual_success and r.feasibility == FeasibilityStatus.FEASIBLE
             for r in records) / feasible_count if feasible_count else None),
        fmean(r.final_quality for r in records),
        fmean(r.r_rec for r in records),
        fmean(r.delta_r for r in records),
        sum(r.delta_r for r in records) / loss if loss > 0 else None,
        _mean_defined(r.reconfig_time for r in records),
        sum(r.late_recovery for r in records) / total,
        _mean_defined(r.binding_churn for r in records),
        _mean_defined(r.healthy_preservation for r in records),
        _mean_defined(r.post_max_utilization for r in records),
        _mean_defined(r.post_capacity_margin for r in records),
        _mean_defined(r.policy_compute_ms for r in records),
        (feasible_count + unknown_count) / total, unknown_count / total,
        total, feasible_count, total - feasible_count - unknown_count,
        unknown_count, records,
    )


def evaluate_indicators(
    scenarios: Iterable[Scenario], policy: ReconfigurationPolicy, *,
    feasibility_budget: int = 100_000,
) -> IndicatorReport:
    """每场景一次可行性检验、一次策略仿真、一次无重构对照。"""
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    if feasibility_budget < 0:
        raise ValueError("feasibility_budget must be nonnegative")
    return _evaluate_indicators_impl(scenarios, policy, feasibility_budget)
