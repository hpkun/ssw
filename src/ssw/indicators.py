"""阶段 3A 的 4×5 项指标；仅消费既有纯计算结果。"""

from collections import Counter
from dataclasses import dataclass, fields
from statistics import fmean
from time import perf_counter
from typing import Iterable

from .feasibility import (FeasibilityEvidence, FeasibilityResult, FeasibilityStatus,
                          NecessaryConditionResult, check_necessary_conditions,
                          find_feasible_configuration, fuse_feasibility_evidence)
from .metrics import (actual_reconfiguration_result, affected_recovery_ratio,
                      compare_runs, reconfiguration_time, resilience)
from .models import Assignment, Network, Resource
from .policies import NoReconfiguration, ReconfigurationPolicy
from .scenarios import MultiWaveScenario, Scenario
from .simulation import (EventKind, MultiWaveSimulationResult, SimulationResult,
                         WaveRecord, run_multi_wave_simulation, run_simulation)
from .topology import AvailableTopology, build_available_topology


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
        self.plans: list[tuple[Assignment, ...] | None] = []

    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None:
        start = perf_counter()
        try:
            plan = self.policy.plan(network, current)
            self.plans.append(tuple(plan) if plan is not None else None)
            return plan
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


def _nearby_ids(topology: AvailableTopology, nodes: frozenset[str] | set[str],
                kind: str):
    for node_id in sorted(nodes):
        yield from topology.by_node[node_id][kind]


def _local_resource_replacement_coverage(network: Network,
                                         initial: tuple[Assignment, ...]) -> float:
    topology = build_available_topology(network)
    resources = topology.resources
    tasks = {task.task_id: task for task in network.tasks}
    covered = 0
    for assignment in initial:
        task = tasks[assignment.task_id]
        demand = task.demand
        s, d, a = assignment.resource_ids
        s_node, d_node, a_node = (resources[rid].node_id for rid in (s, d, a))
        covered += any(rid != s and resources[rid].capacity >= demand
                       and topology.covers(rid, task)
                       for rid in _nearby_ids(topology, topology.incoming[d_node], "S"))
        d_nodes = topology.outgoing[s_node] & topology.incoming[a_node]
        covered += any(rid != d and resources[rid].capacity >= demand
                       for rid in _nearby_ids(topology, d_nodes, "D"))
        covered += any(rid != a and resources[rid].capacity >= demand
                       and topology.covers(rid, task)
                       for rid in _nearby_ids(topology, topology.outgoing[d_node], "A"))
    return covered / (3 * len(network.tasks))


def _task_link_bypass_coverage(network: Network,
                               initial: tuple[Assignment, ...]) -> float | None:
    topology = build_available_topology(network)
    resources = topology.resources
    tasks = {task.task_id: task for task in network.tasks}
    external = 0
    bypassed = 0
    for assignment in initial:
        task = tasks[assignment.task_id]
        demand = task.demand
        s, d, a = assignment.resource_ids
        for left, right, hop in ((s, d, "SD"), (d, a, "DA")):
            edge = (resources[left].node_id, resources[right].node_id)
            if edge[0] == edge[1]:
                continue
            external += 1
            d_nodes = (topology.outgoing[resources[s].node_id]
                       & topology.incoming[resources[a].node_id])
            move_d = any(rid != d and resources[rid].capacity >= demand
                         and topology.connected(s, rid, edge)
                         and topology.connected(rid, a, edge)
                         for rid in _nearby_ids(topology, d_nodes, "D"))
            if hop == "SD":
                move_end = any(rid != s and resources[rid].capacity >= demand
                               and topology.covers(rid, task)
                               and topology.connected(rid, d, edge)
                               for rid in _nearby_ids(
                                   topology, topology.incoming[resources[d].node_id], "S"))
            else:
                move_end = any(rid != a and resources[rid].capacity >= demand
                               and topology.covers(rid, task)
                               and topology.connected(d, rid, edge)
                               for rid in _nearby_ids(
                                   topology, topology.outgoing[resources[d].node_id], "A"))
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


def _simulation_kwargs(scenario: Scenario) -> dict[str, object]:
    return dict(disturbance_time=scenario.disturbance_time, horizon=scenario.horizon,
                decision_delay=scenario.decision_delay,
                transition_delay=scenario.transition_delay,
                max_reconfig_time=scenario.max_reconfig_time,
                transition_delay_model=scenario.transition_delay_model)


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
    plan_log: list[tuple[Assignment, ...] | None] | None = None,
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
            if plan_log is not None:
                plan_log.append(None)
        else:
            timed = _TimedPolicy(policy)
            rec = run_simulation(scenario.network, scenario.initial_assignments,
                                 scenario.disturbance, timed, **_simulation_kwargs(scenario))
            compute_ms = fmean(timed.elapsed_ms) if timed.elapsed_ms else None
            if plan_log is not None:
                plan_log.extend(timed.plans)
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


@dataclass(frozen=True)
class SharedFeasibilityStatistics:
    """同一场景批次内、所有被评策略共用的冻结可行性证据。"""

    evidence: tuple[FeasibilityEvidence, ...]
    necessary_conditions: tuple[NecessaryConditionResult, ...]
    raw_search: tuple[FeasibilityResult, ...]
    p_pot_low: float
    p_pot_upper: float
    p_unk: float
    raw_p_pot_low: float
    raw_p_pot_upper: float
    raw_p_unk: float
    feasible_by_search: int
    feasible_by_witness_only: int
    infeasible_by_search: int
    infeasible_by_nc: int
    unknown_count: int


@dataclass(frozen=True)
class EvidenceIndicatorReport:
    """原 20 项指标与本轮新增的、按冻结证据计算的 B4 区间。"""

    base_report: IndicatorReport
    shared: SharedFeasibilityStatistics
    realization_rate_low: float | None
    realization_rate_upper: float | None

    @property
    def policy_name(self) -> str:
        return self.base_report.policy_name

    @property
    def p_pot_low(self) -> float:
        return self.shared.p_pot_low

    @property
    def p_pot_upper(self) -> float:
        return self.shared.p_pot_upper

    @property
    def p_unk(self) -> float:
        return self.shared.p_unk


@dataclass(frozen=True)
class EvidenceEvaluationResult:
    shared: SharedFeasibilityStatistics
    reports: tuple[EvidenceIndicatorReport, ...]


def compare_realization_intervals(
    a_low: float | None, a_upper: float | None,
    b_low: float | None, b_upper: float | None,
) -> str:
    """仅在两个闭区间严格分离时判定支配；接触或相交均不判优。"""
    if any(value is None for value in (a_low, a_upper, b_low, b_upper)):
        return "UNDEFINED"
    if a_low > b_upper:
        return "A_DOMINATES"
    if b_low > a_upper:
        return "B_DOMINATES"
    return "INCONCLUSIVE_OVERLAP"


def compare_shared_denominator_realization(
    report_a: EvidenceIndicatorReport,
    report_b: EvidenceIndicatorReport,
) -> str:
    """同一冻结证据池共享真实可行分母时，按实际完整成功次数判序。"""
    if report_a.shared is not report_b.shared:
        raise ValueError("reports must share the same frozen feasibility evidence")
    if report_a.shared.p_pot_low == 0:
        return "UNDEFINED"
    a = sum(record.actual_success for record in report_a.base_report.scenarios)
    b = sum(record.actual_success for record in report_b.base_report.scenarios)
    return "A_HIGHER" if a > b else "B_HIGHER" if b > a else "TIE"


def evaluate_policies_with_evidence(
    scenarios: Iterable[Scenario], policies: Iterable[ReconfigurationPolicy], *,
    feasibility_budget: int = 100_000,
) -> EvidenceEvaluationResult:
    """一次搜索/基线/策略仿真后，跨策略共享同一份冻结证据。"""
    scenarios = tuple(scenarios)
    policies = tuple(policies)
    names = tuple(type(policy).__name__ for policy in policies)
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    if not policies or any(policy is None for policy in policies) or len(set(names)) != len(names):
        raise ValueError("policies must be nonempty with unique class names")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be a nonnegative integer")
    prepared = _prepare_shared_scenarios(scenarios, feasibility_budget)
    necessary = tuple(check_necessary_conditions(item.disturbed) for item in prepared)
    plans_by_policy: list[list[tuple[Assignment, ...] | None]] = []
    reports = []
    for policy in policies:
        plans: list[tuple[Assignment, ...] | None] = []
        reports.append(_evaluate_indicators_impl(
            scenarios, policy, feasibility_budget, prepared, plans))
        if len(plans) != len(scenarios):
            raise AssertionError("policy must return exactly one plan per scenario")
        plans_by_policy.append(plans)
    evidence = tuple(fuse_feasibility_evidence(
        item.disturbed, item.feasibility,
        (plans[index] for plans in plans_by_policy if plans[index] is not None),
        nc_result=necessary[index])
        for index, item in enumerate(prepared))
    total = len(scenarios)
    raw = tuple(item.feasibility for item in prepared)
    raw_f = sum(item.status == FeasibilityStatus.FEASIBLE for item in raw)
    raw_u = sum(item.status == FeasibilityStatus.UNKNOWN for item in raw)
    fused_f = sum(item.status == FeasibilityStatus.FEASIBLE for item in evidence)
    fused_u = sum(item.status == FeasibilityStatus.UNKNOWN for item in evidence)
    shared = SharedFeasibilityStatistics(
        evidence, necessary, raw,
        fused_f / total, (fused_f + fused_u) / total, fused_u / total,
        raw_f / total, (raw_f + raw_u) / total, raw_u / total,
        raw_f,
        sum(item.status == FeasibilityStatus.FEASIBLE
            and old.status != FeasibilityStatus.FEASIBLE
            for item, old in zip(evidence, raw)),
        sum(item.status == FeasibilityStatus.INFEASIBLE for item in raw),
        sum(item.status == FeasibilityStatus.INFEASIBLE
            and old.status != FeasibilityStatus.INFEASIBLE
            for item, old in zip(evidence, raw)),
        fused_u,
    )
    evaluated = []
    for report in reports:
        successes = sum(record.actual_success for record in report.scenarios)
        low = (successes / (fused_f + fused_u) if fused_f else None)
        upper = (successes / fused_f if fused_f else None)
        evaluated.append(EvidenceIndicatorReport(report, shared, low, upper))
    return EvidenceEvaluationResult(shared, tuple(evaluated))


@dataclass(frozen=True)
class MultiWaveWaveSummary(WaveRecord):
    post_wave_feasibility: FeasibilityStatus
    examined: int


@dataclass(frozen=True)
class MultiWaveMetrics:
    scenario_name: str
    policy_name: str
    r_rec: float
    r_no: float
    delta_r: float
    final_quality: float
    min_quality: float
    mean_wave_recovery: float | None
    wave_full_recovery_rate: float | None
    cancelled_plan_count: int
    reconfig_persistence_ratio: float | None
    persistence_sample_count: int
    mean_wave_compute_ms: float | None
    waves: tuple[MultiWaveWaveSummary, ...]
    reconfig_result: MultiWaveSimulationResult
    baseline_result: MultiWaveSimulationResult


@dataclass(frozen=True)
class _PreparedMultiWave:
    feasibility: tuple[FeasibilityResult, ...]
    baseline: MultiWaveSimulationResult
    baseline_compute_ms: float | None


def _multi_wave_kwargs(scenario: MultiWaveScenario) -> dict[str, object]:
    return dict(horizon=scenario.horizon, decision_delay=scenario.decision_delay,
                transition_delay=scenario.transition_delay,
                max_reconfig_time=scenario.max_reconfig_time,
                transition_delay_model=scenario.transition_delay_model)


def _prepare_multi_wave_scenario(scenario: MultiWaveScenario,
                                 feasibility_budget: int) -> _PreparedMultiWave:
    timed_no = _TimedPolicy(NoReconfiguration())
    baseline = run_multi_wave_simulation(
        scenario.network, scenario.initial_assignments, scenario.waves,
        timed_no, **_multi_wave_kwargs(scenario))
    feasibility = tuple(find_feasible_configuration(
        snapshot, scenario.initial_assignments, feasibility_budget)
        for snapshot in baseline.post_wave_networks)
    return _PreparedMultiWave(
        feasibility, baseline,
        fmean(timed_no.elapsed_ms) if timed_no.elapsed_ms else None)


def _persistence(result: MultiWaveSimulationResult) -> tuple[float | None, int]:
    ratios = []
    samples = result.samples
    for index, act in enumerate(samples):
        if act.kind != EventKind.ACTIVATION:
            continue
        prev = samples[index - 1]
        previous = {assignment.task_id: assignment for assignment in prev.assignments}
        active = {assignment.task_id: assignment for assignment in act.assignments}
        restored = tuple(task for task in result.network.tasks
                         if act.task_satisfaction[task.task_id]
                         and (not prev.task_satisfaction[task.task_id]
                              or active.get(task.task_id) != previous.get(task.task_id)))
        # 只统计在下一次配置生效前到达的打击，避免把后续改接归因于本次激活。
        next_disturbance = None
        for sample in samples[index + 1:]:
            if sample.kind == EventKind.ACTIVATION:
                break
            if sample.kind == EventKind.DISTURBANCE:
                next_disturbance = sample
                break
        if restored and next_disturbance is not None:
            ratios.append(
                sum(task.weight * next_disturbance.task_satisfaction[task.task_id]
                    for task in restored) / sum(task.weight for task in restored))
    return (fmean(ratios) if ratios else None, len(ratios))


def _evaluate_multi_wave_with_prepared(
    scenario: MultiWaveScenario, policy: ReconfigurationPolicy,
    prepared: _PreparedMultiWave,
) -> MultiWaveMetrics:
    if type(policy) is NoReconfiguration:
        rec = prepared.baseline
        compute_ms = prepared.baseline_compute_ms
    else:
        timed = _TimedPolicy(policy)
        rec = run_multi_wave_simulation(
            scenario.network, scenario.initial_assignments, scenario.waves,
            timed, **_multi_wave_kwargs(scenario))
        compute_ms = fmean(timed.elapsed_ms) if timed.elapsed_ms else None
    baseline = prepared.baseline
    r_rec, r_no = resilience(rec), resilience(baseline)
    eligible = [record for record in rec.wave_records if record.unsatisfied_task_ids]
    persistence, persistence_count = _persistence(rec)
    wave_fields = fields(WaveRecord)
    waves = tuple(MultiWaveWaveSummary(
        *(getattr(record, field.name) for field in wave_fields),
        feasibility.status, feasibility.examined)
        for record, feasibility in zip(rec.wave_records, prepared.feasibility))
    return MultiWaveMetrics(
        scenario.name, type(policy).__name__, r_rec, r_no, r_rec - r_no,
        rec.samples[-1].q, min(sample.q for sample in rec.samples),
        fmean(record.wave_affected_recovery for record in eligible) if eligible else None,
        sum(record.wave_full_recovery is True for record in eligible) / len(eligible)
        if eligible else None,
        sum(sample.kind == EventKind.CANCELLED for sample in rec.samples),
        persistence, persistence_count, compute_ms, waves, rec, baseline)


def evaluate_multi_wave_scenario(
    scenario: MultiWaveScenario, policy: ReconfigurationPolicy, *,
    feasibility_budget: int = 100_000,
) -> MultiWaveMetrics:
    """单场景多波次过程指标；策略计时仅存在于外层结果。"""
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be a nonnegative integer")
    prepared = _prepare_multi_wave_scenario(scenario, feasibility_budget)
    return _evaluate_multi_wave_with_prepared(scenario, policy, prepared)
