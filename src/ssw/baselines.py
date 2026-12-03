"""静态图基线、保守比较工具与可手算的固定诊断反例。"""

from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real
from typing import Mapping

from .feasibility import (FeasibilityStatus, check_necessary_conditions,
                          find_feasible_configuration, fuse_feasibility_evidence)
from .indicators import evaluate_multi_wave_scenario, evaluate_policies_with_evidence
from .models import Assignment, Disturbance, DisturbanceWave, Link, Network, Node, Resource, Task
from .policies import FirstFitReconfiguration, NoReconfiguration, PrioritySwapReconfiguration
from .scenarios import MultiWaveScenario, Scenario, small_scenario, stage3_benchmark_scenarios, stage3b_multi_wave_scenarios


def _adjacency(network: Network, *, weak: bool) -> dict[str, set[str]]:
    alive = {node.node_id for node in network.nodes if node.alive}
    adjacency = {node_id: set() for node_id in alive}
    for link in network.links:
        if link.enabled and link.source in alive and link.target in alive:
            adjacency[link.source].add(link.target)
            if weak:
                adjacency[link.target].add(link.source)
    return adjacency


def _reachable(adjacency: dict[str, set[str]], start: str) -> set[str]:
    visited = {start}
    pending = [start]
    while pending:
        current = pending.pop()
        for neighbor in adjacency[current] - visited:
            visited.add(neighbor)
            pending.append(neighbor)
    return visited


def _largest_component(network: Network) -> int:
    adjacency = _adjacency(network, weak=True)
    remaining = set(adjacency)
    largest = 0
    while remaining:
        component = _reachable(adjacency, next(iter(remaining)))
        largest = max(largest, len(component))
        remaining.difference_update(component)
    return largest


def lcc_ratio(disturbed: Network, initial: Network) -> float | None:
    """M1a：扰动后与初始最大弱连通分支的节点数之比。"""
    denominator = _largest_component(initial)
    return _largest_component(disturbed) / denominator if denominator else None


def _directed_pairs(network: Network) -> int:
    adjacency = _adjacency(network, weak=False)
    return sum(len(_reachable(adjacency, node_id)) - 1 for node_id in adjacency)


def directed_reachability_ratio(disturbed: Network, initial: Network) -> float | None:
    """M1b：任意跳数有向可达异节点对之比；不同于 SSW 链的直接单跳与同节点协作。"""
    denominator = _directed_pairs(initial)
    return _directed_pairs(disturbed) / denominator if denominator else None


def _tolerance(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError("tol must be finite and nonnegative")
    return float(value)


def compare_intervals(
    a_low: float | None, a_upper: float | None,
    b_low: float | None, b_upper: float | None, *, tol: float = 1e-9,
) -> str:
    """严格分离才排序；单值近似相等才并列，其他重叠不可判定。"""
    tol = _tolerance(tol)
    if any(value is None for value in (a_low, a_upper, b_low, b_upper)):
        return "UNDEFINED"
    if any(not isfinite(value) for value in (a_low, a_upper, b_low, b_upper)):
        raise ValueError("interval endpoints must be finite")
    if a_low > a_upper or b_low > b_upper:
        raise ValueError("interval lower bound exceeds upper bound")
    if a_low > b_upper + tol:
        return "A_HIGHER"
    if b_low > a_upper + tol:
        return "B_HIGHER"
    if (a_upper - a_low <= tol and b_upper - b_low <= tol
            and abs(a_low - b_low) <= tol):
        return "TIE"
    return "INCONCLUSIVE_OVERLAP"


@dataclass(frozen=True)
class MetricRanking:
    groups: tuple[tuple[str, ...], ...]
    undefined: tuple[str, ...]


def rank_by_metric(
    values: Mapping[str, float | None], *, higher_is_better: bool = True,
    tol: float = 1e-9,
) -> MetricRanking:
    """按单项指标排序；每组跨度不超过 tol，空值独立保留。"""
    tol = _tolerance(tol)
    defined = []
    undefined = []
    for name, value in values.items():
        if value is None:
            undefined.append(name)
        elif isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"metric {name} must be finite or None")
        else:
            defined.append((name, float(value)))
    defined.sort(key=lambda item: ((-item[1] if higher_is_better else item[1]), item[0]))
    groups: list[tuple[str, ...]] = []
    current: list[str] = []
    anchor = None
    for name, value in defined:
        if current and abs(value - anchor) > tol:
            groups.append(tuple(sorted(current)))
            current = []
        if not current:
            anchor = value
        current.append(name)
    if current:
        groups.append(tuple(sorted(current)))
    return MetricRanking(tuple(groups), tuple(sorted(undefined)))


@dataclass(frozen=True)
class DominanceResult:
    relation: str
    a_better: tuple[str, ...]
    b_better: tuple[str, ...]


def compare_multidim_dominance(
    metrics_a: Mapping[str, float | None], metrics_b: Mapping[str, float | None],
    directions: Mapping[str, str], *,
    sample_counts_a: Mapping[str, int] | None = None,
    sample_counts_b: Mapping[str, int] | None = None,
    require_equal_counts: bool = False, tol: float = 1e-9,
) -> DominanceResult:
    """逐指标 Pareto 比较；缺值或不具可比样本时不作支配结论。"""
    tol = _tolerance(tol)
    a_better = []
    b_better = []
    for name, direction in directions.items():
        if direction not in ("higher", "lower"):
            raise ValueError(f"unknown direction for {name}: {direction}")
        a, b = metrics_a.get(name), metrics_b.get(name)
        ca = sample_counts_a.get(name) if sample_counts_a is not None else None
        cb = sample_counts_b.get(name) if sample_counts_b is not None else None
        if (a is None or b is None
                or (sample_counts_a is not None and (ca is None or ca <= 0))
                or (sample_counts_b is not None and (cb is None or cb <= 0))
                or (require_equal_counts and (ca is None or cb is None or ca != cb))):
            return DominanceResult("INSUFFICIENT_DATA", (), ())
        if not isfinite(a) or not isfinite(b):
            raise ValueError(f"metric {name} must be finite or None")
        difference = (a - b) if direction == "higher" else (b - a)
        if difference > tol:
            a_better.append(name)
        elif difference < -tol:
            b_better.append(name)
    relation = ("TRADE_OFF_INCOMPARABLE" if a_better and b_better else
                "A_DOMINATES_B" if a_better else
                "B_DOMINATES_A" if b_better else "TIE")
    return DominanceResult(relation, tuple(a_better), tuple(b_better))


@dataclass(frozen=True)
class DiagnosticRow:
    case: str
    policy: str
    m1a: float | None
    m1b: float | None
    m2: FeasibilityStatus
    m3: float
    m4: float
    p_act: float | None
    p_late: float | None
    t_rec: float | None
    delta_r: float
    b4_low: float | None
    b4_upper: float | None
    churn: float | None
    keep: float | None
    min_q: float | None
    cancelled: int | None
    s_persist: float | None
    snapshot_scope: str


def _single_rows(case: str, scenario: Scenario, policies: tuple,
                 budget: int = 100_000) -> tuple[DiagnosticRow, ...]:
    evaluated = evaluate_policies_with_evidence((scenario,), policies,
                                                feasibility_budget=budget)
    disturbed = scenario.network.apply_disturbance(scenario.disturbance)
    m1a = lcc_ratio(disturbed, scenario.network)
    m1b = directed_reachability_ratio(disturbed, scenario.network)
    m2 = evaluated.shared.evidence[0].status
    return tuple(DiagnosticRow(
        case, report.policy_name, m1a, m1b, m2,
        report.base_report.mean_final_quality, report.base_report.mean_r_rec,
        report.base_report.p_act, report.base_report.overtime_recovery_rate,
        report.base_report.mean_reconfig_time, report.base_report.mean_delta_r,
        report.realization_rate_low, report.realization_rate_upper,
        report.base_report.mean_binding_churn,
        report.base_report.mean_healthy_preservation,
        None, None, None, "单次扰动后结构 vs 全观察窗")
        for report in evaluated.reports)


def _two_task_scenario(case: str, weights: tuple[float, float], *,
                       backup_first: bool, backup_second: bool = False) -> Scenario:
    nodes = (Node("N1"), Node("N2"))
    resources = [Resource(f"{kind}{index}", "N1", kind)
                 for index in (1, 2) for kind in ("S", "D", "A")]
    if backup_first:
        resources.append(Resource("S1B", "N1", "S"))
    if backup_second:
        resources.append(Resource("S2B", "N1", "S"))
    network = Network(nodes, tuple(resources),
                      (Link("N1", "N2"), Link("N2", "N1")),
                      (Task("T1", weight=weights[0]), Task("T2", weight=weights[1])))
    initial = (Assignment("T1", "S1", "D1", "A1"),
               Assignment("T2", "S2", "D2", "A2"))
    return Scenario(network, initial, disturbance=Disturbance(failed_resources=("S1",)),
                    horizon=10.0, decision_delay=1.0, transition_delay=1.0,
                    max_reconfig_time=3.0, name=case)


class _MinimalBindingChange:
    """仅用于 D4b 诊断，不参与正式策略集合。"""

    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...]:
        return (replace(current[0], s="S1B"), current[1])


class _ExtraHealthyBindingChange:
    """仅用于 D4b 诊断，额外改接健康任务一个槽位。"""

    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...]:
        return (replace(current[0], s="S1B"), replace(current[1], s="S2B"))


def _multi_scenario(case: str, weights: tuple[float, ...],
                    backups: tuple[str, ...],
                    failures: tuple[tuple[float, tuple[str, ...]], ...]) -> MultiWaveScenario:
    nodes = (Node("N1"), Node("N2"))
    resources = tuple(Resource(f"{kind}{index}", "N1", kind)
                      for index in range(1, len(weights) + 1)
                      for kind in ("S", "D", "A")) + tuple(
                          Resource(resource_id, "N1", "S") for resource_id in backups)
    tasks = tuple(Task(f"T{index}", weight=weight)
                  for index, weight in enumerate(weights, 1))
    initial = tuple(Assignment(f"T{index}", f"S{index}", f"D{index}", f"A{index}")
                    for index in range(1, len(weights) + 1))
    network = Network(nodes, resources,
                      (Link("N1", "N2"), Link("N2", "N1")), tasks)
    waves = tuple(DisturbanceWave(time, Disturbance(failed_resources=ids))
                  for time, ids in failures)
    return MultiWaveScenario(network, initial, waves, horizon=10.0,
                             decision_delay=1.0, transition_delay=1.0,
                             max_reconfig_time=3.0, name=case)


def _multi_row(case: str, scenario: MultiWaveScenario,
               budget: int = 100_000) -> DiagnosticRow:
    measured = evaluate_multi_wave_scenario(
        scenario, FirstFitReconfiguration(), feasibility_budget=budget)
    # M1/M2 只消费最后一波后的累计网络快照；M3/M4 消费完整观察窗。
    snapshot = measured.reconfig_result.final_network
    nc = check_necessary_conditions(snapshot)
    search = find_feasible_configuration(snapshot, scenario.initial_assignments, budget)
    evidence = fuse_feasibility_evidence(
        snapshot, search, (measured.reconfig_result.final_assignments,), nc_result=nc)
    return DiagnosticRow(
        case, "FirstFitReconfiguration",
        lcc_ratio(snapshot, scenario.network),
        directed_reachability_ratio(snapshot, scenario.network),
        evidence.status, measured.final_quality, measured.r_rec,
        None, None, None, measured.delta_r, None, None,
        None, None, measured.min_quality, measured.cancelled_plan_count,
        measured.reconfig_persistence_ratio,
        "最后一波累计结构快照 vs 全观察窗")


def run_diagnostic_counterexamples() -> tuple[DiagnosticRow, ...]:
    """D1–D4c 的确定性反例；全部指标由现有验证、仿真与证据入口计算。"""
    benchmark = stage3_benchmark_scenarios()
    rows = []
    rows.extend(_single_rows("D1", benchmark[3], (NoReconfiguration(),)))
    rows.extend(_single_rows("D2", benchmark[2],
                             (NoReconfiguration(), FirstFitReconfiguration(),
                              PrioritySwapReconfiguration())))
    base = small_scenario()
    for delay, name in ((1.0, "D3_fast"), (4.0, "D3_late")):
        rows.extend(_single_rows(name, replace(base, transition_delay=delay,
                                               max_reconfig_time=3.0),
                                 (FirstFitReconfiguration(),)))
    rows.extend(_single_rows(
        "D4a_passive", _two_task_scenario("D4a_passive", (3.0, 17.0),
                                          backup_first=False),
        (NoReconfiguration(),)))
    rows.extend(_single_rows(
        "D4a_active", _two_task_scenario("D4a_active", (3.0, 1.0),
                                         backup_first=True),
        (FirstFitReconfiguration(),)))
    d4b = _two_task_scenario("D4b", (1.0, 1.0), backup_first=True,
                             backup_second=True)
    rows.extend(_single_rows("D4b", d4b,
                             (_MinimalBindingChange(), _ExtraHealthyBindingChange())))
    trajectory1 = _multi_scenario(
        "D4c-1_sequential", (2.0, 2.0, 2.0, 4.0),
        ("S1B", "S2B", "S3B"),
        ((0.0, ("S1",)), (3.0, ("S2",)), (6.0, ("S3",))))
    trajectory2 = _multi_scenario(
        "D4c-1_cancelled", (2.0, 3.0, 5.0),
        ("S1B", "S1C", "S2B"),
        ((0.0, ("S1",)), (1.0, ("S1B", "S2"))))
    rows.extend((_multi_row(trajectory1.name, trajectory1),
                 _multi_row(trajectory2.name, trajectory2)))
    for scenario in stage3b_multi_wave_scenarios()[1:3]:
        rows.append(_multi_row("D4c-2_" + scenario.name, scenario))
    return tuple(rows)
