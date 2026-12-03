"""静态图基线、保守比较工具与可手算的固定诊断反例。"""

from dataclasses import dataclass, replace
from math import hypot, isfinite
from numbers import Real
from random import Random
from statistics import fmean, pstdev
from typing import Mapping

from .feasibility import (FeasibilityStatus, check_necessary_conditions,
                          find_feasible_configuration, fuse_feasibility_evidence)
from .indicators import (compare_shared_denominator_realization,
                         evaluate_multi_wave_scenario,
                         evaluate_policies_with_evidence)
from .models import Assignment, Disturbance, DisturbanceWave, Link, Network, Node, Resource, Task
from .policies import FirstFitReconfiguration, NoReconfiguration, PrioritySwapReconfiguration
from .scenarios import MultiWaveScenario, Scenario, small_scenario, stage3_benchmark_scenarios, stage3b_multi_wave_scenarios
from .simulation import TransitionDelayModel
from .validation import validate_configuration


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
    sample_indices_a: Mapping[str, frozenset[int] | set[int]] | None = None,
    sample_indices_b: Mapping[str, frozenset[int] | set[int]] | None = None,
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
        if require_equal_counts and (sample_indices_a is not None
                                     or sample_indices_b is not None):
            ia = sample_indices_a.get(name) if sample_indices_a is not None else None
            ib = sample_indices_b.get(name) if sample_indices_b is not None else None
            if (ia is None or ib is None or not ia or not ib
                    or set(ia) != set(ib)
                    or (ca is not None and len(ia) != ca)
                    or (cb is not None and len(ib) != cb)):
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


@dataclass(frozen=True)
class PairedDisturbanceBatch:
    disturbances: tuple[Disturbance, ...]
    accepted: int
    attempts: int


@dataclass(frozen=True)
class PairedAreaJammingBatch:
    jammed_nodes: tuple[tuple[str, ...], ...]
    disturbances_by_architecture: dict[str, tuple[Disturbance, ...]]
    accepted: int
    attempts: int


def _paired_inputs(architectures_data: Mapping[str, tuple[Network, tuple[Assignment, ...]]],
                   *, coordinates: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not architectures_data:
        raise ValueError("architectures_data must be nonempty")
    names = tuple(sorted(architectures_data))
    reference = {node.node_id: node.position for node in architectures_data[names[0]][0].nodes}
    if coordinates and any(position is None for position in reference.values()):
        raise ValueError("paired area jamming requires coordinates on every node")
    for name in names:
        network, initial = architectures_data[name]
        current = {node.node_id: node.position for node in network.nodes}
        if current.keys() != reference.keys():
            raise ValueError("all architectures must have identical node IDs")
        if coordinates and current != reference:
            raise ValueError("all architectures must have identical node coordinates")
        if not validate_configuration(network, initial).valid:
            raise ValueError(f"{name} has an invalid initial configuration")
    return names, tuple(sorted(reference))


def _paired_options(intensity: float, replicates: int,
                    max_attempts: int | None) -> int:
    if (isinstance(intensity, bool) or not isinstance(intensity, Real)
            or not isfinite(intensity) or not 0 < intensity <= 1):
        raise ValueError("intensity must be in (0, 1]")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    attempts = replicates * 50 if max_attempts is None else max_attempts
    if type(attempts) is not int or attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    return attempts


def _all_affected(architectures_data: Mapping[str, tuple[Network, tuple[Assignment, ...]]],
                  disturbances: Mapping[str, Disturbance]) -> bool:
    return all(any(not valid for valid in validate_configuration(
        network.apply_disturbance(disturbances[name]), initial).task_valid.values())
        for name, (network, initial) in architectures_data.items())


def generate_paired_random_disturbances(
    architectures_data: Mapping[str, tuple[Network, tuple[Assignment, ...]]], *,
    intensity: float = .20, replicates: int = 10, seed: int = 42,
    max_attempts: int | None = None,
) -> PairedDisturbanceBatch:
    """同一节点失效集合施加于所有构型；只做整体接纳或整体丢弃。"""
    names, node_ids = _paired_inputs(architectures_data, coordinates=False)
    limit = _paired_options(intensity, replicates, max_attempts)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    count = max(1, round(len(node_ids) * intensity))
    rng = Random(seed)
    accepted = []
    for attempt in range(1, limit + 1):
        disturbance = Disturbance(failed_nodes=tuple(rng.sample(node_ids, count)))
        if _all_affected(architectures_data,
                         {name: disturbance for name in names}):
            accepted.append(disturbance)
            if len(accepted) == replicates:
                return PairedDisturbanceBatch(tuple(accepted), len(accepted), attempt)
    raise RuntimeError(f"paired random sampling accepted {len(accepted)}/{replicates} "
                       f"after {limit} attempts")


def generate_paired_area_jamming_disturbances(
    architectures_data: Mapping[str, tuple[Network, tuple[Assignment, ...]]], *,
    intensity: float = .20, replicates: int = 10, seed: int = 42,
    max_attempts: int | None = None,
) -> PairedAreaJammingBatch:
    """等规模空间邻域扰动：共享压制中心及节点区域，边故障由各构型边集决定。"""
    names, node_ids = _paired_inputs(architectures_data, coordinates=True)
    limit = _paired_options(intensity, replicates, max_attempts)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    reference = {node.node_id: node.position
                 for node in architectures_data[names[0]][0].nodes}
    count = max(1, round(len(node_ids) * intensity))
    rng = Random(seed)
    regions = []
    by_architecture = {name: [] for name in names}
    for attempt in range(1, limit + 1):
        center = reference[rng.choice(node_ids)]
        region = tuple(sorted(node_ids,
                              key=lambda node_id: (hypot(reference[node_id][0] - center[0],
                                                         reference[node_id][1] - center[1]),
                                                   node_id))[:count])
        jammed = set(region)
        disturbances = {name: Disturbance(failed_links=tuple(
            (link.source, link.target) for link in network.links
            if link.enabled and (link.source in jammed or link.target in jammed)))
            for name, (network, _) in architectures_data.items()}
        if _all_affected(architectures_data, disturbances):
            regions.append(tuple(sorted(region)))
            for name in names:
                by_architecture[name].append(disturbances[name])
            if len(regions) == replicates:
                return PairedAreaJammingBatch(
                    tuple(regions),
                    {name: tuple(by_architecture[name]) for name in names},
                    len(regions), attempt)
    raise RuntimeError(f"paired area sampling accepted {len(regions)}/{replicates} "
                       f"after {limit} attempts")


@dataclass(frozen=True)
class BatchComparisonRow:
    group: str
    condition: str
    architecture: str
    policy: str
    n: int
    accepted: int | None
    attempts: int | None
    unique_disturbances: int | None
    m1a: float | None
    m1b: float | None
    m2_low: float
    m2_upper: float
    p_unk: float
    m3: float
    m4: float
    p_act: float | None
    b4_low: float | None
    b4_upper: float | None
    delta_r: float
    p_eff: float | None
    p_late: float | None
    t_rec: float | None
    churn: float | None
    keep: float | None
    u_max: float | None
    min_q: float | None
    cancelled: float | None
    s_persist: float | None
    n_churn: int
    n_keep: int
    churn_indices: frozenset[int]
    keep_indices: frozenset[int]
    snapshot_scope: str


@dataclass(frozen=True)
class MetricOrder:
    condition: str
    policy: str
    metric: str
    ranking: MetricRanking


@dataclass(frozen=True)
class IntervalOrder:
    condition: str
    policy: str
    architecture_a: str
    architecture_b: str
    relation: str


@dataclass(frozen=True)
class DominanceOrder:
    condition: str
    policy: str
    architecture_a: str
    architecture_b: str
    result: DominanceResult


@dataclass(frozen=True)
class BatchComparisonResult:
    b1: tuple[BatchComparisonRow, ...]
    b2: tuple[BatchComparisonRow, ...]
    b3: tuple[BatchComparisonRow, ...]
    paired_random: PairedDisturbanceBatch
    paired_area: PairedAreaJammingBatch
    rankings: tuple[MetricOrder, ...]
    interval_orders: tuple[IntervalOrder, ...]
    dominance_orders: tuple[DominanceOrder, ...]


def _mean(values) -> float | None:
    valid = tuple(value for value in values if value is not None)
    return fmean(valid) if valid else None


def _single_batch_rows(
    group: str, condition: str, architecture: str,
    scenarios: tuple[Scenario, ...], policies: tuple,
    budget: int, *, accepted: int | None = None,
    attempts: int | None = None, unique_disturbances: int | None = None,
) -> tuple[BatchComparisonRow, ...]:
    evaluated = evaluate_policies_with_evidence(
        scenarios, policies, feasibility_budget=budget)
    m1a = _mean(lcc_ratio(scenario.network.apply_disturbance(scenario.disturbance),
                          scenario.network) for scenario in scenarios)
    m1b = _mean(directed_reachability_ratio(
        scenario.network.apply_disturbance(scenario.disturbance),
        scenario.network) for scenario in scenarios)
    shared = evaluated.shared
    return tuple(BatchComparisonRow(
        group, condition, architecture, item.policy_name, len(scenarios),
        accepted, attempts, unique_disturbances,
        m1a, m1b, shared.p_pot_low, shared.p_pot_upper, shared.p_unk,
        item.base_report.mean_final_quality, item.base_report.mean_r_rec,
        item.base_report.p_act, item.realization_rate_low,
        item.realization_rate_upper, item.base_report.mean_delta_r,
        item.base_report.p_eff, item.base_report.overtime_recovery_rate,
        item.base_report.mean_reconfig_time,
        item.base_report.mean_binding_churn,
        item.base_report.mean_healthy_preservation,
        item.base_report.mean_post_max_utilization,
        None, None, None,
        sum(record.binding_churn is not None for record in item.base_report.scenarios),
        sum(record.healthy_preservation is not None
            for record in item.base_report.scenarios),
        frozenset(index for index, record in enumerate(item.base_report.scenarios)
                  if record.binding_churn is not None),
        frozenset(index for index, record in enumerate(item.base_report.scenarios)
                  if record.healthy_preservation is not None),
        "扰动后结构 vs 全观察窗")
        for item in evaluated.reports)


def _attack_scenarios(
    network: Network, initial: tuple[Assignment, ...], mode: str,
    intensity: float, replicates: int, seed: int, *,
    horizon: float = 10.0, max_reconfig_time: float = 3.0,
    delay_model: TransitionDelayModel | None = None,
) -> tuple[Scenario, ...]:
    from .experiments import generate_attack_disturbance

    return tuple(Scenario(
        network, initial,
        disturbance=generate_attack_disturbance(
            network, initial, mode, intensity, Random(seed + index)),
        horizon=horizon, max_reconfig_time=max_reconfig_time,
        transition_delay_model=delay_model,
        name=f"{mode}_{intensity:g}_{index + 1}")
        for index in range(replicates))


def _hub_unique(network: Network, initial: tuple[Assignment, ...],
                intensity: float, seed: int) -> int:
    from .experiments import generate_attack_disturbance

    return len({generate_attack_disturbance(network, initial, "hub", intensity,
                                            Random(seed + index))
                for index in range(10)})


def run_b1_strategy_disturbance_comparison(
    *, replicates: int = 10, feasibility_budget: int = 2000,
    seed: int = 42,
) -> tuple[BatchComparisonRow, ...]:
    """B1：三策略、四类攻击；hub 用一份确定性压测并公开 10 种子的去重数。"""
    from .scaling import generate_heterogeneous_network

    network, initial = generate_heterogeneous_network(100, seed=seed)
    policies = (NoReconfiguration(), FirstFitReconfiguration(),
                PrioritySwapReconfiguration())
    rows = []
    for mode_index, mode in enumerate(("random", "hub", "function_D", "area_jamming")):
        count = 1 if mode == "hub" else replicates
        scenarios = _attack_scenarios(network, initial, mode, .20, count,
                                      seed + 100_000 * mode_index)
        rows.extend(_single_batch_rows(
            "B1", mode, "heterogeneous", scenarios, policies,
            feasibility_budget,
            unique_disturbances=(_hub_unique(network, initial, .20, seed)
                                 if mode == "hub" else None)))
    return tuple(rows)


def run_b2_delay_boundary_comparison(
    *, replicates: int = 10, feasibility_budget: int = 2000,
    seed: int = 42,
) -> tuple[BatchComparisonRow, ...]:
    """B2：固定扰动样本，仅改变切换模型的每槽位代价。"""
    from .scaling import generate_heterogeneous_network

    network, initial = generate_heterogeneous_network(100, seed=seed)
    policies = (FirstFitReconfiguration(), PrioritySwapReconfiguration())
    rows = []
    for mode_index, (mode, intensity) in enumerate((('function_D', .20), ('random', .15))):
        original = _attack_scenarios(
            network, initial, mode, intensity, replicates,
            seed + 200_000 * mode_index, horizon=15.0, max_reconfig_time=4.0)
        for per_slot in (.00, .05, .15, .30):
            model = TransitionDelayModel(1.0, per_slot, .02)
            scenarios = tuple(replace(scenario, transition_delay_model=model)
                              for scenario in original)
            rows.extend(_single_batch_rows(
                "B2", f"{mode}_{intensity:.2f}_slot{per_slot:.2f}",
                "heterogeneous", scenarios, policies, feasibility_budget))
    return tuple(rows)


def _multi_batch_rows(
    architecture: str, network: Network, initial: tuple[Assignment, ...],
    replicates: int, budget: int, seed: int,
) -> tuple[BatchComparisonRow, ...]:
    from .experiments import generate_attack_disturbance

    policies = (FirstFitReconfiguration(), PrioritySwapReconfiguration())
    measurements: dict[str, list] = {type(policy).__name__: [] for policy in policies}
    static: list[tuple[float | None, float | None, FeasibilityStatus]] = []
    for index in range(replicates):
        attacks = tuple(generate_attack_disturbance(
            network, initial, mode, .08,
            Random(seed + 300_000 + 10_000 * index + wave_index))
            for wave_index, mode in enumerate(("random", "hub", "area_jamming")))
        scenario = MultiWaveScenario(
            network, initial,
            tuple(DisturbanceWave(time, attack)
                  for time, attack in zip((0., 4., 8.), attacks)),
            horizon=12., max_reconfig_time=3.,
            name=f"{architecture}_multi_{index + 1}")
        measured = tuple(evaluate_multi_wave_scenario(
            scenario, policy, feasibility_budget=budget) for policy in policies)
        snapshots = tuple(item.reconfig_result.final_network for item in measured)
        if snapshots[0] != snapshots[1]:
            raise AssertionError("policies must share the final cumulative network")
        snapshot = snapshots[0]
        nc = check_necessary_conditions(snapshot)
        search = find_feasible_configuration(snapshot, initial, budget)
        evidence = fuse_feasibility_evidence(
            snapshot, search,
            (item.reconfig_result.final_assignments for item in measured),
            nc_result=nc)
        static.append((lcc_ratio(snapshot, network),
                       directed_reachability_ratio(snapshot, network),
                       evidence.status))
        for item in measured:
            measurements[item.policy_name].append(item)
    f = sum(status == FeasibilityStatus.FEASIBLE for _, _, status in static)
    u = sum(status == FeasibilityStatus.UNKNOWN for _, _, status in static)
    return tuple(BatchComparisonRow(
        "B3b", "multi_wave", architecture, name, replicates,
        None, None, None,
        _mean(item[0] for item in static), _mean(item[1] for item in static),
        f / replicates, (f + u) / replicates, u / replicates,
        fmean(item.final_quality for item in values),
        fmean(item.r_rec for item in values),
        None, None, None,
        fmean(item.delta_r for item in values),
        None, None, None, None, None, None,
        fmean(item.min_quality for item in values),
        fmean(item.cancelled_plan_count for item in values),
        _mean(item.reconfig_persistence_ratio for item in values),
        0, 0, frozenset(), frozenset(),
        "最后一波累计结构快照 vs 全观察窗")
        for name, values in measurements.items())


_ORDER_METRICS = {
    "M1a": ("m1a", True), "M1b": ("m1b", True),
    "M3": ("m3", True), "M4": ("m4", True),
    "delta_r": ("delta_r", True), "P_act": ("p_act", True),
    "C_churn": ("churn", False), "S_keep": ("keep", True),
    "U_max": ("u_max", False), "min_Q": ("min_q", True),
}


def _architecture_orders(rows: tuple[BatchComparisonRow, ...]) -> tuple[
    tuple[MetricOrder, ...], tuple[IntervalOrder, ...], tuple[DominanceOrder, ...]]:
    from itertools import combinations

    names = ("concentrated", "dispersed", "cross_linked")
    rankings = []
    intervals = []
    dominances = []
    conditions = tuple(dict.fromkeys(row.condition for row in rows))
    for condition in conditions:
        for policy in ("FirstFitReconfiguration", "PrioritySwapReconfiguration"):
            selected = {row.architecture: row for row in rows
                        if row.condition == condition and row.policy == policy}
            if set(selected) != set(names):
                raise AssertionError("every architecture must be evaluated for each condition")
            for metric, (field, higher) in _ORDER_METRICS.items():
                if metric == "min_Q" and condition != "multi_wave":
                    continue
                rankings.append(MetricOrder(
                    condition, policy, metric,
                    rank_by_metric({name: getattr(selected[name], field) for name in names},
                                   higher_is_better=higher)))
            for left, right in combinations(names, 2):
                a, b = selected[left], selected[right]
                intervals.append(IntervalOrder(
                    condition, policy, left, right,
                    compare_intervals(a.m2_low, a.m2_upper,
                                      b.m2_low, b.m2_upper)))
                directions = {"p_act": "higher", "m4": "higher",
                              "churn": "lower", "keep": "higher"}
                def counts(row: BatchComparisonRow) -> dict[str, int]:
                    return {"p_act": row.n, "m4": row.n,
                            "churn": row.n_churn, "keep": row.n_keep}
                def indices(row: BatchComparisonRow) -> dict[str, frozenset[int]]:
                    return {"p_act": frozenset(range(row.n)),
                            "m4": frozenset(range(row.n)),
                            "churn": row.churn_indices,
                            "keep": row.keep_indices}
                dominances.append(DominanceOrder(
                    condition, policy, left, right,
                    compare_multidim_dominance(
                        {key: getattr(a, key) for key in directions},
                        {key: getattr(b, key) for key in directions},
                        directions, sample_counts_a=counts(a),
                        sample_counts_b=counts(b),
                        sample_indices_a=indices(a),
                        sample_indices_b=indices(b),
                        require_equal_counts=True)))
    return tuple(rankings), tuple(intervals), tuple(dominances)


def run_b3_architecture_comparison(
    *, replicates: int = 10, feasibility_budget: int = 2000,
    seed: int = 42,
) -> tuple[tuple[BatchComparisonRow, ...], PairedDisturbanceBatch,
           PairedAreaJammingBatch, tuple[MetricOrder, ...],
           tuple[IntervalOrder, ...], tuple[DominanceOrder, ...]]:
    """B3a 条件配对与 B3b 同规则适应性；固定样本数值权衡不作总体推断。"""
    from .architectures import generate_architecture_network, verify_equal_budget

    names = ("concentrated", "dispersed", "cross_linked")
    generated = {name: generate_architecture_network(name, 100, seed=seed)
                 for name in names}
    verify_equal_budget({name: pair[0] for name, pair in generated.items()})
    paired_random = generate_paired_random_disturbances(
        generated, replicates=replicates, seed=seed)
    paired_area = generate_paired_area_jamming_disturbances(
        generated, replicates=replicates, seed=seed)
    policies = (FirstFitReconfiguration(), PrioritySwapReconfiguration())
    rows = []
    for name, (network, initial) in generated.items():
        for condition, disturbances, accepted, attempts in (
            ("paired_random", paired_random.disturbances,
             paired_random.accepted, paired_random.attempts),
            ("paired_area_jamming",
             paired_area.disturbances_by_architecture[name],
             paired_area.accepted, paired_area.attempts),
        ):
            scenarios = tuple(Scenario(
                network, initial, disturbance=disturbance,
                max_reconfig_time=3., name=f"{name}_{condition}_{index + 1}")
                for index, disturbance in enumerate(disturbances))
            rows.extend(_single_batch_rows(
                "B3a", condition, name, scenarios, policies,
                feasibility_budget, accepted=accepted, attempts=attempts))
        hub = _attack_scenarios(network, initial, "hub", .20, 1, seed)
        rows.extend(_single_batch_rows(
            "B3b", "hub", name, hub, policies, feasibility_budget,
            unique_disturbances=_hub_unique(network, initial, .20, seed)))
        function_d = _attack_scenarios(network, initial, "function_D", .20,
                                       replicates, seed + 200_000)
        rows.extend(_single_batch_rows(
            "B3b", "function_D", name, function_d, policies,
            feasibility_budget))
        rows.extend(_multi_batch_rows(name, network, initial,
                                      replicates, feasibility_budget, seed))
    rows = tuple(rows)
    rankings, intervals, dominances = _architecture_orders(rows)
    return rows, paired_random, paired_area, rankings, intervals, dominances


def run_stage5_baseline_batch_comparison(
    *, replicates: int = 10, feasibility_budget: int = 2000,
    seed: int = 42,
) -> BatchComparisonResult:
    """统一运行 B1/B2/B3，不写文件、不绘图。"""
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be a nonnegative integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    b1 = run_b1_strategy_disturbance_comparison(
        replicates=replicates, feasibility_budget=feasibility_budget, seed=seed)
    b2 = run_b2_delay_boundary_comparison(
        replicates=replicates, feasibility_budget=feasibility_budget, seed=seed)
    b3, paired_random, paired_area, rankings, intervals, dominances = (
        run_b3_architecture_comparison(
            replicates=replicates, feasibility_budget=feasibility_budget,
            seed=seed))
    return BatchComparisonResult(b1, b2, b3, paired_random, paired_area,
                                 rankings, intervals, dominances)


@dataclass(frozen=True)
class RangeStatistics:
    mean: float
    minimum: float
    maximum: float
    std: float


def _range(values) -> RangeStatistics:
    values = tuple(float(value) for value in values)
    minimum, maximum = min(values), max(values)
    mean = min(max(fmean(values), minimum), maximum)
    return RangeStatistics(mean, minimum, maximum,
                           pstdev(values))


@dataclass(frozen=True)
class HubArchitectureRepeat:
    architecture: str
    unique_disturbances: int
    m1a: RangeStatistics
    m1b: RangeStatistics
    m2_low: RangeStatistics
    m2_upper: RangeStatistics
    m4_first_fit: RangeStatistics
    m4_priority_swap: RangeStatistics


@dataclass(frozen=True)
class HubRepeatCheckResult:
    replicates: int
    seed: int
    rows: tuple[HubArchitectureRepeat, ...]
    reversal_first_fit_count: int
    reversal_first_fit_ratio: float
    reversal_priority_swap_count: int
    reversal_priority_swap_ratio: float
    sample_scope: str


def run_hub_tie_breaking_repeat_check(
    *, replicates: int = 10, feasibility_budget: int = 2000,
    seed: int = 42,
) -> HubRepeatCheckResult:
    """同一构型的枢纽并列破除重复；反转频次只描述当前种子样本。"""
    from .architectures import generate_architecture_network

    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be positive")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be nonnegative")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    names = ("concentrated", "dispersed", "cross_linked")
    rows = []
    observations = {}
    for name in names:
        network, initial = generate_architecture_network(name, 100, seed=seed)
        scenarios = _attack_scenarios(network, initial, "hub", .20,
                                      replicates, seed)
        evaluated = evaluate_policies_with_evidence(
            scenarios, (FirstFitReconfiguration(), PrioritySwapReconfiguration()),
            feasibility_budget=feasibility_budget)
        m1a = tuple(lcc_ratio(network.apply_disturbance(scenario.disturbance),
                              network) for scenario in scenarios)
        m1b = tuple(directed_reachability_ratio(
            network.apply_disturbance(scenario.disturbance), network)
            for scenario in scenarios)
        statuses = evaluated.shared.evidence
        m2_low = tuple(float(item.status == FeasibilityStatus.FEASIBLE)
                       for item in statuses)
        m2_upper = tuple(float(item.status != FeasibilityStatus.INFEASIBLE)
                         for item in statuses)
        ff = tuple(item.r_rec for item in evaluated.reports[0].base_report.scenarios)
        ps = tuple(item.r_rec for item in evaluated.reports[1].base_report.scenarios)
        rows.append(HubArchitectureRepeat(
            name, len({scenario.disturbance for scenario in scenarios}),
            _range(m1a), _range(m1b), _range(m2_low), _range(m2_upper),
            _range(ff), _range(ps)))
        observations[name] = (m1a, m1b, ff, ps)
    c, d = observations["concentrated"], observations["dispersed"]
    def reversal(index: int, policy_index: int) -> bool:
        return ((c[0][index] >= d[0][index] or c[1][index] >= d[1][index])
                and d[policy_index][index] > c[policy_index][index])
    first_fit = sum(reversal(index, 2) for index in range(replicates))
    priority = sum(reversal(index, 3) for index in range(replicates))
    return HubRepeatCheckResult(
        replicates, seed, tuple(rows), first_fit, first_fit / replicates,
        priority, priority / replicates,
        "同一构型下的并列破除扰动重复；非独立网络实例，频次不外推为概率")


@dataclass(frozen=True)
class UnknownPolicyEvidence:
    policy: str
    p_act: float
    b4_low: float | None
    b4_upper: float | None


@dataclass(frozen=True)
class UnknownBudgetResult:
    budget: int
    total: int
    nc_pass_count: int
    feasible_count: int
    unknown_count: int
    p_pot_low: float
    p_pot_upper: float
    w_pot: float
    p_unk: float
    policies: tuple[UnknownPolicyEvidence, ...]
    shared_ff_vs_ps: str
    conservative_ff_vs_ps: str


@dataclass(frozen=True)
class NonZeroUnknownSliceResult:
    rows: tuple[UnknownBudgetResult, ...]
    control_nc_pass: bool
    control_exhaustive_status: FeasibilityStatus
    scenario_names: tuple[str, ...]


def _packing_scenarios() -> tuple[Scenario, ...]:
    """容量总量足够但不可拆分任务装箱失败；另有可恢复对照。"""
    nodes = (Node("N"),)
    resources = tuple(Resource(f"S{i}", "N", "S", 4)
                      for i in range(1, 6)) + (Resource("S6", "N", "S", 2),)
    resources += tuple(Resource(f"{kind}{i}", "N", kind, 4)
                       for kind in ("D", "A") for i in range(1, 7))
    tasks = tuple(Task(f"T{i}", demand=(3 if i <= 4 else 2))
                  for i in range(1, 7))
    initial = tuple(Assignment(f"T{i}", f"S{min(i, 5)}",
                               f"D{min(i, 5)}", f"A{min(i, 5)}")
                    for i in range(1, 7))
    network = Network(nodes, resources, (), tasks)
    if not validate_configuration(network, initial).valid:
        raise AssertionError("packing example initial configuration must be valid")
    failures = tuple(f"S{i}" for i in range(1, 6)) + ("D1", "D2", "A1", "A2")
    cases = tuple(Scenario(
        network, initial,
        disturbance=Disturbance(failed_resources=(resource_id,)),
        max_reconfig_time=3.0, name=f"packing_{resource_id}")
        for resource_id in failures)
    return cases + (stage3_benchmark_scenarios()[2],)


def _nc_not_sufficient_control() -> Network:
    return Network(
        (Node("N"),),
        tuple(Resource(f"{kind}{i}", "N", kind, 4)
              for kind in ("S", "D", "A") for i in range(2)),
        (), tuple(Task(f"T{i}", demand=demand)
                  for i, demand in enumerate((3, 3, 2))))


def run_nonzero_unknown_validation_slice(
    *, budgets: tuple[int, ...] = (50, 500, 2000),
) -> NonZeroUnknownSliceResult:
    """正预算下保留真实 UNKNOWN，并展示共享分母与独立区间的不同结论。"""
    budgets = tuple(budgets)
    if not budgets or any(type(budget) is not int or budget <= 0
                          for budget in budgets):
        raise ValueError("budgets must contain positive integers")
    scenarios = _packing_scenarios()
    policies = (NoReconfiguration(), FirstFitReconfiguration(),
                PrioritySwapReconfiguration())
    rows = []
    for budget in budgets:
        evaluated = evaluate_policies_with_evidence(
            scenarios, policies, feasibility_budget=budget)
        shared = evaluated.shared
        ff, ps = evaluated.reports[1:]
        rows.append(UnknownBudgetResult(
            budget, len(scenarios),
            sum(item.feasible_possible for item in shared.necessary_conditions),
            sum(item.status == FeasibilityStatus.FEASIBLE for item in shared.evidence),
            shared.unknown_count, shared.p_pot_low, shared.p_pot_upper,
            shared.p_pot_upper - shared.p_pot_low, shared.p_unk,
            tuple(UnknownPolicyEvidence(
                item.policy_name, item.base_report.p_act,
                item.realization_rate_low, item.realization_rate_upper)
                for item in evaluated.reports),
            compare_shared_denominator_realization(ff, ps),
            compare_intervals(ff.realization_rate_low, ff.realization_rate_upper,
                              ps.realization_rate_low, ps.realization_rate_upper)))
    control = _nc_not_sufficient_control()
    return NonZeroUnknownSliceResult(
        tuple(rows), check_necessary_conditions(control).feasible_possible,
        find_feasible_configuration(control, budget=1000).status,
        tuple(scenario.name for scenario in scenarios))
