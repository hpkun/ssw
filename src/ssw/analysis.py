"""20 项指标的秩相关、受控单因素响应和基于观测值的短板归因。"""

from dataclasses import dataclass, replace
from math import sqrt
from random import Random
from typing import Sequence

from .architectures import generate_architecture_network
from .experiments import generate_attack_disturbance
from .indicators import (INDICATOR_SPECS, IndicatorReport,
                         evaluate_policies_with_evidence,
                         _evaluate_indicators_impl, _evaluate_multi_wave_with_prepared,
                         _post_resource_state, _prepare_multi_wave_scenario,
                         _prepare_shared_scenarios)
from .models import Disturbance, DisturbanceWave, Network
from .policies import FirstFitReconfiguration, PrioritySwapReconfiguration
from .scenarios import MultiWaveScenario, Scenario, stage3_benchmark_scenarios
from .simulation import TransitionDelayModel


def _normative_values(report) -> tuple[float | None, ...]:
    """A1 取冻结融合证据；B4 仅在分母已证确定时参与点值统计。"""
    values = []
    for spec in INDICATOR_SPECS:
        if spec.code == "A1":
            values.append(report.p_pot_low)
        elif spec.code == "B4":
            values.append(report.realization_rate_low
                          if report.p_unk == 0 and report.p_pot_low > 0 else None)
        else:
            values.append(getattr(report.base_report, spec.field_name))
    return tuple(values)


def _average_ranks(values: Sequence[float]) -> tuple[float, ...]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return tuple(ranks)


def spearman_correlation(
    xs: Sequence[float | None], ys: Sequence[float | None],
) -> tuple[float | None, int]:
    """配对剔除空值、并列值取平均秩；零方差或不足三对返回 None。"""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have equal length")
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if x is not None and y is not None]
    count = len(pairs)
    if count < 3:
        return None, count
    ranks_x = _average_ranks([x for x, _ in pairs])
    ranks_y = _average_ranks([y for _, y in pairs])
    mean_x = sum(ranks_x) / count
    mean_y = sum(ranks_y) / count
    centered_x = [value - mean_x for value in ranks_x]
    centered_y = [value - mean_y for value in ranks_y]
    variance_x = sum(value * value for value in centered_x)
    variance_y = sum(value * value for value in centered_y)
    if variance_x == 0 or variance_y == 0:
        return None, count
    rho = (sum(x * y for x, y in zip(centered_x, centered_y))
           / sqrt(variance_x * variance_y))
    return max(-1.0, min(1.0, rho)), count


@dataclass(frozen=True)
class IndicatorCondition:
    architecture: str
    attack_mode: str
    intensity: float
    policy_name: str
    timing_profile: str
    values: tuple[float | None, ...]


@dataclass(frozen=True)
class CorrelationPair:
    left: str
    right: str
    rho: float
    paired_count: int


@dataclass(frozen=True)
class IndicatorCorrelationResult:
    num_nodes: int
    replicates: int
    feasibility_budget: int
    seed: int
    codes: tuple[str, ...]
    conditions: tuple[IndicatorCondition, ...]
    matrix: tuple[tuple[float | None, ...], ...]
    paired_counts: tuple[tuple[int, ...], ...]
    strong_pairs: tuple[CorrelationPair, ...]
    weak_pairs: tuple[CorrelationPair, ...]


@dataclass(frozen=True)
class SensitivityEntry:
    factor: str
    indicator_code: str
    low_value: float | None
    high_value: float | None
    delta: float | None
    response: str


@dataclass(frozen=True)
class AttributionCase:
    category: str
    source_condition: str
    key_metrics: dict[str, float | None]
    optimization_direction: str


@dataclass(frozen=True)
class IndicatorSensitivityResult:
    num_nodes: int
    replicates: int
    feasibility_budget: int
    seed: int
    factor_names: tuple[str, ...]
    entries: tuple[SensitivityEntry, ...]
    attribution_cases: tuple[AttributionCase, ...]


def _validate_options(num_nodes: int, replicates: int,
                      feasibility_budget: int, seed: int) -> None:
    if type(num_nodes) is not int or num_nodes < 20 or num_nodes % 10:
        raise ValueError("num_nodes must be >=20 and a multiple of 10")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be positive")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be nonnegative")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")


def _scenarios(
    network: Network, initial: tuple, mode: str, intensity: float,
    replicates: int, seed: int, *, horizon: float = 15.0,
    max_reconfig_time: float = 4.0,
    delay_model: TransitionDelayModel | None = None,
    disturbances: tuple[Disturbance, ...] | None = None,
) -> tuple[Scenario, ...]:
    if disturbances is None:
        disturbances = tuple(generate_attack_disturbance(
            network, initial, mode, intensity, Random(seed + index))
            for index in range(replicates))
    return tuple(Scenario(network, initial, disturbance=disturbance,
                          horizon=horizon, max_reconfig_time=max_reconfig_time,
                          transition_delay_model=delay_model,
                          name=f"{mode}_{intensity:g}_{index + 1}")
                 for index, disturbance in enumerate(disturbances))


def _reports(scenarios: tuple[Scenario, ...], policies: tuple,
             budget: int) -> tuple[IndicatorReport, ...]:
    shared = _prepare_shared_scenarios(scenarios, budget)
    return tuple(_evaluate_indicators_impl(scenarios, policy, budget, shared)
                 for policy in policies)


def run_indicator_correlation_analysis(
    *, num_nodes: int = 30, replicates: int = 6,
    feasibility_budget: int = 500, seed: int = 42,
) -> IndicatorCorrelationResult:
    """结构/攻击/策略与容量、可用性、时效边界条件共同覆盖 20 项指标。"""
    _validate_options(num_nodes, replicates, feasibility_budget, seed)
    conditions = []
    policies = (FirstFitReconfiguration(), PrioritySwapReconfiguration())
    generated = {name: generate_architecture_network(name, num_nodes, seed=seed)
                 for name in ("concentrated", "dispersed", "cross_linked")}
    for architecture, (network, initial) in generated.items():
        for intensity in (0.10, 0.20, 0.30):
            for mode_index, mode in enumerate(("random", "hub", "area_jamming")):
                scenarios = _scenarios(network, initial, mode, intensity,
                                       replicates, seed + 1000 * mode_index)
                for policy, report in zip(policies, _reports(scenarios, policies,
                                                             feasibility_budget)):
                    conditions.append(IndicatorCondition(
                        architecture, mode, intensity, type(policy).__name__, "常数基线",
                        tuple(getattr(report, spec.field_name) for spec in INDICATOR_SPECS)))
    network, initial = generated["dispersed"]
    original = _scenarios(network, initial, "random", 0.20,
                          replicates, seed + 20000)
    for profile, scenarios in (
        ("紧时限", tuple(replace(scenario, max_reconfig_time=1.5)
                       for scenario in original)),
        ("参数化时延", tuple(replace(
            scenario, max_reconfig_time=4.0,
            transition_delay_model=TransitionDelayModel(1.0, 0.1, 0.02))
            for scenario in original)),
    ):
        for policy, report in zip(policies, _reports(scenarios, policies,
                                                     feasibility_budget)):
            conditions.append(IndicatorCondition(
                "dispersed", "random", 0.20, type(policy).__name__, profile,
                tuple(getattr(report, spec.field_name) for spec in INDICATOR_SPECS)))
    # 同预算主对照之外，加入实际容量和备份可用性边界；相关性不会把常数误记为 0。
    richer = Network(network.nodes,
                     tuple(replace(resource, capacity=resource.capacity + 10)
                           for resource in network.resources),
                     network.links, network.tasks)
    sparse_network, sparse_initial = generated["concentrated"]
    active_ids = {rid for assignment in sparse_initial for rid in assignment.resource_ids}
    sparse = Network(sparse_network.nodes,
                     tuple(replace(resource, available=False)
                           if resource.resource_id not in active_ids else resource
                           for resource in sparse_network.resources),
                     sparse_network.links, sparse_network.tasks)
    for label, candidate_network, candidate_initial in (
        ("容量整体+10", richer, initial),
        ("备份不可用", sparse, sparse_initial),
    ):
        scenarios = _scenarios(candidate_network, candidate_initial, "random", 0.20,
                               replicates, seed + 21000)
        for policy, report in zip(policies, _reports(scenarios, policies,
                                                     feasibility_budget)):
            conditions.append(IndicatorCondition(
                label, "random", 0.20, type(policy).__name__, "常数基线",
                tuple(getattr(report, spec.field_name) for spec in INDICATOR_SPECS)))
    reference_case = stage3_benchmark_scenarios()[2]
    for policy, report in zip(policies, _reports(
        (reference_case,), policies, max(feasibility_budget, 100_000))):
        conditions.append(IndicatorCondition(
            "reference_B3", "directed_link", 0.0, type(policy).__name__, "常数基线",
            tuple(getattr(report, spec.field_name) for spec in INDICATOR_SPECS)))
    codes = tuple(spec.code for spec in INDICATOR_SPECS)
    columns = tuple(tuple(condition.values[index] for condition in conditions)
                    for index in range(len(codes)))
    matrix = []
    counts = []
    pairs = []
    for left in range(len(codes)):
        row = []
        paired = []
        for right in range(len(codes)):
            rho, count = spearman_correlation(columns[left], columns[right])
            row.append(rho)
            paired.append(count)
            if left < right and rho is not None:
                pairs.append(CorrelationPair(codes[left], codes[right], rho, count))
        matrix.append(tuple(row))
        counts.append(tuple(paired))
    strong = tuple(sorted((pair for pair in pairs if abs(pair.rho) >= .85),
                          key=lambda pair: (-abs(pair.rho), pair.left, pair.right)))
    weak = tuple(sorted(pairs, key=lambda pair: (abs(pair.rho), pair.left, pair.right))[:10])
    return IndicatorCorrelationResult(num_nodes, replicates, feasibility_budget,
                                      seed, codes, tuple(conditions), tuple(matrix),
                                      tuple(counts), strong, weak)


def run_indicator_sensitivity_analysis(
    *, num_nodes: int = 30, replicates: int = 8,
    feasibility_budget: int = 500, seed: int = 42,
) -> IndicatorSensitivityResult:
    """每对仅改一项受控因素；响应标签根据实际 Δ 自动计算。"""
    _validate_options(num_nodes, replicates, feasibility_budget, seed)
    concentrated, concentrated_initial = generate_architecture_network(
        "concentrated", num_nodes, seed=seed)
    dispersed, initial = generate_architecture_network("dispersed", num_nodes, seed=seed)
    cross, cross_initial = generate_architecture_network("cross_linked", num_nodes, seed=seed)
    policy = FirstFitReconfiguration()
    baseline_scenarios = _scenarios(dispersed, initial, "random", .10,
                                    replicates, seed + 10000)
    baseline_shared = _prepare_shared_scenarios(baseline_scenarios, feasibility_budget)
    baseline = _evaluate_indicators_impl(baseline_scenarios, policy,
                                         feasibility_budget, baseline_shared)
    active = {rid for assignment in initial for rid in assignment.resource_ids}
    richer = Network(dispersed.nodes,
                     tuple(replace(resource, capacity=resource.capacity + 1)
                           if resource.resource_id not in active else resource
                           for resource in dispersed.resources),
                     dispersed.links, dispersed.tasks)
    disturbances = tuple(scenario.disturbance for scenario in baseline_scenarios)
    richer_scenarios = _scenarios(richer, initial, "random", .10, replicates,
                                  seed + 10000, disturbances=disturbances)
    capacity_high = _reports(richer_scenarios, (policy,), feasibility_budget)[0]
    concentrated_scenarios = _scenarios(
        concentrated, concentrated_initial, "random", .10,
        replicates, seed + 10000, disturbances=disturbances)
    concentration_low = _reports(concentrated_scenarios, (policy,), feasibility_budget)[0]
    area_low_scenarios = _scenarios(dispersed, initial, "area_jamming", .20,
                                    replicates, seed + 20000)
    area_high_scenarios = _scenarios(cross, cross_initial, "area_jamming", .20,
                                     replicates, seed + 20000)
    area_low = _reports(area_low_scenarios, (policy,), feasibility_budget)[0]
    area_high = _reports(area_high_scenarios, (policy,), feasibility_budget)[0]
    # 高强度在同一批低强度命中节点上追加节点，严格只增加毁伤数量。
    high_disturbances = []
    target_count = max(1, round(len(dispersed.nodes) * .30))
    node_ids = {node.node_id for node in dispersed.nodes}
    for index, disturbance in enumerate(disturbances):
        chosen = set(disturbance.failed_nodes)
        remaining = sorted(node_ids - chosen)
        extra = max(0, target_count - len(chosen))
        chosen.update(Random(seed + 50000 + index).sample(remaining, extra))
        high_disturbances.append(Disturbance(failed_nodes=tuple(sorted(chosen))))
    high_intensity = _reports(
        _scenarios(dispersed, initial, "random", .30, replicates,
                   seed + 10000, disturbances=tuple(high_disturbances)),
        (policy,), feasibility_budget)[0]
    delayed_scenarios = tuple(replace(
        scenario, max_reconfig_time=2.0,
        transition_delay_model=TransitionDelayModel(1.0, 0.1, 0.02))
        for scenario in baseline_scenarios)
    delayed = _reports(delayed_scenarios, (policy,), feasibility_budget)[0]
    factors = (
        ("capacity_redundancy", baseline, capacity_high),
        ("node_dispersion", concentration_low, baseline),
        ("cross_link_reallocation", area_low, area_high),
        ("attack_intensity", baseline, high_intensity),
        ("deadline_and_delay", baseline, delayed),
    )
    entries = []
    for name, low, high in factors:
        for spec in INDICATOR_SPECS:
            low_value = getattr(low, spec.field_name)
            high_value = getattr(high, spec.field_name)
            delta = (high_value - low_value
                     if low_value is not None and high_value is not None else None)
            label = ("N/A" if delta is None else
                     "sensitive" if abs(delta) >= 1e-3 else "insensitive")
            entries.append(SensitivityEntry(name, spec.code, low_value,
                                            high_value, delta, label))
    by_key = {(entry.factor, entry.indicator_code): entry for entry in entries}
    # 固定的真实参考案例 B3 恰能隔离客观可行与 FirstFit 兑现失败。
    reference_case = stage3_benchmark_scenarios()[2]
    first_fit_ref, priority_ref = _reports(
        (reference_case,), (FirstFitReconfiguration(), PrioritySwapReconfiguration()),
        max(feasibility_budget, 100_000))
    # 跨波与资源余量来自真实三波仿真，而非预设的诊断值。
    waves = tuple(DisturbanceWave(time, generate_attack_disturbance(
        concentrated, concentrated_initial, mode, .08,
        Random(seed + 30000 + index)))
        for index, (time, mode) in enumerate(zip((0.0, 4.0, 8.0),
                                                  ("random", "hub", "area_jamming"))))
    multi_scenario = MultiWaveScenario(concentrated, concentrated_initial, waves)
    prepared = _prepare_multi_wave_scenario(multi_scenario, 0)
    multi = _evaluate_multi_wave_with_prepared(multi_scenario, policy, prepared)
    margin = _post_resource_state(multi.reconfig_result.final_network,
                                  multi.reconfig_result.final_assignments)[1]
    cases = (
        AttributionCase("结构集中短板", "node_dispersion: concentrated→dispersed",
                        {"A3_low": concentration_low.node_dispersion,
                         "A3_high": baseline.node_dispersion,
                         "C1_low": concentration_low.mean_r_rec,
                         "C1_high": baseline.mean_r_rec},
                        "检查高容量功能资源在节点间的集中度。"),
        AttributionCase("策略兑现短板", "固定参考案例 B3: 有向链路断联联合调整（搜索预算≥100000）",
                        {"P_pot_low": first_fit_ref.p_pot_low,
                         "FirstFit_P_act": first_fit_ref.p_act,
                         "PrioritySwap_P_act": priority_ref.p_act,
                         "FirstFit_affected_recovery": first_fit_ref.mean_affected_recovery,
                         "PrioritySwap_affected_recovery": priority_ref.mean_affected_recovery},
                        "在已证可行场景检验正常任务腾挪与策略兑现。"),
        AttributionCase("响应时效短板", "deadline_and_delay: 宽松常数→紧时限参数化",
                        {"C5_low": baseline.overtime_recovery_rate,
                         "C5_high": delayed.overtime_recovery_rate,
                         "C4_low": baseline.mean_reconfig_time,
                         "C4_high": delayed.mean_reconfig_time,
                         "B2_delta": by_key["deadline_and_delay", "B2"].delta},
                        "检查时限及参数化切换耗时；该模型非实测装备延迟。"),
        AttributionCase("跨波存续/余量短板", "concentrated/random→hub→area_jamming",
                        {"S_persist": multi.reconfig_persistence_ratio,
                         "persistence_sample_count": float(multi.persistence_sample_count),
                         "Q_final": multi.final_quality, "Q_min": multi.min_quality,
                         "post_capacity_margin": margin},
                        "联合检查跨波配置存续与期末剩余容量。"),
    )
    return IndicatorSensitivityResult(num_nodes, replicates, feasibility_budget,
                                      seed, tuple(name for name, _, _ in factors),
                                      tuple(entries), cases)


@dataclass(frozen=True)
class NormativeCondition:
    architecture: str
    attack_mode: str
    intensity: float
    policy_name: str
    profile: str
    p_unk: float
    values: tuple[float | None, ...]


@dataclass(frozen=True)
class CorrelationGroup:
    name: str
    condition_count: int
    strong_pairs: tuple[CorrelationPair, ...]


@dataclass(frozen=True)
class StructuralRange:
    code: str
    minimum: float
    maximum: float


@dataclass(frozen=True)
class NormativeCorrelationResult:
    scope: str
    conditions: tuple[NormativeCondition, ...]
    matrix: tuple[tuple[float | None, ...], ...]
    paired_counts: tuple[tuple[int, ...], ...]
    strong_pairs: tuple[CorrelationPair, ...]
    architecture_groups: tuple[CorrelationGroup, ...]
    policy_groups: tuple[CorrelationGroup, ...]
    structure_conditions: tuple[NormativeCondition, ...]
    structure_signatures: tuple[tuple, ...]
    cross_cluster_link_counts: tuple[int, ...]
    structural_ranges: tuple[StructuralRange, ...]
    core_pairs: tuple[tuple[str, str, float | None, int], ...]


def _normative_matrix(conditions: Sequence[NormativeCondition]):
    codes = tuple(spec.code for spec in INDICATOR_SPECS)
    columns = tuple(tuple(item.values[index] for item in conditions)
                    for index in range(len(codes)))
    matrix = []
    counts = []
    pairs = []
    for left, code in enumerate(codes):
        row = []
        count_row = []
        for right in range(len(codes)):
            rho, count = spearman_correlation(columns[left], columns[right])
            row.append(rho)
            count_row.append(count)
            if left < right and rho is not None:
                pairs.append(CorrelationPair(code, codes[right], rho, count))
        matrix.append(tuple(row))
        counts.append(tuple(count_row))
    strong = tuple(sorted((pair for pair in pairs if abs(pair.rho) >= .85),
                          key=lambda pair: (-abs(pair.rho), pair.left, pair.right)))
    return tuple(matrix), tuple(counts), strong


def _structural_networks(num_nodes: int, seed: int):
    """三种节点模板、两档备份容量和两档备份可用性组成 12 个真结构。"""
    for architecture in ("concentrated", "dispersed", "cross_linked"):
        base, initial = generate_architecture_network(architecture, num_nodes, seed=seed)
        active = {rid for assignment in initial for rid in assignment.resource_ids}
        for tier in (0, 1):
            for backup_mode in ("all", "sparse"):
                resources = tuple(replace(
                    resource,
                    capacity=resource.capacity + tier
                    if resource.resource_id not in active else resource.capacity,
                    available=(resource.available if backup_mode == "all" else
                               resource.resource_id in active or
                               int(resource.resource_id[1:]) % 3 == 0))
                    for resource in base.resources)
                candidate = Network(base.nodes, resources, base.links, base.tasks)
                signature = (architecture, tier, backup_mode,
                             tuple((r.resource_id, r.capacity, r.available)
                                   for r in resources),
                             tuple((l.source, l.target) for l in base.links))
                yield architecture, tier, backup_mode, candidate, initial, signature


def run_normative_indicator_correlation_analysis(
    *, num_nodes: int = 30, replicates: int = 6,
    feasibility_budget: int = 500, seed: int = 42,
) -> NormativeCorrelationResult:
    """融合证据下的条件级探索性相关；分组和真结构样本分别复核。"""
    _validate_options(num_nodes, replicates, feasibility_budget, seed)
    policies = (FirstFitReconfiguration(), PrioritySwapReconfiguration())
    generated = {name: generate_architecture_network(name, num_nodes, seed=seed)
                 for name in ("concentrated", "dispersed", "cross_linked")}
    conditions: list[NormativeCondition] = []

    def add(label, mode, intensity, profile, scenarios):
        result = evaluate_policies_with_evidence(
            scenarios, policies, feasibility_budget=feasibility_budget)
        for report in result.reports:
            conditions.append(NormativeCondition(
                label, mode, intensity, report.policy_name, profile,
                report.p_unk, _normative_values(report)))

    for architecture, (network, initial) in generated.items():
        for intensity in (.10, .20, .30):
            for mode_index, mode in enumerate(("random", "hub", "area_jamming")):
                add(architecture, mode, intensity, "常数基线",
                    _scenarios(network, initial, mode, intensity, replicates,
                               seed + 1000 * mode_index))
    network, initial = generated["dispersed"]
    original = _scenarios(network, initial, "random", .20,
                          replicates, seed + 20000)
    add("dispersed", "random", .20, "紧时限",
        tuple(replace(item, max_reconfig_time=1.5) for item in original))
    add("dispersed", "random", .20, "参数化时延",
        tuple(replace(item, transition_delay_model=TransitionDelayModel(1, .1, .02))
              for item in original))
    active = {rid for item in initial for rid in item.resource_ids}
    richer = Network(network.nodes,
                     tuple(replace(r, capacity=r.capacity + 1)
                           if r.resource_id not in active else r for r in network.resources),
                     network.links, network.tasks)
    sparse_base, sparse_initial = generated["concentrated"]
    sparse_active = {rid for item in sparse_initial for rid in item.resource_ids}
    sparse = Network(sparse_base.nodes,
                     tuple(replace(r, available=False)
                           if r.resource_id not in sparse_active else r
                           for r in sparse_base.resources),
                     sparse_base.links, sparse_base.tasks)
    for label, candidate, assignments in (("capacity_tier", richer, initial),
                                          ("backup_sparse", sparse, sparse_initial)):
        add(label, "random", .20, "常数基线",
            _scenarios(candidate, assignments, "random", .20,
                       replicates, seed + 21000))
    reference = stage3_benchmark_scenarios()[2]
    # 参考小图保持原有高预算诊断语义；仍使用同一冻结证据引擎。
    reference_result = evaluate_policies_with_evidence(
        (reference,), policies, feasibility_budget=max(feasibility_budget, 100_000))
    for report in reference_result.reports:
        conditions.append(NormativeCondition(
            "reference_B3", "directed_link", 0, report.policy_name,
            "常数基线", report.p_unk, _normative_values(report)))
    matrix, counts, strong = _normative_matrix(conditions)
    architecture_groups = tuple(CorrelationGroup(
        name, len(group), _normative_matrix(group)[2])
        for name in generated
        if (group := tuple(item for item in conditions if item.architecture == name)))
    policy_groups = tuple(CorrelationGroup(
        type(policy).__name__, len(group), _normative_matrix(group)[2])
        for policy in policies
        if (group := tuple(item for item in conditions
                           if item.policy_name == type(policy).__name__)))
    structures = []
    signatures = []
    cross_counts = []
    for architecture, tier, backup_mode, candidate, assignments, signature in (
            _structural_networks(num_nodes, seed)):
        scenario = _scenarios(candidate, assignments, "random", .20,
                              replicates, seed + 31000)
        report = evaluate_policies_with_evidence(
            scenario, (FirstFitReconfiguration(),),
            feasibility_budget=feasibility_budget).reports[0]
        structures.append(NormativeCondition(
            architecture, "random", .20, report.policy_name,
            f"tier={tier},backup={backup_mode}", report.p_unk,
            _normative_values(report)))
        signatures.append(signature)
        cluster_by_node = {node.node_id: index // 10
                           for index, node in enumerate(candidate.nodes)}
        cross_counts.append(sum(cluster_by_node[link.source]
                                != cluster_by_node[link.target]
                                for link in candidate.links if link.enabled))
    codes = tuple(spec.code for spec in INDICATOR_SPECS)
    ranges = tuple(StructuralRange(code, min(values), max(values))
                   for code in ("A2", "A3", "A4", "A5")
                   if (values := [item.values[codes.index(code)] for item in structures
                                  if item.values[codes.index(code)] is not None]))
    core = tuple((left, right, *spearman_correlation(
        [item.values[codes.index(left)] for item in structures],
        [item.values[codes.index(right)] for item in structures]))
        for left, right in (("A3", "A5"), ("B1", "B3"), ("B1", "B5")))
    return NormativeCorrelationResult(
        "条件级探索性秩相关（存在共享结构与扰动，非独立网络样本）",
        tuple(conditions), matrix, counts, strong, architecture_groups,
        policy_groups, tuple(structures), tuple(signatures),
        tuple(cross_counts), ranges, core)


@dataclass(frozen=True)
class NormativeSensitivityEntry:
    factor: str
    control_type: str
    indicator_code: str
    low_value: float | None
    high_value: float | None
    delta: float | None
    unit: str
    response: str
    note: str


@dataclass(frozen=True)
class NormativeFactor:
    name: str
    control_type: str
    low_scenarios: tuple[Scenario, ...]
    high_scenarios: tuple[Scenario, ...]
    low_failed_nodes_mean: float
    high_failed_nodes_mean: float
    paired_regions: tuple[tuple[str, ...], ...] | None


@dataclass(frozen=True)
class NormativeSensitivityResult:
    factors: tuple[NormativeFactor, ...]
    entries: tuple[NormativeSensitivityEntry, ...]
    attribution_cases: tuple[AttributionCase, ...]


def run_normative_indicator_sensitivity_analysis(
    *, num_nodes: int = 30, replicates: int = 8,
    feasibility_budget: int = 500, seed: int = 42,
) -> NormativeSensitivityResult:
    """六组受控对照；所有 20 项均来自冻结共享证据口径。"""
    from .baselines import generate_paired_area_jamming_disturbances

    _validate_options(num_nodes, replicates, feasibility_budget, seed)
    concentrated, concentrated_initial = generate_architecture_network(
        "concentrated", num_nodes, seed=seed)
    dispersed, initial = generate_architecture_network(
        "dispersed", num_nodes, seed=seed)
    cross, cross_initial = generate_architecture_network(
        "cross_linked", num_nodes, seed=seed)
    baseline = _scenarios(dispersed, initial, "random", .10,
                          replicates, seed + 10000)
    disturbances = tuple(item.disturbance for item in baseline)
    active = {rid for item in initial for rid in item.resource_ids}
    richer = Network(dispersed.nodes,
                     tuple(replace(r, capacity=r.capacity + 1)
                           if r.resource_id not in active else r
                           for r in dispersed.resources),
                     dispersed.links, dispersed.tasks)
    capacity_high = _scenarios(richer, initial, "random", .10,
                               replicates, seed + 10000, disturbances=disturbances)
    concentrated_random = _scenarios(
        concentrated, concentrated_initial, "random", .10,
        replicates, seed + 10000, disturbances=disturbances)
    paired_area = generate_paired_area_jamming_disturbances(
        {"dispersed": (dispersed, initial),
         "cross_linked": (cross, cross_initial)},
        intensity=.20, replicates=replicates, seed=seed + 20000)
    area_low = _scenarios(dispersed, initial, "area_jamming", .20,
                          replicates, seed + 20000,
                          disturbances=paired_area.disturbances_by_architecture["dispersed"])
    area_high = _scenarios(cross, cross_initial, "area_jamming", .20,
                           replicates, seed + 20000,
                           disturbances=paired_area.disturbances_by_architecture["cross_linked"])
    # 高强度攻击在原失效节点集合上嵌套加点。
    target = max(1, round(num_nodes * .30))
    all_ids = {node.node_id for node in dispersed.nodes}
    high_disturbances = []
    for index, disturbance in enumerate(disturbances):
        failed = set(disturbance.failed_nodes)
        failed.update(Random(seed + 50000 + index).sample(
            sorted(all_ids - failed), max(0, target - len(failed))))
        high_disturbances.append(Disturbance(failed_nodes=tuple(sorted(failed))))
    intense = _scenarios(dispersed, initial, "random", .30,
                         replicates, seed + 10000,
                         disturbances=tuple(high_disturbances))
    deadline = tuple(replace(item, max_reconfig_time=1.5) for item in baseline)
    delay = tuple(replace(
        item, transition_delay_model=TransitionDelayModel(1.0, .10, .02))
        for item in baseline)
    definitions = (
        ("capacity_redundancy", "approx_single_factor", baseline, capacity_high, None),
        ("architecture_dispersion_contrast", "structural_contrast",
         concentrated_random, baseline, None),
        ("cross_link_topology_contrast", "structural_contrast",
         area_low, area_high, paired_area.jammed_nodes),
        ("attack_intensity", "condition_intensity", baseline, intense, None),
        ("deadline_only", "strict_single_factor", baseline, deadline, None),
        ("transition_delay_only", "strict_single_factor", baseline, delay, None),
    )
    factors = []
    entries = []
    cache = {}

    def report_for(scenarios):
        if scenarios not in cache:
            cache[scenarios] = evaluate_policies_with_evidence(
                scenarios, (FirstFitReconfiguration(),),
                feasibility_budget=feasibility_budget).reports[0]
        return cache[scenarios]

    for name, control, low_scenarios, high_scenarios, regions in definitions:
        low = report_for(low_scenarios)
        high = report_for(high_scenarios)
        factors.append(NormativeFactor(
            name, control, low_scenarios, high_scenarios,
            sum(len(item.disturbance.failed_nodes) for item in low_scenarios)
            / len(low_scenarios),
            sum(len(item.disturbance.failed_nodes) for item in high_scenarios)
            / len(high_scenarios), regions))
        low_values, high_values = _normative_values(low), _normative_values(high)
        for spec, left, right in zip(INDICATOR_SPECS, low_values, high_values):
            delta = right - left if left is not None and right is not None else None
            response = ("N/A" if delta is None else
                        "unchanged" if abs(delta) <= 1e-12 else "changed")
            unit = "s" if spec.code == "C4" else "ms" if spec.code == "D5" else "ratio"
            note = ("墙钟计时含系统波动，单次差值不代表确定性结构敏感性"
                    if spec.code == "D5" else
                    "构型布局同时改变，非严格单因素" if name == "architecture_dispersion_contrast"
                    else "")
            entries.append(NormativeSensitivityEntry(
                name, control, spec.code, left, right, delta,
                unit, response, note))
    # 同一空间节点区域在分散和跨链构型施加；原有边集决定不同失效边。
    concentrated_hub = _scenarios(concentrated, concentrated_initial,
                                  "hub", .20, replicates, seed + 60000)
    dispersed_hub = _scenarios(dispersed, initial, "hub", .20,
                               replicates, seed + 60000)
    ch, dh = report_for(concentrated_hub), report_for(dispersed_hub)
    cr, dr = report_for(concentrated_random), report_for(baseline)
    cases = (AttributionCase(
        "结构集中短板的威胁模式条件性",
        "concentrated/dispersed × random 0.10/hub 0.20",
        {"concentrated_random_C1": cr.base_report.mean_r_rec,
         "dispersed_random_C1": dr.base_report.mean_r_rec,
         "concentrated_hub_C1": ch.base_report.mean_r_rec,
         "dispersed_hub_C1": dh.base_report.mean_r_rec,
         "concentrated_random_B1": cr.base_report.p_act,
         "dispersed_random_B1": dr.base_report.p_act,
         "concentrated_hub_B1": ch.base_report.p_act,
         "dispersed_hub_B1": dh.base_report.p_act},
        "按攻击模式分别解读集中/分散差异；hub 同种子不等于相同受损节点。"),)
    return NormativeSensitivityResult(tuple(factors), tuple(entries), cases)
