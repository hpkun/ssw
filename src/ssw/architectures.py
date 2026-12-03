"""严格同预算的三种参数化体系构型与单波/多波对照实验。"""

from collections import Counter
from dataclasses import dataclass
from random import Random
from typing import Iterable

from .experiments import (_fraction, _policies, _summary,
                          generate_attack_disturbance)
from .feasibility import FeasibilityStatus
from .indicators import (_capacity_redundancy, _evaluate_indicators_impl,
                         _evaluate_multi_wave_with_prepared,
                         _local_resource_replacement_coverage,
                         _node_dispersion, _prepare_multi_wave_scenario,
                         _prepare_shared_scenarios, _task_link_bypass_coverage)
from .models import (Assignment, Disturbance, DisturbanceWave, Link, Network,
                     Resource, Task)
from .policies import ReconfigurationPolicy
from .scaling import generate_heterogeneous_network
from .scenarios import MultiWaveScenario, Scenario
from .validation import validate_configuration


ARCHITECTURES = ("concentrated", "dispersed", "cross_linked")
_SINGLE_NAMES = ("r_rec", "delta_r", "affected_recovery", "p_act", "p_eff",
                 "binding_churn", "healthy_preservation", "post_max_utilization",
                 "post_capacity_margin", "policy_compute_ms")
_MULTI_NAMES = ("r_rec", "delta_r", "final_quality", "min_quality",
                "cancelled_plan_count", "reconfig_persistence_ratio",
                "persistence_sample_count")


# 每簇 30 资源；集中型 0/1/2 节点各承载单功能高容量载荷。
_CONCENTRATED = (
    (("S", 3), ("S", 2), ("S", 2)),
    (("D", 4), ("D", 4), ("D", 3)),
    (("A", 3), ("A", 2), ("A", 2)),
    (("S", 1), ("D", 2), ("A", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
    (("S", 1), ("D", 2), ("A", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
)

# 2~4 资源/节点，功能组成至少六种；任一节点任一功能容量至多 3。
_DISPERSED = (
    (("S", 1), ("S", 1), ("D", 3)),
    (("D", 1), ("D", 2), ("A", 1)),
    (("A", 1), ("A", 1), ("S", 2)),
    (("S", 2), ("D", 3), ("A", 2)),
    (("S", 1), ("S", 1)),
    (("D", 1), ("D", 2), ("A", 1), ("A", 1)),
    (("A", 2), ("S", 2), ("D", 2)),
    (("S", 2), ("D", 2), ("A", 2)),
    (("S", 1), ("D", 2), ("A", 2)),
    (("S", 1), ("D", 2), ("A", 1)),
)


def generate_architecture_network(
    architecture: str, num_nodes: int = 100, *, seed: int = 42,
    tasks_per_cluster: int = 2,
) -> tuple[Network, tuple[Assignment, ...]]:
    """严格以十节点为一簇；num_nodes 必须是 >=20 的 10 的倍数。"""
    if architecture not in ARCHITECTURES:
        raise ValueError("architecture must be concentrated, dispersed or cross_linked")
    if type(num_nodes) is not int or num_nodes < 20 or num_nodes % 10:
        raise ValueError("num_nodes must be an integer >=20 and a multiple of 10")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(tasks_per_cluster) is not int or tasks_per_cluster not in (1, 2):
        raise ValueError("tasks_per_cluster must be 1 or 2 (default equal-budget design uses 2)")
    nodes = generate_heterogeneous_network(num_nodes, seed=seed)[0].nodes
    clusters_count = num_nodes // 10
    template = _CONCENTRATED if architecture == "concentrated" else _DISPERSED
    resources: list[Resource] = []
    resources_by_node: dict[str, dict[str, list[Resource]]] = {}
    for index, node in enumerate(nodes):
        by_kind = {kind: [] for kind in ("S", "D", "A")}
        resources_by_node[node.node_id] = by_kind
        for kind, capacity in template[index % 10]:
            resource = Resource(f"R{len(resources) + 1:05d}", node.node_id,
                                kind, capacity)
            resources.append(resource)
            by_kind[kind].append(resource)
    links: set[tuple[str, str]] = set()
    for cluster_index in range(clusters_count):
        base = 10 * cluster_index
        cluster = nodes[base:base + 10]
        for local, source in enumerate(cluster):
            for step in (1, 2, 3, 4):
                if architecture == "cross_linked" and step == 4 and local < 6:
                    continue
                links.add((source.node_id, cluster[(local + step) % 10].node_id))
        next_base = 10 * ((cluster_index + 1) % clusters_count)
        links.add((cluster[9].node_id, nodes[next_base].node_id))
        links.add((cluster[5].node_id, nodes[next_base + 3].node_id))
        if architecture == "cross_linked":
            for local in range(6):
                target_cluster = (cluster_index + 1 + local % (clusters_count - 1)) % clusters_count
                links.add((cluster[local].node_id,
                           nodes[10 * target_cluster + (local + 2) % 10].node_id))
    tasks: list[Task] = []
    initial: list[Assignment] = []
    for cluster_index in range(clusters_count):
        base = 10 * cluster_index
        for local_task in range(tasks_per_cluster):
            task = Task(f"T{len(tasks) + 1:04d}", demand=2 if local_task == 0 else 1,
                        weight=float(1 + len(tasks) % 3))
            if architecture == "concentrated":
                local_nodes = (0, 1, 2) if local_task == 0 else (4, 5, 6)
            else:
                local_nodes = (3, 5, 6) if local_task == 0 else (0, 1, 2)
            chosen = [next(resource for resource in resources_by_node[nodes[base + local].node_id][kind]
                           if resource.capacity >= task.demand)
                      for local, kind in zip(local_nodes, ("S", "D", "A"))]
            tasks.append(task)
            initial.append(Assignment(task.task_id, *(resource.resource_id for resource in chosen)))
    network = Network(nodes, tuple(resources), tuple(Link(*edge) for edge in sorted(links)),
                      tuple(tasks))
    initial_assignments = tuple(initial)
    if not validate_configuration(network, initial_assignments).valid:
        raise AssertionError("generated initial configuration must be valid")
    counts = Counter(resource.function_type for resource in resources)
    capacities = Counter()
    for resource in resources:
        capacities[resource.function_type] += resource.capacity
    assert (len(resources), len(links), counts, capacities) == (
        30 * clusters_count, 42 * clusters_count,
        Counter({"S": 10 * clusters_count, "D": 10 * clusters_count,
                 "A": 10 * clusters_count}),
        Counter({"S": 14 * clusters_count, "D": 20 * clusters_count,
                 "A": 14 * clusters_count}))
    return network, initial_assignments


def verify_equal_budget(networks: dict[str, Network]) -> dict[str, object]:
    """硬校验节点 ID/坐标、总资源、S/D/A 容量、启用边数与任务集合。"""
    if not networks:
        raise ValueError("networks must not be empty")
    summaries = {}
    reference_nodes = None
    reference_tasks = None
    reference_budget = None
    for name, network in networks.items():
        nodes = tuple((node.node_id, node.position) for node in network.nodes)
        capacities = {kind: sum(resource.capacity for resource in network.resources
                                if resource.function_type == kind)
                      for kind in ("S", "D", "A")}
        summary = {"nodes": len(network.nodes), "resources": len(network.resources),
                   "capacity_S": capacities["S"], "capacity_D": capacities["D"],
                   "capacity_A": capacities["A"],
                   "enabled_links": sum(link.enabled for link in network.links),
                   "tasks": len(network.tasks)}
        budget = tuple(summary.values())
        if reference_budget is not None and (budget != reference_budget
                                             or nodes != reference_nodes
                                             or network.tasks != reference_tasks):
            raise AssertionError("architecture budgets, node positions or tasks differ")
        reference_budget, reference_nodes, reference_tasks = budget, nodes, network.tasks
        summaries[name] = summary
    return summaries


@dataclass(frozen=True)
class ArchitectureStructuralMetrics:
    architecture: str
    capacity_redundancy: float
    node_dispersion: float
    local_resource_replacement_coverage: float
    task_link_bypass_coverage: float | None


@dataclass(frozen=True)
class ArchitectureSingleWaveStats:
    architecture: str
    attack_mode: str
    policy_name: str
    replicates: int
    feasibility_budget: int
    feasible_count: int
    infeasible_count: int
    unknown_count: int
    r_rec_mean: float | None
    r_rec_std: float | None
    delta_r_mean: float | None
    delta_r_std: float | None
    affected_recovery_mean: float | None
    affected_recovery_std: float | None
    p_act_mean: float | None
    p_act_std: float | None
    p_eff_mean: float | None
    p_eff_std: float | None
    binding_churn_mean: float | None
    binding_churn_std: float | None
    healthy_preservation_mean: float | None
    healthy_preservation_std: float | None
    post_max_utilization_mean: float | None
    post_max_utilization_std: float | None
    post_capacity_margin_mean: float | None
    post_capacity_margin_std: float | None
    policy_compute_ms_mean: float | None
    policy_compute_ms_std: float | None


@dataclass(frozen=True)
class ArchitectureMultiWaveStats:
    architecture: str
    policy_name: str
    replicates: int
    r_rec_mean: float | None
    r_rec_std: float | None
    delta_r_mean: float | None
    delta_r_std: float | None
    final_quality_mean: float | None
    final_quality_std: float | None
    min_quality_mean: float | None
    min_quality_std: float | None
    cancelled_plan_count_mean: float | None
    cancelled_plan_count_std: float | None
    reconfig_persistence_ratio_mean: float | None
    reconfig_persistence_ratio_std: float | None
    persistence_sample_count_mean: float | None
    persistence_sample_count_std: float | None
    persistence_sample_count_total: int


@dataclass(frozen=True)
class ArchitectureComparisonResult:
    num_nodes: int
    architectures: tuple[str, ...]
    attack_modes: tuple[str, ...]
    intensity: float
    replicates: int
    multi_wave_replicates: int
    wave_intensity: float
    policy_names: tuple[str, ...]
    feasibility_budget: int
    seed: int
    budget_check: dict[str, object]
    structural: tuple[ArchitectureStructuralMetrics, ...]
    single_wave: tuple[ArchitectureSingleWaveStats, ...]
    multi_wave: tuple[ArchitectureMultiWaveStats, ...]


def run_architecture_comparison_experiment(
    *, num_nodes: int = 100,
    architectures: tuple[str, ...] = ARCHITECTURES,
    attack_modes: tuple[str, ...] = ("random", "hub", "function_D", "area_jamming"),
    intensity: float = 0.20, replicates: int = 15,
    multi_wave_replicates: int = 10, wave_intensity: float = 0.08,
    policies: Iterable[ReconfigurationPolicy] | None = None,
    horizon: float = 10.0, multi_wave_horizon: float = 12.0,
    max_reconfig_time: float = 3.0, feasibility_budget: int = 0,
    seed: int = 42,
) -> ArchitectureComparisonResult:
    """同预算构型在相同攻击计划与三波时间表下公平对照。"""
    from .experiments import ATTACK_MODES, _nonnegative

    architectures, attack_modes = tuple(architectures), tuple(attack_modes)
    if not architectures or len(set(architectures)) != len(architectures):
        raise ValueError("architectures must be nonempty and unique")
    if not attack_modes or any(mode not in ATTACK_MODES for mode in attack_modes):
        raise ValueError("attack_modes must be supported")
    for value, label in ((intensity, "intensity"), (wave_intensity, "wave_intensity")):
        _fraction(value, label)
    for value, label in ((horizon, "horizon"), (multi_wave_horizon, "multi_wave_horizon")):
        _nonnegative(value, label, positive=True)
    _nonnegative(max_reconfig_time, "max_reconfig_time")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if type(multi_wave_replicates) is not int or multi_wave_replicates < 1:
        raise ValueError("multi_wave_replicates must be a positive integer")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be a nonnegative integer")
    if multi_wave_horizon < 8.0:
        raise ValueError("multi_wave_horizon must include W3@8.0s")
    selected = _policies(policies)
    generated = {name: generate_architecture_network(name, num_nodes, seed=seed)
                 for name in architectures}
    budget = verify_equal_budget({name: pair[0] for name, pair in generated.items()})
    structural = []
    single = []
    multi = []
    multi_values: dict[tuple[str, str], list] = {}
    for architecture, (network, initial) in generated.items():
        structural.append(ArchitectureStructuralMetrics(
            architecture, _capacity_redundancy(network), _node_dispersion(network),
            _local_resource_replacement_coverage(network, initial),
            _task_link_bypass_coverage(network, initial)))
        for mode_index, mode in enumerate(attack_modes):
            scenarios = tuple(Scenario(
                network, initial,
                disturbance=generate_attack_disturbance(
                    network, initial, mode, intensity,
                    Random(seed + 100_000 * mode_index + replicate)),
                horizon=horizon, max_reconfig_time=max_reconfig_time,
                name=f"{architecture}_{mode}_{replicate + 1}")
                for replicate in range(replicates))
            shared = _prepare_shared_scenarios(scenarios, feasibility_budget)
            for policy in selected:
                report = _evaluate_indicators_impl(scenarios, policy,
                                                   feasibility_budget, shared)
                values = ({"r_rec": row.r_rec, "delta_r": row.delta_r,
                           "affected_recovery": row.affected_recovery,
                           "p_act": float(row.actual_success),
                           "p_eff": float(row.effective_recovery),
                           "binding_churn": row.binding_churn,
                           "healthy_preservation": row.healthy_preservation,
                           "post_max_utilization": row.post_max_utilization,
                           "post_capacity_margin": row.post_capacity_margin,
                           "policy_compute_ms": row.policy_compute_ms}
                          for row in report.scenarios)
                single.append(ArchitectureSingleWaveStats(
                    architecture, mode, type(policy).__name__, replicates,
                    feasibility_budget, report.feasible_count,
                    report.infeasible_count, report.unknown_count,
                    **_summary(values, _SINGLE_NAMES)))
        for replicate in range(multi_wave_replicates):
            attacks = tuple(generate_attack_disturbance(
                network, initial, mode, wave_intensity,
                Random(seed + 300_000 + 10_000 * replicate + wave_index))
                for wave_index, mode in enumerate(("random", "hub", "area_jamming")))
            waves = tuple(DisturbanceWave(time, disturbance)
                          for time, disturbance in zip((0.0, 4.0, 8.0), attacks))
            scenario = MultiWaveScenario(
                network, initial, waves, horizon=multi_wave_horizon,
                max_reconfig_time=max_reconfig_time,
                name=f"{architecture}_multi_{replicate + 1}")
            prepared = _prepare_multi_wave_scenario(scenario, feasibility_budget)
            for policy in selected:
                metric = _evaluate_multi_wave_with_prepared(scenario, policy, prepared)
                # 同一策略的各重复汇总放在外层字典，避免重复基线仿真。
                multi_values.setdefault((architecture, type(policy).__name__), []).append(metric)
    for (architecture, policy_name), values in multi_values.items():
        rows = ({name: getattr(metric, name) for name in _MULTI_NAMES}
                for metric in values)
        multi.append(ArchitectureMultiWaveStats(
            architecture, policy_name, multi_wave_replicates,
            **_summary(rows, _MULTI_NAMES),
            persistence_sample_count_total=sum(metric.persistence_sample_count
                                               for metric in values)))
    return ArchitectureComparisonResult(
        num_nodes, architectures, attack_modes, intensity, replicates,
        multi_wave_replicates, wave_intensity,
        tuple(type(policy).__name__ for policy in selected), feasibility_budget,
        seed, budget, tuple(structural), tuple(single), tuple(multi))
