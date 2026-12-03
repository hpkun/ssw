"""参数化异构网络与小预算规模摸底；全部评估留在内存。"""

import tracemalloc
from dataclasses import dataclass, replace
from math import ceil, cos, isfinite, pi, sin, sqrt
from random import Random
from statistics import fmean
from time import perf_counter
from typing import Iterable

from .feasibility import find_feasible_configuration
from .indicators import (_SharedScenario, _TimedPolicy, _evaluate_indicators_impl,
                         IndicatorReport)
from .models import Assignment, Disturbance, Link, Network, Node, Resource, Task
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, ReconfigurationPolicy)
from .scenarios import Scenario
from .simulation import run_simulation
from .validation import validate_configuration


# 十节点簇的组成：感知/决策/执行主导与综合节点交错；资源数为 2/3/4。
_TEMPLATES: tuple[tuple[tuple[str, int], ...], ...] = (
    (("S", 2), ("S", 1)),
    (("D", 2), ("D", 3), ("S", 1)),
    (("A", 2), ("A", 1), ("D", 2), ("S", 1)),
    (("S", 1), ("D", 2), ("A", 1)),
    (("S", 1), ("S", 1)),
    (("S", 1), ("D", 2), ("A", 1), ("D", 3)),
    (("A", 1), ("A", 1), ("D", 2)),
    (("S", 1), ("D", 2), ("A", 1)),
    (("D", 2), ("D", 3), ("A", 1)),
    (("S", 1), ("D", 2), ("A", 1)),
)


def generate_heterogeneous_network(
    num_nodes: int, *, seed: int = 42, avg_resources_per_node: int = 3,
    tasks_per_cluster: int = 2,
) -> tuple[Network, tuple[Assignment, ...]]:
    """约十节点一簇，固定局部密度；默认 500 节点恰有 1500 资源。"""
    if type(num_nodes) is not int or num_nodes < 10:
        raise ValueError("num_nodes must be an integer >= 10")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(avg_resources_per_node) is not int or avg_resources_per_node < 3:
        raise ValueError("avg_resources_per_node must be an integer >= 3")
    if type(tasks_per_cluster) is not int or tasks_per_cluster < 1:
        raise ValueError("tasks_per_cluster must be a positive integer")
    rng = Random(seed)
    clusters_count = max(2, num_nodes // 10)
    quotient, remainder = divmod(num_nodes, clusters_count)
    clusters: list[tuple[str, ...]] = []
    node_index = 1
    for cluster_index in range(clusters_count):
        size = quotient + (cluster_index < remainder)
        clusters.append(tuple(f"N{index:04d}" for index in range(node_index, node_index + size)))
        node_index += size
    # 簇心置于二维网格；簇内坐标由同一种子固定生成，与原连接拓扑独立。
    grid_width = ceil(sqrt(clusters_count))
    nodes = tuple(
        Node(node_id, position=(25.0 * (cluster_index % grid_width) + radius * cos(angle),
                                25.0 * (cluster_index // grid_width) + radius * sin(angle)))
        for cluster_index, cluster in enumerate(clusters)
        for node_id in cluster
        for radius, angle in ((rng.uniform(2.0, 7.0), rng.uniform(0.0, 2.0 * pi)),)
    )
    resource_specs = {node_id: list(_TEMPLATES[position])
                      for cluster in clusters for position, node_id in enumerate(cluster)}
    target_count = avg_resources_per_node * num_nodes
    extras = target_count - sum(len(specs) for specs in resource_specs.values())
    all_node_ids = tuple(node.node_id for node in nodes)
    for index in range(extras):
        node_id = all_node_ids[index % num_nodes]
        kind = ("S", "D", "A")[index % 3]
        resource_specs[node_id].append((kind, 2 if kind == "D" else 1))
    resources = []
    node_resources: dict[str, dict[str, list[Resource]]] = {
        node_id: {kind: [] for kind in ("S", "D", "A")} for node_id in all_node_ids}
    for node_id in all_node_ids:
        for kind, capacity in resource_specs[node_id]:
            resource = Resource(f"R{len(resources) + 1:05d}", node_id, kind, capacity)
            resources.append(resource)
            node_resources[node_id][kind].append(resource)

    link_pairs: set[tuple[str, str]] = set()
    for cluster in clusters:
        size = len(cluster)
        # 局部有向功能流：后续四节点涵盖 S→D、D→A 主链与替代路径。
        for position, source in enumerate(cluster):
            for step in range(1, min(5, size)):
                link_pairs.add((source, cluster[(position + step) % size]))
    for index, cluster in enumerate(clusters):
        next_cluster = clusters[(index + 1) % clusters_count]
        link_pairs.add((cluster[-1], next_cluster[0]))
        if clusters_count > 2:
            distant = rng.choice(tuple(j for j in range(clusters_count)
                                       if j not in {index, (index + 1) % clusters_count}))
            link_pairs.add((cluster[len(cluster) // 2], clusters[distant][0]))
        else:
            link_pairs.add((cluster[len(cluster) // 2],
                            next_cluster[rng.randrange(len(next_cluster))]))
    links = tuple(Link(source, target) for source, target in sorted(link_pairs))

    tasks = []
    assignments = []
    used: dict[str, int] = {}

    def first_resource(node_id: str, kind: str, demand: int) -> Resource:
        return next(r for r in node_resources[node_id][kind]
                    if used.get(r.resource_id, 0) + demand <= r.capacity)

    for cluster in clusters:
        for local_index in range(tasks_per_cluster):
            demand = 2 if local_index == 0 else 1
            task = Task(f"T{len(tasks) + 1:04d}", demand=demand,
                        weight=float(1 + len(tasks) % 3))
            if local_index == 0:
                selected = (first_resource(cluster[0], "S", demand),
                            first_resource(cluster[1], "D", demand),
                            first_resource(cluster[2], "A", demand))
            elif local_index == 1 and len(cluster) >= 7:
                selected = (first_resource(cluster[4], "S", demand),
                            first_resource(cluster[5], "D", demand),
                            first_resource(cluster[6], "A", demand))
            elif local_index == 1:
                selected = tuple(first_resource(cluster[3], kind, demand)
                                 for kind in ("S", "D", "A"))
            else:
                # 非默认任务密度在局部簇内按固定节点顺序寻找剩余合法容量。
                selected = None
                for s_node in cluster:
                    for s in node_resources[s_node]["S"]:
                        if used.get(s.resource_id, 0) + demand > s.capacity:
                            continue
                        for d_node in cluster:
                            if d_node != s_node and (s_node, d_node) not in link_pairs:
                                continue
                            for d in node_resources[d_node]["D"]:
                                if used.get(d.resource_id, 0) + demand > d.capacity:
                                    continue
                                for a_node in cluster:
                                    if a_node != d_node and (d_node, a_node) not in link_pairs:
                                        continue
                                    for a in node_resources[a_node]["A"]:
                                        if used.get(a.resource_id, 0) + demand <= a.capacity:
                                            selected = (s, d, a)
                                            break
                                    if selected is not None:
                                        break
                                if selected is not None:
                                    break
                            if selected is not None:
                                break
                        if selected is not None:
                            break
                    if selected is not None:
                        break
                if selected is None:
                    raise ValueError("tasks_per_cluster exceeds local resource capacity")
            assignment = Assignment(task.task_id, *(r.resource_id for r in selected))
            tasks.append(task)
            assignments.append(assignment)
            for resource in selected:
                used[resource.resource_id] = used.get(resource.resource_id, 0) + demand
    network = Network(nodes, tuple(resources), links, tuple(tasks))
    initial = tuple(assignments)
    if not validate_configuration(network, initial).valid:
        raise AssertionError("generated initial configuration is invalid")
    return network, initial


def generate_scale_scenarios(
    num_nodes: int, *, replicates: int = 10, disturbance_ratio: float = 0.10,
    seed: int = 42, horizon: float = 10.0, max_reconfig_time: float = 3.0,
) -> tuple[Scenario, ...]:
    """对同一初始网络独立抽取资源、节点和有向链路损毁。"""
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if (isinstance(disturbance_ratio, bool) or not isinstance(disturbance_ratio, (int, float))
            or not isfinite(disturbance_ratio) or not 0 < disturbance_ratio <= 1):
        raise ValueError("disturbance_ratio must be in (0, 1]")
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, float))
            or not isfinite(horizon) or horizon <= 0):
        raise ValueError("horizon must be finite and positive")
    if (isinstance(max_reconfig_time, bool) or not isinstance(max_reconfig_time, (int, float))
            or not isfinite(max_reconfig_time) or max_reconfig_time < 0):
        raise ValueError("max_reconfig_time must be finite and nonnegative")
    network, initial = generate_heterogeneous_network(num_nodes, seed=seed)
    by_id = {r.resource_id: r for r in network.resources}
    active_resources = tuple(sorted({rid for assignment in initial
                                     for rid in assignment.resource_ids}))
    active_nodes = tuple(sorted({by_id[rid].node_id for rid in active_resources}))
    active_links = tuple(sorted({(by_id[left].node_id, by_id[right].node_id)
                                 for assignment in initial
                                 for left, right in ((assignment.s, assignment.d),
                                                     (assignment.d, assignment.a))
                                 if by_id[left].node_id != by_id[right].node_id}))
    rng = Random(seed + 1000)
    scenarios = []
    for index in range(replicates):
        kind = ("resource", "node", "link")[index % 3]
        pool = {"resource": active_resources, "node": active_nodes,
                "link": active_links}[kind]
        count = min(len(pool), max(1, round(len(pool) * disturbance_ratio)))
        chosen = tuple(rng.sample(pool, count))
        disturbance = (Disturbance(failed_resources=chosen) if kind == "resource" else
                       Disturbance(failed_nodes=chosen) if kind == "node" else
                       Disturbance(failed_links=chosen))
        disturbed = network.apply_disturbance(disturbance)
        if validate_configuration(disturbed, initial).valid:
            disturbance = Disturbance(failed_resources=(rng.choice(active_resources),))
        scenarios.append(Scenario(
            network, initial, disturbance=disturbance, horizon=horizon,
            max_reconfig_time=max_reconfig_time,
            name=f"N{num_nodes}_r{index + 1:02d}_{kind}"))
    return tuple(scenarios)


@dataclass(frozen=True)
class ScalePolicyMetrics:
    num_nodes: int
    num_resources: int
    num_links: int
    num_tasks: int
    replicates: int
    policy_name: str
    feasibility_budget: int
    p_pot_low: float
    p_pot_upper: float
    p_unk: float
    capacity_redundancy: float
    node_dispersion: float
    local_resource_replacement_coverage: float
    task_link_bypass_coverage: float | None
    p_act: float
    p_eff: float
    mean_affected_recovery: float
    mean_r_rec: float
    mean_delta_r: float
    mean_binding_churn: float | None
    mean_healthy_preservation: float | None
    mean_post_max_utilization: float | None
    mean_post_capacity_margin: float | None
    mean_policy_compute_ms: float | None
    max_policy_compute_ms: float | None
    mean_feasibility_ms: float
    batch_elapsed_s: float
    peak_memory_mb: float


@dataclass(frozen=True)
class ScaleBenchmarkResult:
    scales: tuple[int, ...]
    policy_names: tuple[str, ...]
    replicates: int
    disturbance_ratio: float
    feasibility_budget: int
    seed: int
    metrics: tuple[ScalePolicyMetrics, ...]


def _shared_scale_cases(
    scenarios: tuple[Scenario, ...], budget: int,
) -> tuple[tuple[_SharedScenario, ...], float]:
    shared = []
    durations = []
    for scenario in scenarios:
        disturbed = scenario.network.apply_disturbance(scenario.disturbance)
        start = perf_counter()
        feasible = find_feasible_configuration(disturbed, scenario.initial_assignments, budget)
        durations.append((perf_counter() - start) * 1000.0)
        timed_no = _TimedPolicy(NoReconfiguration())
        baseline = run_simulation(
            scenario.network, scenario.initial_assignments, scenario.disturbance,
            timed_no, disturbance_time=scenario.disturbance_time,
            horizon=scenario.horizon, decision_delay=scenario.decision_delay,
            transition_delay=scenario.transition_delay,
            max_reconfig_time=scenario.max_reconfig_time)
        shared.append(_SharedScenario(
            disturbed, feasible, baseline,
            fmean(timed_no.elapsed_ms) if timed_no.elapsed_ms else None))
    return tuple(shared), fmean(durations)


def _scale_row(
    network: Network, report: IndicatorReport, budget: int,
    mean_feasibility_ms: float, batch_elapsed_s: float,
) -> ScalePolicyMetrics:
    timings = [record.policy_compute_ms for record in report.scenarios
               if record.policy_compute_ms is not None]
    return ScalePolicyMetrics(
        len(network.nodes), len(network.resources), len(network.links),
        len(network.tasks), report.total_scenarios, report.policy_name, budget,
        report.p_pot_low, report.p_pot_upper, report.p_unk,
        report.capacity_redundancy, report.node_dispersion,
        report.local_resource_replacement_coverage,
        report.task_link_bypass_coverage, report.p_act, report.p_eff,
        report.mean_affected_recovery, report.mean_r_rec, report.mean_delta_r,
        report.mean_binding_churn, report.mean_healthy_preservation,
        report.mean_post_max_utilization, report.mean_post_capacity_margin,
        report.mean_policy_compute_ms, max(timings) if timings else None,
        mean_feasibility_ms, batch_elapsed_s, 0.0)


def run_scale_benchmark(
    scales: Iterable[int] = (20, 50, 100, 250, 500),
    policies: Iterable[ReconfigurationPolicy] | None = None, *,
    replicates: int = 10, disturbance_ratio: float = 0.10,
    feasibility_budget: int = 2_000, seed: int = 42,
) -> ScaleBenchmarkResult:
    """各规模复用客观搜索与无重构对照，并记录实际耗时和峰值内存。"""
    scales = tuple(scales)
    if not scales or any(type(size) is not int or size < 10 for size in scales):
        raise ValueError("scales must contain node counts >= 10")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be a nonnegative integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    policies = tuple(policies if policies is not None else
                     (NoReconfiguration(), FirstFitReconfiguration(),
                      PrioritySwapReconfiguration()))
    names = tuple(type(policy).__name__ for policy in policies)
    if not policies or len(set(names)) != len(names):
        raise ValueError("policies must have unique types")
    rows: list[ScalePolicyMetrics] = []
    for size in scales:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        start_current, _ = tracemalloc.get_traced_memory()
        try:
            scenarios = generate_scale_scenarios(
                size, replicates=replicates, disturbance_ratio=disturbance_ratio,
                seed=seed)
            network = scenarios[0].network
            shared, feasibility_ms = _shared_scale_cases(scenarios, feasibility_budget)
            scale_rows = []
            for policy in policies:
                start = perf_counter()
                report = _evaluate_indicators_impl(scenarios, policy,
                                                   feasibility_budget, shared)
                elapsed = perf_counter() - start
                scale_rows.append(_scale_row(network, report, feasibility_budget,
                                             feasibility_ms, elapsed))
            _, peak = tracemalloc.get_traced_memory()
            memory_mb = max(0.0, peak - start_current) / (1024 * 1024)
            rows.extend(replace(row, peak_memory_mb=memory_mb) for row in scale_rows)
        finally:
            if not was_tracing:
                tracemalloc.stop()
    return ScaleBenchmarkResult(
        scales, names, replicates, disturbance_ratio, feasibility_budget, seed,
        tuple(rows))
