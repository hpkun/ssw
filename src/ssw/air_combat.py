"""参数化空中作战空间网络与固定半径通信断联场景层。

物理边仅表示发送端半径内的直接单跳、非对称协作；不假设多跳中继。
因此前沿无人机不会因 AEW_C2 可发往前沿就自动获得反向直连。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import hypot, isfinite
from numbers import Real
from random import Random
from statistics import fmean
from types import MappingProxyType
from typing import Iterable, Mapping

from .baselines import directed_reachability_ratio, lcc_ratio
from .indicators import (_capacity_redundancy, _local_resource_replacement_coverage,
                         _node_dispersion, _task_link_bypass_coverage,
                         evaluate_policies_with_evidence)
from .models import Assignment, Disturbance, Link, Network, Node, Resource, Task, node_distance
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, ReconfigurationPolicy)
from .scenarios import Scenario
from .topology import build_available_topology
from .validation import validate_configuration


@dataclass(frozen=True)
class PlatformRoleSpec:
    """只限制可承载的功能类型，不代表真实装备载荷上限。"""

    role: str
    x_min: float
    x_max: float
    comm_radius_km: float
    allowed_functions: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_functions", frozenset(self.allowed_functions))


ROLE_SPECS: Mapping[str, PlatformRoleSpec] = MappingProxyType({
    spec.role: spec for spec in (
        PlatformRoleSpec("AEW_C2", 15, 45, 185.0, frozenset({"S", "D"})),
        PlatformRoleSpec("MANNED_MULTI", 85, 120, 115.0,
                         frozenset({"S", "D", "A"})),
        PlatformRoleSpec("UAV_SENSOR", 145, 185, 80.0, frozenset({"S"})),
        PlatformRoleSpec("UAV_EDGE_C2", 135, 160, 80.0, frozenset({"D"})),
        PlatformRoleSpec("UAV_STRIKE", 145, 185, 80.0, frozenset({"A"})),
    )
})

_SLOTS: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    ("AEW_C2", (("D", 3), ("D", 2), ("S", 2), ("S", 1))),
    ("MANNED_MULTI", (("S", 2), ("D", 2), ("A", 2), ("D", 1))),
    ("MANNED_MULTI", (("S", 2), ("D", 2), ("A", 1))),
    ("MANNED_MULTI", (("S", 1), ("D", 2), ("A", 2))),
    ("UAV_SENSOR", (("S", 2), ("S", 1), ("S", 1))),
    ("UAV_SENSOR", (("S", 1), ("S", 1))),
    ("UAV_EDGE_C2", (("D", 2), ("D", 2), ("D", 1))),
    ("UAV_EDGE_C2", (("D", 2), ("D", 1))),
    ("UAV_STRIKE", (("A", 2), ("A", 1), ("A", 1))),
    ("UAV_STRIKE", (("A", 2), ("A", 1), ("A", 1))),
)


@dataclass(frozen=True)
class AirCombatStructureStats:
    num_nodes: int
    num_resources: int
    physical_edge_count: int
    active_edge_count: int
    mean_out_degree: float
    mean_in_degree: float
    cross_group_link_ratio: float
    link_length_min_km: float
    link_length_mean_km: float
    link_length_max_km: float
    capacity_by_function: Mapping[str, int]
    cap_ge2_count_by_function: Mapping[str, int]
    initial_demand_by_function: Mapping[str, int]
    role_capacity_summary: Mapping[str, Mapping[str, int]]


@dataclass(frozen=True)
class AirCombatNetworkBundle:
    network: Network
    initial_assignments: tuple[Assignment, ...]
    node_roles: Mapping[str, str]
    node_groups: Mapping[str, int]
    role_specs: Mapping[str, PlatformRoleSpec]
    comm_radius_scale: float
    edges_per_node: int
    physical_neighbors: Mapping[str, tuple[str, ...]]
    physical_edge_count: int
    mandatory_links: tuple[tuple[str, str], ...]
    stats: AirCombatStructureStats = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_assignments", tuple(self.initial_assignments))
        for name in ("node_roles", "node_groups", "role_specs"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "physical_neighbors", MappingProxyType({
            node_id: tuple(neighbors) for node_id, neighbors in self.physical_neighbors.items()}))
        object.__setattr__(self, "mandatory_links", tuple(self.mandatory_links))
        object.__setattr__(self, "stats", _structure_stats(self))


def _positive_real(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite real number")
    return float(value)


def _structure_stats(bundle: AirCombatNetworkBundle) -> AirCombatStructureStats:
    network = bundle.network
    nodes = {node.node_id: node for node in network.nodes}
    lengths = [node_distance(nodes[link.source], nodes[link.target])
               for link in network.links if link.enabled]
    capacity = Counter()
    ge2 = Counter()
    role_capacity: dict[str, Counter[str]] = {role: Counter() for role in bundle.role_specs}
    for resource in network.resources:
        capacity[resource.function_type] += resource.capacity
        ge2[resource.function_type] += resource.capacity >= 2
        role_capacity[bundle.node_roles[resource.node_id]][resource.function_type] += resource.capacity
    demand = sum(task.demand for task in network.tasks)
    active = tuple(link for link in network.links if link.enabled)
    return AirCombatStructureStats(
        len(network.nodes), len(network.resources), bundle.physical_edge_count,
        len(active), len(active) / len(network.nodes), len(active) / len(network.nodes),
        sum(bundle.node_groups[link.source] != bundle.node_groups[link.target]
            for link in active) / len(active),
        min(lengths), fmean(lengths), max(lengths),
        MappingProxyType({kind: capacity[kind] for kind in ("S", "D", "A")}),
        MappingProxyType({kind: ge2[kind] for kind in ("S", "D", "A")}),
        MappingProxyType({kind: demand for kind in ("S", "D", "A")}),
        MappingProxyType({role: MappingProxyType(dict(values))
                          for role, values in role_capacity.items()}),
    )


def generate_air_combat_network(
    num_nodes: int, *, seed: int = 42, edges_per_node: int = 5,
    comm_radius_scale: float = 1.0, enable_task_coverage: bool = False,
) -> AirCombatNetworkBundle:
    """十节点编组精确构造；启用边始终是发送端物理候选边的子集。"""
    if type(num_nodes) is not int or num_nodes < 20 or num_nodes % 10:
        raise ValueError("num_nodes must be >=20 and divisible by 10")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(edges_per_node) is not int or edges_per_node <= 0:
        raise ValueError("edges_per_node must be a positive integer")
    if type(enable_task_coverage) is not bool:
        raise ValueError("enable_task_coverage must be bool")
    scale = _positive_real(comm_radius_scale, "comm_radius_scale")
    rng = Random(seed)
    mission_rng = Random(seed + 900_000)
    groups = num_nodes // 10
    nodes: list[Node] = []
    resources: list[Resource] = []
    roles: dict[str, str] = {}
    node_groups: dict[str, int] = {}
    slots: list[dict[str, list[Resource]]] = []
    for group in range(groups):
        base_y = (group + .5) * 200.0 / groups
        for local, (role, template) in enumerate(_SLOTS):
            spec = ROLE_SPECS[role]
            node_id = f"N{len(nodes) + 1:04d}"
            x = rng.uniform(spec.x_min, spec.x_max)
            y = min(200.0, max(0.0, base_y + rng.uniform(-8.0, 8.0)))
            nodes.append(Node(node_id, position=(x, y)))
            roles[node_id] = role
            node_groups[node_id] = group
            by_kind: dict[str, list[Resource]] = {kind: [] for kind in ("S", "D", "A")}
            for kind, capacity in template:
                ranges = {"AEW_C2": {"S": 190.0},
                          "MANNED_MULTI": {"S": 125.0, "A": 120.0},
                          "UAV_SENSOR": {"S": 60.0},
                          "UAV_EDGE_C2": {},
                          "UAV_STRIKE": {"A": 60.0}}
                effective_range = ranges[role].get(kind) if enable_task_coverage else None
                resource = Resource(f"R{len(resources) + 1:05d}", node_id,
                                    kind, capacity, effective_range=effective_range)
                resources.append(resource)
                by_kind[kind].append(resource)
            slots.append(by_kind)
    by_id = {node.node_id: node for node in nodes}
    physical = {source.node_id: tuple(sorted(
        (target.node_id for target in nodes
         if target.node_id != source.node_id and
         node_distance(source, target) <= ROLE_SPECS[roles[source.node_id]].comm_radius_km * scale),
        key=lambda target_id: (node_distance(source, by_id[target_id]), target_id)))
        for source in nodes}
    tasks: list[Task] = []
    assignments: list[Assignment] = []
    for group in range(groups):
        base = group * 10
        for local, demand, weight, binding in (
                (0, 2, 2.0, ((0, "S", 2), (1, "D", 2), (8, "A", 2))),
                (1, 1, 1.0, ((4, "S", 1), (6, "D", 2), (9, "A", 1)))):
            if enable_task_coverage:
                mission_type = ("SEAD_TST" if group % 2 == 0 else "DCA_OCA") if local == 0 else "ISR_STRIKE"
                x_bounds = ((182, 196) if group % 2 == 0 else (175, 190)) if local == 0 else (178, 195)
                target = (mission_rng.uniform(*x_bounds),
                          min(200.0, max(0.0, (group + .5) * 200.0 / groups
                                         + mission_rng.uniform(-6.0, 6.0))))
                weight = 3.0 if local == 0 and group % 2 == 0 else weight
            else:
                mission_type, target = None, None
            task = Task(f"T{len(tasks) + 1:04d}", demand=demand, weight=weight,
                        target_position=target, mission_type=mission_type)
            selected = [next(r for r in slots[base + index][kind] if r.capacity == capacity)
                        for index, kind, capacity in binding]
            tasks.append(task)
            assignments.append(Assignment(task.task_id,
                                          *(resource.resource_id for resource in selected)))
    resource_by_id = {resource.resource_id: resource for resource in resources}
    mandatory = set()
    for assignment in assignments:
        for left, right in ((assignment.s, assignment.d), (assignment.d, assignment.a)):
            source, target = resource_by_id[left].node_id, resource_by_id[right].node_id
            if source != target:
                mandatory.add((source, target))
    for source, target in mandatory:
        if target not in physical[source]:
            raise ValueError(f"mandatory link {source}->{target} exceeds physical radius")
    outgoing: dict[str, set[str]] = {node.node_id: set() for node in nodes}
    for source, target in mandatory:
        outgoing[source].add(target)
    functions = {node_id: {kind for kind, values in slots[index].items() if values}
                 for index, node_id in enumerate(by_id)}
    for source in nodes:
        source_id = source.node_id
        chosen = outgoing[source_id]
        if len(chosen) > edges_per_node:
            raise ValueError(f"mandatory out-degree exceeds edges_per_node at {source_id}")
        if len(physical[source_id]) < edges_per_node:
            raise ValueError(f"physical out-degree below edges_per_node at {source_id}")
        def complement(target_id: str) -> bool:
            left, right = functions[source_id], functions[target_id]
            return ("S" in left and "D" in right) or ("D" in left and "A" in right)
        cross = [target_id for target_id in physical[source_id]
                 if node_groups[source_id] != node_groups[target_id]]
        if cross and not any(target_id in chosen for target_id in cross) and len(chosen) < edges_per_node:
            chosen.add(min(cross, key=lambda target_id: (
                not complement(target_id), node_distance(source, by_id[target_id]), target_id)))
        remaining = sorted((target_id for target_id in physical[source_id]
                            if target_id not in chosen),
                           key=lambda target_id: (
                               not complement(target_id), node_distance(source, by_id[target_id]), target_id))
        chosen.update(remaining[:edges_per_node - len(chosen)])
    links = tuple(Link(source, target)
                  for source in sorted(outgoing) for target in sorted(outgoing[source]))
    network = Network(tuple(nodes), tuple(resources), links, tuple(tasks))
    bundle = AirCombatNetworkBundle(
        network, tuple(assignments), roles, node_groups, ROLE_SPECS, scale,
        edges_per_node, physical, sum(map(len, physical.values())),
        tuple(sorted(mandatory)))
    verify_air_combat_invariants(bundle)
    return bundle


def verify_air_combat_invariants(bundle: AirCombatNetworkBundle) -> None:
    """逐项硬验收几何、出度、载荷、容量配比与初始联合配置。"""
    network = bundle.network
    count = len(network.nodes)
    nodes = {node.node_id: node for node in network.nodes}
    if set(bundle.node_roles) != set(nodes) or set(bundle.node_groups) != set(nodes):
        raise ValueError("role/group mappings do not cover nodes")
    if any(node.position is None for node in nodes.values()):
        raise ValueError("all nodes must have coordinates")
    physical = {(source, target) for source, targets in bundle.physical_neighbors.items()
                for target in targets}
    if len(physical) != bundle.physical_edge_count:
        raise ValueError("physical edge count mismatch")
    expected_physical = {(source.node_id, target.node_id)
                         for source in network.nodes for target in network.nodes
                         if source.node_id != target.node_id and
                         node_distance(source, target) <= bundle.role_specs[
                             bundle.node_roles[source.node_id]].comm_radius_km
                         * bundle.comm_radius_scale}
    if physical != expected_physical:
        raise ValueError("physical candidate set is incomplete or overextended")
    for source, target in physical:
        if source == target or source not in nodes or target not in nodes or node_distance(
                nodes[source], nodes[target]) > bundle.role_specs[
                    bundle.node_roles[source]].comm_radius_km * bundle.comm_radius_scale:
            raise ValueError("physical candidate violates sender radius")
    active = {(link.source, link.target) for link in network.links if link.enabled}
    if len(network.links) != count * bundle.edges_per_node or active != {
            (link.source, link.target) for link in network.links}:
        raise ValueError("active edge count or enabled state mismatch")
    if not active <= physical or not set(bundle.mandatory_links) <= active:
        raise ValueError("active or mandatory edge outside physical candidates")
    degree = Counter(source for source, _ in active)
    if any(degree[node_id] != bundle.edges_per_node for node_id in nodes):
        raise ValueError("out-degree quota mismatch")
    if len(network.resources) != 30 * count // 10 or len(network.tasks) != 2 * count // 10:
        raise ValueError("resource/task count mismatch")
    capacity, ge2, resource_count = Counter(), Counter(), Counter()
    for resource in network.resources:
        role = bundle.node_roles[resource.node_id]
        if role not in bundle.role_specs or resource.function_type not in bundle.role_specs[role].allowed_functions:
            raise ValueError("resource violates platform role")
        capacity[resource.function_type] += resource.capacity
        ge2[resource.function_type] += resource.capacity >= 2
        resource_count[resource.function_type] += 1
    groups = count // 10
    if any((capacity[kind], ge2[kind], resource_count[kind]) !=
           (cap * groups, big * groups, amount * groups)
           for kind, cap, big, amount in (("S", 14, 4, 10),
                                          ("D", 20, 8, 11),
                                          ("A", 13, 4, 9))):
        raise ValueError("functional capacity template mismatch")
    if not validate_configuration(network, bundle.initial_assignments).valid:
        raise ValueError("initial assignments violate joint configuration")
    if any(task.target_position is not None for task in network.tasks):
        if any(resource.effective_range is None if resource.function_type in ("S", "A")
               else resource.effective_range is not None
               for resource in network.resources):
            raise ValueError("mission resources have invalid effective ranges")
        if any(task.target_position is None or task.mission_type is None
               or any(not 0 <= coordinate <= 200 for coordinate in task.target_position)
               for task in network.tasks):
            raise ValueError("mission tasks need in-area target positions and types")
    if bundle.stats != _structure_stats(bundle):
        raise ValueError("structure statistics mismatch")


def generate_air_combat_mission_network(
    num_nodes: int, *, seed: int = 42, edges_per_node: int = 5,
    comm_radius_scale: float = 1.0,
) -> AirCombatNetworkBundle:
    """带三类空间任务剖面的 A-2a 同构网络便捷入口。"""
    return generate_air_combat_network(
        num_nodes, seed=seed, edges_per_node=edges_per_node,
        comm_radius_scale=comm_radius_scale, enable_task_coverage=True)


def make_coverage_off_twin(bundle: AirCombatNetworkBundle) -> AirCombatNetworkBundle:
    """仅清除任务目标坐标；其余网络与任务字段保持逐项相同。"""
    network = bundle.network
    twin = Network(network.nodes, network.resources, network.links,
                   tuple(replace(task, target_position=None) for task in network.tasks))
    result = AirCombatNetworkBundle(
        twin, bundle.initial_assignments, bundle.node_roles, bundle.node_groups,
        bundle.role_specs, bundle.comm_radius_scale, bundle.edges_per_node,
        bundle.physical_neighbors, bundle.physical_edge_count, bundle.mandatory_links)
    verify_air_combat_invariants(result)
    return result


@dataclass(frozen=True)
class SpatialTaskSelectivity:
    task_id: str
    unrestricted_candidates: int
    covered_candidates: int
    phi: float | None


@dataclass(frozen=True)
class SpatialSelectivityStats:
    tasks: tuple[SpatialTaskSelectivity, ...]
    phi_min: float | None
    phi_mean: float | None
    phi_max: float | None


def compute_spatial_candidate_selectivity(network: Network) -> SpatialSelectivityStats:
    """按 D 节点乘法计数局部链，不构造三元组列表，也不施加全局容量。"""
    topology = build_available_topology(network)
    resources = topology.resources
    rows = []
    for task in network.tasks:
        unrestricted = covered = 0
        for d_node, grouped in topology.by_node.items():
            d_count = sum(resources[rid].capacity >= task.demand for rid in grouped["D"])
            if not d_count:
                continue
            s_ids = (rid for source in topology.incoming[d_node]
                     for rid in topology.by_node[source]["S"]
                     if resources[rid].capacity >= task.demand)
            a_ids = (rid for target in topology.outgoing[d_node]
                     for rid in topology.by_node[target]["A"]
                     if resources[rid].capacity >= task.demand)
            s_total = s_covered = a_total = a_covered = 0
            for rid in s_ids:
                s_total += 1
                s_covered += topology.covers(rid, task)
            for rid in a_ids:
                a_total += 1
                a_covered += topology.covers(rid, task)
            unrestricted += d_count * s_total * a_total
            covered += d_count * s_covered * a_covered
        rows.append(SpatialTaskSelectivity(
            task.task_id, unrestricted, covered,
            1 - covered / unrestricted if unrestricted else None))
    defined = [row.phi for row in rows if row.phi is not None]
    return SpatialSelectivityStats(tuple(rows), min(defined) if defined else None,
                                   fmean(defined) if defined else None,
                                   max(defined) if defined else None)


@dataclass(frozen=True)
class FixedRadiusJammingResult:
    center: tuple[float, float]
    radius_km: float
    jammed_nodes: tuple[str, ...]
    disturbance: Disturbance
    affected_task_ids: tuple[str, ...]


def generate_fixed_radius_jamming(
    network: Network, center: tuple[float, float], radius_km: float, *,
    initial_assignments: tuple[Assignment, ...] | None = None,
) -> FixedRadiusJammingResult:
    """精确闭圆盘断联；空命中保持空，不扩大半径也不补删边。"""
    if (not isinstance(center, (tuple, list)) or len(center) != 2
            or any(isinstance(value, bool) or not isinstance(value, Real)
                   or not isfinite(value) for value in center)):
        raise ValueError("center must be two finite real coordinates")
    radius = _positive_real(radius_km, "radius_km")
    if any(node.alive and node.position is None for node in network.nodes):
        raise ValueError("all alive nodes need coordinates")
    xy = (float(center[0]), float(center[1]))
    jammed = tuple(sorted(node.node_id for node in network.nodes
                          if node.alive and hypot(node.position[0] - xy[0],
                                                  node.position[1] - xy[1]) <= radius))
    jammed_set = set(jammed)
    failed = tuple(sorted((link.source, link.target) for link in network.links
                          if link.enabled and (link.source in jammed_set
                                               or link.target in jammed_set)))
    disturbance = Disturbance(failed_links=failed)
    affected: tuple[str, ...] = ()
    if initial_assignments is not None:
        original = tuple(initial_assignments)
        if not validate_configuration(network, original).valid:
            raise ValueError("initial assignments must be valid")
        checked = validate_configuration(network.apply_disturbance(disturbance), original)
        affected = tuple(sorted(task_id for task_id, valid in checked.task_valid.items()
                                if not valid))
    return FixedRadiusJammingResult(xy, radius, jammed, disturbance, affected)


@dataclass(frozen=True)
class ConditionalRecoverySummary:
    policy_name: str
    p_pot_low: float | None
    p_pot_upper: float | None
    p_unk: float | None
    p_act: float | None
    b4_low: float | None
    b4_upper: float | None
    mean_affected_recovery: float | None
    mean_r_rec: float | None
    mean_delta_r: float | None
    mean_churn: float | None
    n_churn: int | None


@dataclass(frozen=True)
class SpatialDisturbanceBatchSummary:
    label: str
    total_samples: int
    unique_disturbances: int
    affected_samples: int
    unaffected_samples: int
    p_impact: float
    mean_jammed_nodes: float
    mean_failed_nodes: float
    mean_failed_resources: float
    mean_failed_links: float
    mean_m1a: float | None
    mean_m1b: float | None
    mean_post_q: float
    conditional_recovery: tuple[ConditionalRecoverySummary, ...]


def evaluate_spatial_disturbance_batch(
    network: Network, initial_assignments: tuple[Assignment, ...],
    disturbances: Iterable[Disturbance | FixedRadiusJammingResult], *,
    policies: Iterable[ReconfigurationPolicy] | None = None,
    feasibility_budget: int = 2000, horizon: float = 10.0,
    max_reconfig_time: float = 3.0, label: str = "",
) -> SpatialDisturbanceBatchSummary:
    """全部样本计入无条件层；仅受扰子集进入冻结证据恢复评估。"""
    initial = tuple(initial_assignments)
    if not validate_configuration(network, initial).valid:
        raise ValueError("initial assignments must be valid")
    if type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("feasibility_budget must be nonnegative")
    _positive_real(horizon, "horizon")
    _positive_real(max_reconfig_time, "max_reconfig_time")
    chosen_policies = tuple(policies) if policies is not None else (
        NoReconfiguration(), FirstFitReconfiguration(), PrioritySwapReconfiguration())
    if not chosen_policies:
        raise ValueError("policies must not be empty")
    samples = tuple(disturbances)
    if not samples:
        raise ValueError("disturbances must not be empty")
    node_ids = {node.node_id for node in network.nodes}
    resource_by_id = {resource.resource_id: resource for resource in network.resources}
    node_resources = Counter(resource.node_id for resource in network.resources)
    weights = {task.task_id: task.weight for task in network.tasks}
    total_weight = sum(weights.values())
    affected_scenarios = []
    disturbances_only = []
    jammed_counts = []
    failed_node_counts = []
    failed_resource_counts = []
    failed_link_counts = []
    m1a_values = []
    m1b_values = []
    post_q_values = []
    for index, sample in enumerate(samples):
        if isinstance(sample, FixedRadiusJammingResult):
            disturbance = sample.disturbance
            if set(sample.jammed_nodes) - node_ids:
                raise ValueError("jammed node not in network")
            jammed_counts.append(len(sample.jammed_nodes))
        elif isinstance(sample, Disturbance):
            disturbance = sample
            jammed_counts.append(len(disturbance.failed_nodes))
        else:
            raise TypeError("each sample must be Disturbance or FixedRadiusJammingResult")
        disturbed = network.apply_disturbance(disturbance)
        checked = validate_configuration(disturbed, initial)
        affected = tuple(task_id for task_id, valid in checked.task_valid.items()
                         if not valid)
        if affected:
            affected_scenarios.append(Scenario(
                network, initial, disturbance=disturbance, horizon=horizon,
                max_reconfig_time=max_reconfig_time,
                name=f"{label}_{index + 1}"))
        disturbances_only.append(disturbance)
        failed_node_counts.append(len(disturbance.failed_nodes))
        failed_resource_counts.append(sum(node_resources[node_id]
                                          for node_id in disturbance.failed_nodes)
                                      + sum(resource_by_id[rid].node_id not in disturbance.failed_nodes
                                            for rid in disturbance.failed_resources))
        failed_link_counts.append(len(disturbance.failed_links))
        m1a_values.append(lcc_ratio(disturbed, network))
        m1b_values.append(directed_reachability_ratio(disturbed, network))
        post_q_values.append(sum(weights[task_id] for task_id, valid
                                 in checked.task_valid.items() if valid) / total_weight)
    conditional = []
    if affected_scenarios:
        evaluated = evaluate_policies_with_evidence(
            affected_scenarios, chosen_policies, feasibility_budget=feasibility_budget)
        for report in evaluated.reports:
            base = report.base_report
            conditional.append(ConditionalRecoverySummary(
                report.policy_name, report.p_pot_low, report.p_pot_upper,
                report.p_unk, base.p_act, report.realization_rate_low,
                report.realization_rate_upper, base.mean_affected_recovery,
                base.mean_r_rec, base.mean_delta_r,
                base.mean_binding_churn,
                sum(item.binding_churn is not None for item in base.scenarios)))
    else:
        conditional = [ConditionalRecoverySummary(
            type(policy).__name__, *([None] * 11)) for policy in chosen_policies]
    total = len(samples)
    affected_count = len(affected_scenarios)
    def mean_defined(values):
        defined = [value for value in values if value is not None]
        return fmean(defined) if defined else None
    return SpatialDisturbanceBatchSummary(
        label, total, len(set(disturbances_only)), affected_count,
        total - affected_count, affected_count / total,
        fmean(jammed_counts), fmean(failed_node_counts),
        fmean(failed_resource_counts), fmean(failed_link_counts),
        mean_defined(m1a_values), mean_defined(m1b_values),
        fmean(post_q_values), tuple(conditional))


def run_role_targeted_strike_comparison(
    bundle: AirCombatNetworkBundle, *, replicates: int = 10,
    feasibility_budget: int = 2000, seed: int = 42,
) -> tuple[SpatialDisturbanceBatchSummary, ...]:
    """100 节点下四组均严格损毁 10 节点；AEW_C2 全损只计一个确定性样本。"""
    if len(bundle.network.nodes) != 100:
        raise ValueError("role-targeted comparison requires the 100-node bundle")
    if type(replicates) is not int or replicates <= 0 or type(seed) is not int:
        raise ValueError("replicates must be positive and seed must be an integer")
    all_ids = tuple(node.node_id for node in bundle.network.nodes)
    rows = []
    for group in ("AEW_C2", "MANNED_MULTI", "UAV_SENSOR", "random"):
        pool = (all_ids if group == "random" else
                tuple(node_id for node_id in all_ids if bundle.node_roles[node_id] == group))
        count = 1 if group == "AEW_C2" else replicates
        disturbances = tuple(Disturbance(failed_nodes=tuple(sorted(
            Random(seed + index).sample(pool, 10)))) for index in range(count))
        rows.append(evaluate_spatial_disturbance_batch(
            bundle.network, bundle.initial_assignments, disturbances,
            feasibility_budget=feasibility_budget, label=group))
    return tuple(rows)
