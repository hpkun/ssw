"""按文档的角色分组、空间与容量规则生成 68/136/204 节点案例。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt
from random import Random
from typing import Literal, Mapping

from ssw.generator import _attempt_rng
from ssw.loops import iter_loops
from ssw.models import (INFO_RELATIONS, CombatLoop, GeneratedNetwork, NetworkDefinition,
                        NetworkState, ResourceNode, TargetNode)
from ssw.parameters import ModelParameters
from ssw.topology import candidate_edges, sample_initial_edges
from ssw.validation import validate_configuration
from .environment import (CaseEnvironmentProfile, TargetGroupProfile,
                          case_environment)


@dataclass(frozen=True)
class GroupSpec:
    kind: str
    name: str
    base_count: int
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    capability: tuple[float, float] | None
    capacity: int
    range_bounds: tuple[float, float] | None


GROUPS = (
    GroupSpec("S", "ground_radar", 12, (20, 160), (20, 280), (.75, .90), 3, (80, 100)),
    GroupSpec("S", "airborne_early_warning", 10, (100, 250), (20, 280), (.85, 1), 4, (90, 110)),
    GroupSpec("S", "fighter_sensor", 16, (160, 290), (20, 280), (.65, .85), 1, (55, 75)),
    GroupSpec("S", "recon_uav", 10, (140, 290), (20, 280), (.55, .80), 2, (60, 85)),
    GroupSpec("S", "passive_sensor", 6, (80, 230), (20, 280), (.60, .85), 2, (50, 70)),
    GroupSpec("D", "joint_command", 2, (20, 100), (80, 220), (.90, 1), 6, (75, 75)),
    GroupSpec("D", "regional_command", 6, (40, 150), (30, 270), (.80, .95), 4, (75, 75)),
    GroupSpec("D", "formation_command", 10, (90, 210), (20, 280), (.70, .90), 3, (75, 75)),
    GroupSpec("D", "airborne_command", 8, (130, 250), (30, 270), (.65, .85), 2, (75, 75)),
    GroupSpec("I", "interceptor", 14, (150, 280), (20, 280), (.80, .95), 1, (65, 85)),
    GroupSpec("I", "multirole_fighter", 12, (130, 280), (20, 280), (.70, .90), 1, (55, 80)),
    GroupSpec("I", "combat_uav", 10, (160, 290), (20, 280), (.60, .85), 1, (45, 65)),
    GroupSpec("T", "high_value_target", 4, (220, 300), (20, 280), None, 0, None),
    GroupSpec("T", "manned_air_target", 10, (220, 300), (20, 280), None, 0, None),
    GroupSpec("T", "unmanned_air_target", 6, (220, 300), (20, 280), None, 0, None),
)


@dataclass(frozen=True)
class CaseStudyNetwork:
    bundle: GeneratedNetwork
    groups: tuple[tuple[str, str], ...]
    generation_failures: tuple[tuple[int, str], ...] = ()
    generation_attempts: tuple[GenerationAttempt, ...] = ()
    target_profiles: Mapping[str, TargetGroupProfile] | None = None
    environment_profile: CaseEnvironmentProfile | None = None


@dataclass(frozen=True)
class GenerationAttempt:
    attempt: int
    status: str
    reason: str
    examined: int


@dataclass(frozen=True)
class InitialAssignmentResult:
    status: Literal["SUCCESS", "PROVEN_INFEASIBLE", "SEARCH_BUDGET_EXHAUSTED"]
    assignments: tuple[tuple[str, CombatLoop], ...] | None
    reason: str
    examined: int


def _initial_assignment_case(network: NetworkDefinition, params: ModelParameters,
                             rng: Random
                             ) -> InitialAssignmentResult:
    """全量 CL1 候选上的容量回溯；动态选择当前最紧缺目标。"""
    resources = {node.node_id: node for node in network.nodes
                 if isinstance(node, ResourceNode)}
    targets = tuple(node.node_id for node in network.nodes if node.node_type == "T")
    candidates = {tid: tuple(iter_loops(network, tid, ("CL1",),
                                        edge_ids=network.initial_edge_ids))
                  for tid in targets}
    for tid, loops in candidates.items():
        if not loops:
            return InitialAssignmentResult("PROVEN_INFEASIBLE", None,
                                           f"target {tid} has no CL1 loop in E0", 0)
    # 每个 CL1 对 S、D、I 各需一个容量槽；先做严格的单类容量必要条件，
    # 避免在显然无法覆盖全部目标的网络上耗尽完整回溯预算。
    for kind in ("S", "D", "I"):
        slots = {rid: tuple((rid, index) for index in range(node.capacity))
                 for rid, node in resources.items() if node.node_type == kind}
        options = {tid: tuple(sorted({rid for loop in candidates[tid]
                                      for rid in loop.resources if rid in slots}))
                   for tid in targets}
        owner: dict[tuple[str, int], str] = {}

        def match(tid: str, seen: set[tuple[str, int]]) -> bool:
            for rid in options[tid]:
                for slot in slots[rid]:
                    if slot in seen:
                        continue
                    seen.add(slot)
                    if slot not in owner or match(owner[slot], seen):
                        owner[slot] = tid
                        return True
            return False

        if any(not match(tid, set()) for tid in targets):
            return InitialAssignmentResult("PROVEN_INFEASIBLE", None,
                                           f"no capacity matching for {kind} in E0", 0)
    support = {rid: sum(any(rid in loop.resources for loop in candidates[tid])
                        for tid in targets) for rid in resources}
    for tid in targets:
        candidates[tid] = tuple(sorted(
            candidates[tid],
            key=lambda loop: (sum(support[rid] / resources[rid].capacity
                                  for rid in loop.resources), loop.loop_id)))
    used = {rid: 0 for rid in resources}
    chosen = {}
    examined = 0
    backtracks = 0
    budget_target = ""
    exhausted = False

    # 先用同一搜索预算尝试少量确定性随机重启。它只改变候选访问次序，
    # 所有接受的配置仍逐资源检验容量；失败后继续完整回溯。
    # 随机重启最多用十分之一预算，保证完整回溯仍可获得搜索机会。
    restart_cap = max(1, params.initial_search_budget // 10)
    for restart in range(min(512, max(64, restart_cap // len(targets)))):
        chosen.clear()
        used = {rid: 0 for rid in resources}
        while len(chosen) < len(targets) and examined < restart_cap:
            feasible_by_target = {
                tid: [loop for loop in candidates[tid]
                      if all(used[rid] < resources[rid].capacity for rid in loop.resources)]
                for tid in targets if tid not in chosen
            }
            if any(not options for options in feasible_by_target.values()):
                break
            tid = min(feasible_by_target,
                      key=lambda item: (len(feasible_by_target[item]), item))
            options = feasible_by_target[tid]
            loop = options[0] if restart == 0 else options[rng.randrange(len(options))]
            examined += 1
            chosen[tid] = loop
            for rid in loop.resources:
                used[rid] += 1
        if len(chosen) == len(targets):
            return InitialAssignmentResult(
                "SUCCESS", tuple((tid, chosen[tid]) for tid in targets),
                "complete", examined)
        if examined >= restart_cap:
            break
    chosen.clear()
    used = {rid: 0 for rid in resources}

    def search() -> bool:
        nonlocal examined, backtracks, budget_target, exhausted
        if len(chosen) == len(targets):
            return True
        feasible_by_target = {}
        for tid in targets:
            if tid in chosen:
                continue
            feasible = tuple(loop for loop in candidates[tid]
                             if all(used[rid] < resources[rid].capacity
                                    for rid in loop.resources))
            if not feasible:
                return False
            feasible_by_target[tid] = feasible
        # CL1 每任务在各类资源上恰占一个槽；对子问题分别做容量匹配
        # 必要条件，安全地剪去局部供给无法覆盖剩余目标的分支。
        if len(feasible_by_target) > 1:
            for kind in ("I", "S", "D"):
                owner: dict[tuple[str, int], str] = {}
                options = {tid: tuple(sorted({rid for loop in loops
                                              for rid in loop.resources
                                              if resources[rid].node_type == kind}))
                           for tid, loops in feasible_by_target.items()}

                def match(tid: str, seen: set[tuple[str, int]]) -> bool:
                    for rid in options[tid]:
                        for slot_index in range(resources[rid].capacity - used[rid]):
                            slot = (rid, slot_index)
                            if slot in seen:
                                continue
                            seen.add(slot)
                            if slot not in owner or match(owner[slot], seen):
                                owner[slot] = tid
                                return True
                    return False

                if any(not match(tid, set()) for tid in feasible_by_target):
                    return False
        tid = min(feasible_by_target, key=lambda item: (len(feasible_by_target[item]), item))
        for loop in feasible_by_target[tid]:
            if examined >= params.initial_search_budget:
                exhausted = True
                budget_target = tid
                return False
            examined += 1
            chosen[tid] = loop
            for rid in loop.resources:
                used[rid] += 1
            if search():
                return True
            backtracks += 1
            for rid in loop.resources:
                used[rid] -= 1
            del chosen[tid]
            if exhausted:
                return False
        return False

    if search():
        return InitialAssignmentResult(
            "SUCCESS", tuple((tid, chosen[tid]) for tid in targets),
            "complete", examined)
    if exhausted:
        return InitialAssignmentResult(
            "SEARCH_BUDGET_EXHAUSTED", None,
            f"CL1 assignment search budget {params.initial_search_budget} "
            f"exhausted at target={budget_target}, examined={examined}, "
            f"backtracks={backtracks}", examined)
    return InitialAssignmentResult("PROVEN_INFEASIBLE", None,
                                   "no capacity-feasible CL1 assignment in E0", examined)


def case_parameters(num_nodes: int = 136) -> ModelParameters:
    if num_nodes not in (68, 136, 204):
        raise ValueError("case scale must be 68, 136, or 204")
    factor = num_nodes / 136
    distance_scale = sqrt(factor)
    base = ModelParameters()
    distances = {"SD": 70, "DS": 70, "DI": 75, "SS": 55, "DD": 55}
    relations = tuple(replace(spec,
                              max_distance=distances[spec.relation] * distance_scale,
                              characteristic_distance=distances[spec.relation]
                              * distance_scale / 2)
                      if spec.relation in INFO_RELATIONS else spec
                      for spec in base.relations)
    return replace(base,
                   counts=tuple(sum(int(group.base_count * factor) for group in GROUPS
                                    if group.kind == kind)
                                for kind in ("S", "D", "I", "T")),
                   plane_size=(300 * distance_scale, 300 * distance_scale),
                   s_range=110 * distance_scale, d_range=75 * distance_scale,
                   i_range=85 * distance_scale, relations=relations,
                   max_attempts=200)


def _nodes(params: ModelParameters, rng: Random, num_nodes: int,
           environment: CaseEnvironmentProfile
           ) -> tuple[tuple[ResourceNode | TargetNode, ...], tuple[tuple[str, str], ...]]:
    factor = num_nodes / 136
    distance_scale = sqrt(factor)
    nodes: list[ResourceNode | TargetNode] = []
    groups: list[tuple[str, str]] = []
    indices = {kind: 0 for kind in ("S", "D", "I", "T")}
    for group in GROUPS:
        profile = (environment.target(group.name) if group.kind == "T"
                   else environment.equipment(group.name))
        for _ in range(int(profile.base_count * factor)):
            indices[group.kind] += 1
            nid = f"{group.kind}{indices[group.kind]:02d}"
            position = (rng.uniform(*profile.x_bounds) * distance_scale,
                        rng.uniform(*profile.y_bounds) * distance_scale)
            if group.kind == "T":
                nodes.append(TargetNode(nid, position,
                                        environment.target(group.name).task_weight))
            else:
                _, bind, unbind = params.resource_costs(group.kind)
                group_profile = environment.equipment(group.name)
                effective_range = rng.uniform(*group_profile.effective_range_bounds) * distance_scale
                nodes.append(ResourceNode(
                    nid, group.kind, position, rng.uniform(*group_profile.capability_range),
                    effective_range, group_profile.capacity,
                    group_profile.activation_cost, bind, unbind,
                    params.d_range if group.kind == "D" else None))
            groups.append((nid, group.name))
    return tuple(nodes), tuple(groups)


def generate_case(seed: int, num_nodes: int = 136,
                  params: ModelParameters | None = None,
                  *, exploratory_budget_resample: bool = False,
                  cost_profile: str = "v2",
                  environment_profile: CaseEnvironmentProfile | None = None
                  ) -> CaseStudyNetwork:
    params = params or case_parameters(num_nodes)
    if sum(params.counts) != num_nodes:
        raise ValueError("node counts do not match requested case scale")
    environment = environment_profile or case_environment(
        GROUPS, params, num_nodes, cost_profile=cost_profile)
    if environment.scale != num_nodes or environment.model_parameters != params:
        raise ValueError("environment does not match case scale or model parameters")
    last_reason = "no attempts made"
    failures: list[tuple[int, str]] = []
    attempt_log: list[GenerationAttempt] = []
    for attempt in range(params.max_attempts):
        rng = _attempt_rng(seed, attempt)
        nodes, groups = _nodes(params, rng, num_nodes, environment)
        allowed = candidate_edges(nodes, params)
        initial = sample_initial_edges(allowed, params, rng)
        network = NetworkDefinition(nodes, allowed, initial)
        result = _initial_assignment_case(network, params, rng)
        assignments, last_reason = result.assignments, result.reason
        if assignments is None:
            attempt_log.append(GenerationAttempt(attempt, result.status,
                                                 result.reason, result.examined))
            failures.append((attempt, f"{result.status}: {last_reason}"))
            continue
        prepared = frozenset(rid for _, loop in assignments if loop is not None
                             for rid in loop.resources)
        state = NetworkState(
            0, frozenset(node.node_id for node in nodes), prepared,
            frozenset(edge.edge_id for edge in allowed
                      if edge.edge_id in initial and edge.relation in INFO_RELATIONS),
            frozenset(edge.edge_id for edge in allowed), assignments)
        check = validate_configuration(network, state, require_complete=True)
        if check.is_legal and check.all_targets_operational:
            attempt_log.append(GenerationAttempt(attempt, result.status,
                                                 result.reason, result.examined))
            target_profiles = {nid: environment.target(name)
                               for nid, name in groups if nid.startswith("T")}
            return CaseStudyNetwork(GeneratedNetwork(network, state, seed, attempt, params),
                                    groups, tuple(failures), tuple(attempt_log),
                                    target_profiles, environment)
        reason = "initial configuration failed unified validation"
        attempt_log.append(GenerationAttempt(attempt, "VALIDATION_FAILED",
                                             reason, result.examined))
        failures.append((attempt, f"VALIDATION_FAILED: {reason}"))
        last_reason = reason
    raise RuntimeError(f"seed={seed}: GENERATION_FAILED after "
                       f"{params.max_attempts} attempts; last failure: {last_reason}; "
                       f"failures={failures}")
