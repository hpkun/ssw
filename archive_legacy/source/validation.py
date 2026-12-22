"""统一结构、容量与当前运行可用性检查。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .loops import loop_is_candidate
from .models import (INFO_RELATIONS, CombatLoop, NetworkDefinition,
                     NetworkState, ResourceNode)
from .topology import effective_edge_ids


@dataclass(frozen=True)
class ConfigurationCheck:
    is_legal: bool
    target_operational: Mapping[str, bool]
    target_issues: Mapping[str, tuple[str, ...]]
    resource_usage: Mapping[str, int]
    all_targets_operational: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class Chapter3StateView:
    """第三章只读输入；此处不计算任务效能。"""

    assignments: Mapping[str, CombatLoop | None]
    target_weights: Mapping[str, float]
    configured_bindings: frozenset[tuple[str, str]]
    operational: Mapping[str, bool]
    resource_usage: Mapping[str, int]
    resource_in_use: Mapping[str, bool]
    capabilities: Mapping[str, float]
    information_reliability: Mapping[str, float]
    effective_edges: frozenset[str]


def resource_usage(state: NetworkState) -> dict[str, int]:
    """按已配置任务关系计容量；准备中新绑定也预留一个额度。"""
    usage: Counter[str] = Counter()
    usage.update(rid for _, rid in state.active_bindings())
    return dict(usage)


def loop_operational_issues(network: NetworkDefinition, state: NetworkState,
                            loop: CombatLoop) -> tuple[str, ...]:
    """给出已指定循环不能运行的原因，供状态审计复核。"""
    if state.assignment_map().get(loop.target_id) != loop:
        return ("not_assigned",)
    if not loop_is_candidate(network, loop):
        return ("invalid_loop",)
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    bindings = state.active_bindings()
    issues: list[str] = []
    for rid in loop.resources:
        if (loop.target_id, rid) not in bindings:
            issues.append(f"binding_missing:{rid}")
        if rid not in state.available_nodes:
            issues.append(f"resource_unavailable:{rid}")
        if rid not in state.prepared_resources:
            issues.append(f"resource_unprepared:{rid}")
    for edge_id in loop.edge_ids:
        edge = edges[edge_id]
        if edge_id not in state.available_edges:
            issues.append(f"edge_unavailable:{edge_id}")
        if (edge.source not in state.available_nodes
                or edge.target not in state.available_nodes):
            issues.append(f"edge_endpoint_unavailable:{edge_id}")
        if edge.relation in INFO_RELATIONS and edge_id not in state.configured_info_edges:
            issues.append(f"edge_unconfigured:{edge_id}")
    return tuple(issues)


def loop_is_operational(network: NetworkDefinition, state: NetworkState,
                        loop: CombatLoop) -> bool:
    return not loop_operational_issues(network, state, loop)


def validate_configuration(network: NetworkDefinition, state: NetworkState,
                           *, require_complete: bool = False) -> ConfigurationCheck:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    targets = {node.node_id for node in network.nodes if node.node_type == "T"}
    resources = {nid: node for nid, node in nodes.items() if isinstance(node, ResourceNode)}
    violations = []
    if set(state.assignment_map()) != targets:
        violations.append("assignment keys must equal target IDs")
    if not targets <= state.available_nodes:
        violations.append("target nodes must always remain available")
    if not state.available_nodes <= set(nodes):
        violations.append("unknown available node")
    if not state.prepared_resources <= set(resources):
        violations.append("unknown prepared resource")
    if not state.available_edges <= set(edges):
        violations.append("unknown available edge")
    if not state.configured_info_edges <= {eid for eid, edge in edges.items()
                                           if edge.relation in INFO_RELATIONS}:
        violations.append("configured edge must be an information relation")
    assigned = {(tid, rid) for tid, loop in state.assignments if loop is not None
                for rid in loop.resources}
    pending = dict(state.pending_loops)
    if not state.released_bindings <= assigned:
        violations.append("released binding is not in the assigned loop")
    loop_ids: dict[str, CombatLoop] = {}
    for _, loop in (*state.assignments, *state.pending_loops):
        if loop is not None:
            previous = loop_ids.setdefault(loop.loop_id, loop)
            if previous != loop:
                violations.append(f"duplicate loop ID: {loop.loop_id}")
    for tid, loop in state.pending_loops:
        if tid not in targets or loop.target_id != tid or not loop_is_candidate(network, loop):
            violations.append(f"{tid}: invalid pending loop")
    if any(tid not in pending or rid not in pending[tid].resources
           or rid not in resources for tid, rid in state.staged_bindings):
        violations.append("staged binding must belong to a pending candidate loop")
    usage = resource_usage(state)
    operational = {tid: False for tid in targets}
    target_issues: dict[str, tuple[str, ...]] = {tid: ("unassigned",) for tid in targets}
    for tid, loop in state.assignments:
        if loop is None:
            if require_complete:
                violations.append(f"{tid}: missing task loop")
            continue
        if loop.target_id != tid or not loop_is_candidate(network, loop):
            violations.append(f"{tid}: invalid assigned loop")
            target_issues[tid] = ("invalid_loop",)
        else:
            target_issues[tid] = loop_operational_issues(network, state, loop)
            operational[tid] = not target_issues[tid]
    for rid, amount in usage.items():
        if rid not in resources or amount > resources[rid].capacity:
            violations.append(f"capacity exceeded or unknown resource: {rid} ({amount})")
    return ConfigurationCheck(
        not violations,
        MappingProxyType(operational),
        MappingProxyType(target_issues),
        MappingProxyType(usage),
        all(operational.values()),
        tuple(violations),
    )


def chapter3_state_view(network: NetworkDefinition,
                        state: NetworkState) -> Chapter3StateView:
    """集中暴露 X(t)、F_l 所需状态、c_v、q_e 与容量占用。"""
    check = validate_configuration(network, state)
    if not check.is_legal:
        raise ValueError(f"invalid configuration: {check.violations}")
    resources = {node.node_id: node for node in network.nodes
                 if isinstance(node, ResourceNode)}
    in_use = {rid: (rid in state.available_nodes
                    and check.resource_usage.get(rid, 0) > 0)
              for rid in resources}
    return Chapter3StateView(
        MappingProxyType(state.assignment_map()),
        MappingProxyType({node.node_id: node.task_weight for node in network.nodes
                          if node.node_type == "T"}),
        state.active_bindings(),
        check.target_operational,
        check.resource_usage,
        MappingProxyType(in_use),
        MappingProxyType({rid: node.capability for rid, node in resources.items()}),
        MappingProxyType({edge.edge_id: edge.reliability
                          for edge in network.allowed_edges
                          if edge.relation in INFO_RELATIONS}),
        effective_edge_ids(network, state),
    )
