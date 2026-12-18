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
    resource_usage: Mapping[str, int]
    all_targets_operational: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class Chapter3StateView:
    """第三章只读输入；此处不计算任务效能。"""

    assignments: Mapping[str, CombatLoop | None]
    operational: Mapping[str, bool]
    resource_usage: Mapping[str, int]
    resource_in_use: Mapping[str, bool]
    capabilities: Mapping[str, float]
    information_reliability: Mapping[str, float]
    effective_edges: frozenset[str]


def resource_usage(state: NetworkState) -> dict[str, int]:
    """按实际指定任务计绑定占用；受损任务仍保留原配置。"""
    usage: Counter[str] = Counter()
    for _, loop in state.assignments:
        if loop is not None:
            usage.update(loop.resources)
    return dict(usage)


def loop_is_operational(network: NetworkDefinition, state: NetworkState,
                        loop: CombatLoop) -> bool:
    if state.assignment_map().get(loop.target_id) != loop:
        return False
    if not loop_is_candidate(network, loop):
        return False
    if any(rid not in state.available_nodes or rid not in state.prepared_resources
           for rid in loop.resources):
        return False
    current_edges = effective_edge_ids(network, state)
    return all(edge_id in current_edges for edge_id in loop.edge_ids)


def validate_configuration(network: NetworkDefinition, state: NetworkState,
                           *, require_complete: bool = False) -> ConfigurationCheck:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    targets = {node.node_id for node in network.nodes if node.node_type == "T"}
    resources = {nid: node for nid, node in nodes.items() if isinstance(node, ResourceNode)}
    violations = []
    if set(state.assignment_map()) != targets:
        violations.append("assignment keys must equal target IDs")
    if not state.available_nodes <= set(nodes):
        violations.append("unknown available node")
    if not state.prepared_resources <= set(resources):
        violations.append("unknown prepared resource")
    if not state.available_edges <= set(edges):
        violations.append("unknown available edge")
    if not state.configured_info_edges <= {eid for eid, edge in edges.items()
                                           if edge.relation in INFO_RELATIONS}:
        violations.append("configured edge must be an information relation")
    usage = resource_usage(state)
    operational = {tid: False for tid in targets}
    for tid, loop in state.assignments:
        if loop is None:
            if require_complete:
                violations.append(f"{tid}: missing task loop")
            continue
        if loop.target_id != tid or not loop_is_candidate(network, loop):
            violations.append(f"{tid}: invalid assigned loop")
        else:
            operational[tid] = loop_is_operational(network, state, loop)
    for rid, amount in usage.items():
        if rid not in resources or amount > resources[rid].capacity:
            violations.append(f"capacity exceeded or unknown resource: {rid} ({amount})")
    return ConfigurationCheck(
        not violations,
        MappingProxyType(operational),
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
        check.target_operational,
        check.resource_usage,
        MappingProxyType(in_use),
        MappingProxyType({rid: node.capability for rid, node in resources.items()}),
        MappingProxyType({edge.edge_id: edge.reliability
                          for edge in network.allowed_edges
                          if edge.relation in INFO_RELATIONS}),
        effective_edge_ids(network, state),
    )
