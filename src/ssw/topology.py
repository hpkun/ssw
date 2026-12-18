"""七类有向候选边、随机初始边及动态有效边。"""

from __future__ import annotations

from math import dist
from random import Random

from .models import (INFO_RELATIONS, RELATION_TYPES, DirectedEdge,
                     NetworkDefinition, NetworkState, Node, ResourceNode)
from .parameters import ModelParameters


def edge_id(relation: str, source: str, target: str) -> str:
    return f"{relation}:{source}:{target}"


def candidate_edges(nodes: tuple[Node, ...], params: ModelParameters
                    ) -> tuple[DirectedEdge, ...]:
    """只根据类型和空间条件建 E_allow；绝不补充随机抽样未命中的边。"""
    by_type = {kind: sorted((node for node in nodes if node.node_type == kind),
                            key=lambda node: node.node_id)
               for kind in ("S", "D", "I", "T")}
    result: list[DirectedEdge] = []
    for spec in params.relations:
        source_type, target_type = RELATION_TYPES[spec.relation]
        for source in by_type[source_type]:
            for target in by_type[target_type]:
                if source.node_id == target.node_id:
                    continue
                distance = dist(source.position, target.position)
                if spec.relation == "TS":
                    allowed = distance <= target.effective_range  # type: ignore[attr-defined]
                elif spec.relation == "IT":
                    allowed = distance <= source.effective_range  # type: ignore[attr-defined]
                else:
                    allowed = distance <= spec.max_distance  # type: ignore[operator]
                    if spec.relation == "DI":
                        allowed = allowed and distance <= source.control_range  # type: ignore[attr-defined,operator]
                if not allowed:
                    continue
                reliability = None
                if spec.relation in INFO_RELATIONS:
                    reliability = 1.0 / (1.0 + (distance / spec.characteristic_distance) ** spec.eta)  # type: ignore[operator]
                result.append(DirectedEdge(
                    edge_id(spec.relation, source.node_id, target.node_id),
                    source.node_id, target.node_id, spec.relation, distance, reliability))
    return tuple(result)


def sample_initial_edges(edges: tuple[DirectedEdge, ...], params: ModelParameters,
                         rng: Random) -> frozenset[str]:
    probabilities = {spec.relation: spec.probability for spec in params.relations}
    return frozenset(edge.edge_id for edge in edges
                     if rng.random() < probabilities[edge.relation])


def information_link_enable_cost(edge: DirectedEdge, params: ModelParameters) -> float:
    """由已保存的边距离和关系参数计算单条信息边的建链成本。"""
    if edge.relation not in INFO_RELATIONS:
        raise ValueError("functional association has no information-link cost")
    spec = params.relation(edge.relation)
    assert spec.max_distance is not None
    return spec.base_link_cost * (1 + params.link_distance_beta
                                  * edge.distance / spec.max_distance)


def effective_edge_ids(network: NetworkDefinition, state: NetworkState) -> frozenset[str]:
    """E(t)：五类通信边按 y/b/a，TS/IT 按当前任务绑定同步生效。"""
    bindings = state.active_bindings()
    bound = set()
    for tid, loop in state.assignments:
        if loop is None:
            continue
        if (tid, loop.resources[0]) in bindings:
            bound.add(loop.edge_ids[0])
        if (tid, loop.resources[-1]) in bindings:
            bound.add(loop.edge_ids[-1])
    return frozenset(edge.edge_id for edge in network.allowed_edges
                     if edge.source in state.available_nodes
                     and edge.target in state.available_nodes
                     and edge.edge_id in state.available_edges
                     and (edge.edge_id in state.configured_info_edges
                          if edge.relation in INFO_RELATIONS else edge.edge_id in bound))


def edge_status(network: NetworkDefinition, state: NetworkState, candidate_id: str
                ) -> tuple[int, int, int]:
    """返回 (配置位 y、物理可用位 b、最终有效位 A)。"""
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    edge = edges[candidate_id]
    bindings = state.active_bindings()
    bound = any(loop is not None and (
        candidate_id == loop.edge_ids[0] and (tid, loop.resources[0]) in bindings
        or candidate_id == loop.edge_ids[-1] and (tid, loop.resources[-1]) in bindings)
                for tid, loop in state.assignments)
    configured = (candidate_id in state.configured_info_edges
                  if edge.relation in INFO_RELATIONS else bound)
    healthy = candidate_id in state.available_edges
    effective = (configured and healthy and edge.source in state.available_nodes
                 and edge.target in state.available_nodes)
    return int(configured), int(healthy), int(effective)


def relation_counts(edges: tuple[DirectedEdge, ...] | frozenset[str]
                    ) -> dict[str, int]:
    counts = {kind: 0 for kind in RELATION_TYPES}
    for edge in edges:
        relation = edge.relation if isinstance(edge, DirectedEdge) else edge.split(":", 1)[0]
        counts[relation] += 1
    return counts
