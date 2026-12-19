"""第四章案例的可复现扰动；故障对象仅取自初始实际任务。"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from random import Random

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.models import INFO_RELATIONS, NetworkDefinition, NetworkState


@dataclass(frozen=True)
class CaseScenario:
    name: str
    faults: tuple[FaultEvent, ...]
    damaged_state: NetworkState
    affected: tuple[str, ...]
    p0: float
    pd: float
    fault_seed: int


def used_objects(network: NetworkDefinition, state: NetworkState
                 ) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    by_type: dict[str, set[str]] = {kind: set() for kind in ("S", "D", "I")}
    used_edges: set[str] = set()
    for _, loop in state.assignments:
        if loop is None:
            continue
        for rid in loop.resources:
            by_type[nodes[rid].node_type].add(rid)
        used_edges.update(eid for eid in loop.edge_ids
                          if edges[eid].relation in INFO_RELATIONS)
    return ({kind: tuple(sorted(ids)) for kind, ids in by_type.items()},
            tuple(sorted(used_edges)))


def _stratified_resources(groups: dict[str, tuple[str, ...]], ratio: float,
                          rng: Random) -> tuple[str, ...]:
    total = sum(map(len, groups.values()))
    count = ceil(total * ratio)
    raw = {kind: count * len(ids) / total for kind, ids in groups.items()}
    allocated = {kind: floor(value) for kind, value in raw.items()}
    remaining = count - sum(allocated.values())
    for kind in sorted(groups, key=lambda item: (-(raw[item] - allocated[item]), item))[:remaining]:
        allocated[kind] += 1
    return tuple(sorted(rid for kind in ("S", "D", "I")
                        for rid in rng.sample(groups[kind], allocated[kind])))


def make_scenario(network: NetworkDefinition, state: NetworkState, name: str,
                  *, seed: int, time: float = 1.0) -> CaseScenario:
    """A10/A20/A30、B、C05/C10/C15、D；同输入生成相同故障。"""
    groups, used_edges = used_objects(network, state)
    rng = Random(seed)
    participation: dict[str, int] = {}
    for _, loop in state.assignments:
        if loop is None:
            continue
        for obj in (*loop.resources, *loop.edge_ids):
            participation[obj] = participation.get(obj, 0) + 1
    degree: dict[str, int] = {}
    for edge in network.allowed_edges:
        if edge.edge_id in network.initial_edge_ids:
            degree[edge.source] = degree.get(edge.source, 0) + 1
            degree[edge.target] = degree.get(edge.target, 0) + 1
    used_resources = tuple(rid for ids in groups.values() for rid in ids)
    key_resource = min(used_resources,
                       key=lambda rid: (-participation[rid], -degree.get(rid, 0), rid))
    key_edge = min(used_edges, key=lambda eid: (-participation[eid], eid))
    if name in ("A10", "A20", "A30"):
        node_ids = _stratified_resources(groups, int(name[1:]) / 100, rng)
        edge_ids: tuple[str, ...] = ()
    elif name == "B":
        node_ids, edge_ids = (key_resource,), ()
    elif name in ("C05", "C10", "C15"):
        node_ids = ()
        edge_ids = tuple(sorted(rng.sample(used_edges,
                                           ceil(len(used_edges) * int(name[1:]) / 100))))
    elif name == "D":
        node_ids, edge_ids = (key_resource,), (key_edge,)
    else:
        raise ValueError(f"unknown case scenario {name}")
    faults = tuple(FaultEvent(f"F{i:03d}", kind, obj, time)
                   for i, (kind, obj) in enumerate(
                       [("NODE_FAILURE", rid) for rid in node_ids]
                       + [("LINK_FAILURE", eid) for eid in edge_ids], 1))
    damaged = state
    for fault in faults:
        damaged = apply_fault(network, damaged, fault)
    before = evaluate_network(network, state)
    after = evaluate_network(network, damaged)
    affected = tuple(sorted(tid for tid, value in before.target_effectiveness.items()
                            if after.target_effectiveness[tid] < value - 1e-12))
    if not affected or after.network_effectiveness >= before.network_effectiveness:
        raise RuntimeError(f"scenario {name} did not reduce task effectiveness")
    return CaseScenario(name, faults, damaged, affected,
                        before.network_effectiveness, after.network_effectiveness, seed)
