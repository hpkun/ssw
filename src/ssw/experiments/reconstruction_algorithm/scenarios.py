"""Deterministic simultaneous decision and strike-resource damage scenario."""

from __future__ import annotations

from dataclasses import dataclass

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.models import INFO_RELATIONS, NetworkDefinition, NetworkState

@dataclass(frozen=True)
class PatchingScenario:
    name: str
    faults: tuple[FaultEvent, ...]
    damaged_state: NetworkState
    affected: tuple[str, ...]
    p0: float
    pd: float
    fault_seed: int
    failed_nodes: tuple[str, str]
    failed_edges: tuple[str, ...]
    participation: dict[str, int]
    target_losses: dict[str, float]
    selection_rule: str = "affected_count, effectiveness_loss, participation, IDs"


def make_di_scenario(network: NetworkDefinition, initial: NetworkState,
                     *, seed: int, time: float = 1.0) -> PatchingScenario:
    """Choose a D/I pair by fixed ranking and explicitly fail all configured incident edges."""
    before = evaluate_network(network, initial)
    used = {kind: set() for kind in ("D", "I")}
    participation: dict[str, int] = {}
    loop_resources: dict[str, frozenset[str]] = {}
    active_functional_edges = set()
    edge_map = {edge.edge_id: edge for edge in network.allowed_edges}
    for tid, loop in initial.assignments:
        if loop is None:
            continue
        loop_resources[tid] = frozenset(loop.resources)
        for rid in loop.resources:
            kind = next(node.node_type for node in network.nodes if node.node_id == rid)
            if kind in used:
                used[kind].add(rid)
                participation[rid] = participation.get(rid, 0) + 1
        active_functional_edges.update(eid for eid in loop.edge_ids
                                       if edge_map[eid].relation not in INFO_RELATIONS)
    if not used["D"] or not used["I"]:
        raise ValueError("initial configuration has no used D/I resource pair")
    ranked = []
    for decision in sorted(used["D"]):
        for strike in sorted(used["I"]):
            affected = tuple(tid for tid, resources in loop_resources.items()
                             if decision in resources or strike in resources)
            loss = sum(before.target_effectiveness[tid] for tid in affected)
            ranked.append((-len(affected), -loss,
                           -(participation[decision] + participation[strike]),
                           decision, strike))
    _, _, _, decision, strike = min(ranked)
    failed_nodes = (decision, strike)
    configured_edges = initial.configured_info_edges | active_functional_edges
    failed_edges = tuple(sorted(eid for eid in configured_edges
                                if edge_map[eid].source in failed_nodes
                                or edge_map[eid].target in failed_nodes))
    faults = tuple(
        [FaultEvent(f"PATCH:EDGE:{index}", "LINK_FAILURE", eid, time)
         for index, eid in enumerate(failed_edges, 1)]
        + [FaultEvent(f"PATCH:NODE:{kind}", "NODE_FAILURE", nid, time)
           for kind, nid in zip(("D", "I"), failed_nodes)])
    damaged = initial
    for fault in faults:
        damaged = apply_fault(network, damaged, fault)
    after = evaluate_network(network, damaged)
    losses = {tid: before.target_effectiveness[tid] - after.target_effectiveness[tid]
              for tid in before.target_effectiveness}
    affected = tuple(sorted(tid for tid, value in losses.items() if value > 1e-12))
    if not affected or before.network_effectiveness <= after.network_effectiveness:
        raise RuntimeError("D/I damage did not reduce network effectiveness")
    return PatchingScenario("PATCH_DI", faults, damaged, affected,
                            before.network_effectiveness,
                            after.network_effectiveness, seed,
                            failed_nodes, failed_edges, participation,
                            {tid: losses[tid] for tid in affected})
