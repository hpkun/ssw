"""Shared availability, capacity accounting, and configuration validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Mapping

from ssw.models import (INFO_RELATIONS, CombatLoop, NetworkDefinition,
                        NetworkState, ResourceNode)
from ssw.validation import validate_configuration


def unaffected_usage(damaged: NetworkState,
                     affected: tuple[str, ...]) -> Counter[str]:
    """Release all old bindings belonging to affected tasks before reassignment."""
    return Counter(rid for tid, rid in damaged.active_bindings()
                   if tid not in affected)


def candidate_is_available(loop: CombatLoop, damaged: NetworkState,
                           resources: Mapping[str, ResourceNode],
                           used_base: Counter[str]) -> bool:
    return (all(rid in damaged.available_nodes for rid in loop.resources)
            and all(eid in damaged.available_edges for eid in loop.edge_ids)
            and all(used_base[rid] < resources[rid].capacity
                    for rid in loop.resources))


def can_add(loop: CombatLoop, used: Counter[str],
            resources: Mapping[str, ResourceNode]) -> bool:
    return all(used[rid] < resources[rid].capacity for rid in loop.resources)


@dataclass(frozen=True)
class CapacityLedger:
    resources: Mapping[str, ResourceNode]
    baseline: Counter[str]

    def available_usage(self) -> Counter[str]:
        return self.baseline.copy()

    def can_add(self, loop: CombatLoop, used: Counter[str]) -> bool:
        return can_add(loop, used, self.resources)

    def take(self, loop: CombatLoop, used: Counter[str]) -> None:
        used.update(loop.resources)


def validate_plan(network: NetworkDefinition, damaged: NetworkState,
                  affected: tuple[str, ...],
                  plan: Mapping[str, CombatLoop | None]) -> bool:
    assignments = damaged.assignment_map()
    if set(plan) != set(affected):
        return False
    assignments.update(plan)
    loops = [loop for loop in assignments.values() if loop is not None]
    prepared = damaged.prepared_resources | frozenset(
        rid for loop in loops for rid in loop.resources)
    info_ids = {edge.edge_id for edge in network.allowed_edges
                if edge.relation in INFO_RELATIONS}
    configured = damaged.configured_info_edges | frozenset(
        eid for loop in loops for eid in loop.edge_ids if eid in info_ids)
    state = replace(damaged, assignments=tuple(sorted(assignments.items())),
                    prepared_resources=prepared, configured_info_edges=configured,
                    staged_bindings=frozenset(), released_bindings=frozenset(),
                    pending_loops=())
    check = validate_configuration(network, state)
    return check.is_legal and all(check.target_operational[tid]
                                  for tid, loop in plan.items() if loop is not None)


class AssignmentContext:
    """Constraint state shared by independent A and B problem objects."""

    def __init__(self, network: NetworkDefinition, damaged: NetworkState,
                 affected: tuple[str, ...]):
        self.network = network
        self.damaged = damaged
        self.affected = affected
        self.resources = {node.node_id: node for node in network.nodes
                          if isinstance(node, ResourceNode)}
        self.used_base = unaffected_usage(damaged, affected)
        self.ledger = CapacityLedger(self.resources, self.used_base)

    def candidate_is_available(self, loop: CombatLoop) -> bool:
        return candidate_is_available(loop, self.damaged,
                                      self.resources, self.used_base)

    def feasible(self, loop: CombatLoop, used: Counter[str]) -> bool:
        return self.ledger.can_add(loop, used)

    def take(self, loop: CombatLoop, used: Counter[str]) -> None:
        self.ledger.take(loop, used)

    def available_usage(self) -> Counter[str]:
        return self.ledger.available_usage()

    def check(self, plan: Mapping[str, CombatLoop | None]) -> bool:
        return validate_plan(self.network, self.damaged, self.affected, plan)
