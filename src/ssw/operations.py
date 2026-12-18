"""顺序配置操作、原子循环切换与三类成本。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

from .loops import loop_is_candidate
from .models import (INFO_RELATIONS, CombatLoop, NetworkDefinition,
                     NetworkState, ResourceNode)
from .parameters import ModelParameters
from .validation import loop_is_operational, validate_configuration

OperationType = Literal["RESOURCE_ACTIVATE", "TASK_BIND", "TASK_UNBIND",
                        "LINK_ENABLE", "LINK_DISABLE"]


@dataclass(frozen=True)
class OperationRequest:
    operation_type: OperationType
    object_id: str
    loop: CombatLoop | None = None
    start_time: float | None = None

    def __post_init__(self) -> None:
        if self.operation_type not in ("RESOURCE_ACTIVATE", "TASK_BIND", "TASK_UNBIND",
                                       "LINK_ENABLE", "LINK_DISABLE") or not self.object_id:
            raise ValueError("invalid operation request")
        if self.start_time is not None and (not isfinite(self.start_time) or self.start_time < 0):
            raise ValueError("invalid requested start time")
        if (self.operation_type == "TASK_BIND") != (self.loop is not None):
            raise ValueError("TASK_BIND alone requires a loop")


@dataclass(frozen=True)
class OperationEvent:
    event_id: str
    operation_type: OperationType
    object_id: str
    start_time: float
    duration: float
    effective_time: float
    cost: float
    status: Literal["PENDING", "APPLIED", "SKIPPED"]
    loop: CombatLoop | None = None

    def __post_init__(self) -> None:
        if (not self.event_id or not self.object_id
                or self.status not in ("PENDING", "APPLIED", "SKIPPED")
                or any(not isfinite(value) or value < 0 for value in (
                    self.start_time, self.duration, self.effective_time, self.cost))
                or self.effective_time != self.start_time + self.duration):
            raise ValueError("inconsistent operation time/cost")


@dataclass(frozen=True)
class CostBreakdown:
    resource_activation: float
    task_assignment: float
    communication_links: float

    @property
    def total(self) -> float:
        return self.resource_activation + self.task_assignment + self.communication_links


def _cost_and_duration(network: NetworkDefinition, state: NetworkState,
                       request: OperationRequest, params: ModelParameters
                       ) -> tuple[float, float, bool]:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    kind = request.operation_type
    obj = request.object_id
    if kind == "RESOURCE_ACTIVATE":
        node = nodes.get(obj)
        if not isinstance(node, ResourceNode) or obj not in state.available_nodes:
            raise ValueError("resource activation requires a healthy resource")
        needed = obj not in state.prepared_resources
        return (node.activation_cost if needed else 0.0,
                params.activation_duration if needed else 0.0, needed)
    if kind in ("LINK_ENABLE", "LINK_DISABLE"):
        edge = edges.get(obj)
        if edge is None or edge.relation not in INFO_RELATIONS:
            raise ValueError("communication operation requires candidate information edge")
        configured = obj in state.configured_info_edges
        needed = not configured if kind == "LINK_ENABLE" else configured
        if kind == "LINK_ENABLE" and (obj not in state.available_edges
                or edge.source not in state.available_nodes
                or edge.target not in state.available_nodes):
            raise ValueError("cannot enable a damaged connection")
        spec = params.relation(edge.relation)
        if kind == "LINK_ENABLE":
            cost = spec.base_link_cost * (1 + params.link_distance_beta
                                          * edge.distance / spec.max_distance)
        else:
            healthy = (obj in state.available_edges and edge.source in state.available_nodes
                       and edge.target in state.available_nodes)
            cost = params.link_disable_gamma * spec.base_link_cost if healthy else 0.0
        return cost if needed else 0.0, params.link_duration if needed else 0.0, needed
    assignments = state.assignment_map()
    if obj not in assignments:
        raise ValueError("unknown target")
    old = assignments[obj]
    if kind == "TASK_UNBIND":
        if old is None:
            return 0.0, 0.0, False
        healthy = loop_is_operational(network, state, old)
        cost = sum(nodes[rid].unbind_cost for rid in old.resources) if healthy else 0.0
        return cost, params.assignment_duration, True
    new = request.loop
    if new is None or new.target_id != obj or not loop_is_candidate(network, new):
        raise ValueError("TASK_BIND requires a candidate loop for its target")
    if old == new:
        return 0.0, 0.0, False
    if any(rid not in state.available_nodes or rid not in state.prepared_resources
           for rid in new.resources):
        raise ValueError("new loop resources must be healthy and prepared")
    edge_map = {edge.edge_id: edge for edge in network.allowed_edges}
    if any(edge_id not in state.available_edges or
           (edge_map[edge_id].relation in INFO_RELATIONS
            and edge_id not in state.configured_info_edges)
           for edge_id in new.edge_ids):
        raise ValueError("new loop needs healthy and configured information edges")
    old_resources = set(old.resources) if old is not None else set()
    new_resources = set(new.resources)
    cost = sum(nodes[rid].bind_cost for rid in new_resources - old_resources)
    if old is not None and loop_is_operational(network, state, old):
        cost += sum(nodes[rid].unbind_cost for rid in old_resources - new_resources)
    return cost, params.assignment_duration, True


def prepare_operation(network: NetworkDefinition, state: NetworkState,
                      request: OperationRequest, params: ModelParameters,
                      event_id: str) -> OperationEvent:
    start = max(state.time, request.start_time or state.time)
    cost, duration, needed = _cost_and_duration(network, state, request, params)
    return OperationEvent(event_id, request.operation_type, request.object_id,
                          start, duration, start + duration, cost,
                          "PENDING" if needed else "SKIPPED", request.loop)


def apply_operation(network: NetworkDefinition, state: NetworkState,
                    event: OperationEvent) -> tuple[NetworkState, OperationEvent]:
    if event.start_time < state.time:
        raise ValueError("operation starts before current state")
    if event.status == "SKIPPED":
        return replace(state, time=event.effective_time), event
    if event.status != "PENDING":
        raise ValueError("operation must be pending")
    kind, obj = event.operation_type, event.object_id
    updated = replace(state, time=event.effective_time)
    if kind == "RESOURCE_ACTIVATE":
        updated = replace(updated, prepared_resources=updated.prepared_resources | {obj})
    elif kind == "LINK_ENABLE":
        updated = replace(updated, configured_info_edges=updated.configured_info_edges | {obj})
    elif kind == "LINK_DISABLE":
        updated = replace(updated, configured_info_edges=updated.configured_info_edges - {obj})
    else:
        assignments = updated.assignment_map()
        assignments[obj] = event.loop if kind == "TASK_BIND" else None
        updated = replace(updated, assignments=tuple(assignments.items()))
    check = validate_configuration(network, updated)
    if not check.is_legal:
        raise ValueError(f"operation would produce illegal configuration: {check.violations}")
    if kind == "TASK_BIND" and not check.target_operational[obj]:
        raise ValueError("new loop is not operational at effective time")
    return updated, replace(event, status="APPLIED")


def summarize_costs(events: tuple[OperationEvent, ...]) -> CostBreakdown:
    resource = sum(event.cost for event in events if event.operation_type == "RESOURCE_ACTIVATE")
    assignment = sum(event.cost for event in events
                     if event.operation_type in ("TASK_BIND", "TASK_UNBIND"))
    communication = sum(event.cost for event in events
                        if event.operation_type in ("LINK_ENABLE", "LINK_DISABLE"))
    return CostBreakdown(resource, assignment, communication)
