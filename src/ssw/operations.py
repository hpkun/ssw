"""五类顺序配置操作、逐项绑定与完整循环原子生效。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

from .loops import loop_is_candidate
from .models import (INFO_RELATIONS, CombatLoop, NetworkDefinition,
                     NetworkState, ResourceNode)
from .parameters import ModelParameters
from .topology import information_link_enable_cost
from .validation import validate_configuration

OperationType = Literal["RESOURCE_ACTIVATE", "TASK_BIND", "TASK_UNBIND",
                        "LINK_ENABLE", "LINK_DISABLE"]


@dataclass(frozen=True)
class OperationRequest:
    operation_type: OperationType
    object_id: str
    loop: CombatLoop | None = None
    resource_id: str | None = None
    start_time: float | None = None

    def __post_init__(self) -> None:
        if (self.operation_type not in ("RESOURCE_ACTIVATE", "TASK_BIND", "TASK_UNBIND",
                                        "LINK_ENABLE", "LINK_DISABLE")
                or not self.object_id):
            raise ValueError("invalid operation request")
        if self.start_time is not None and (not isfinite(self.start_time) or self.start_time < 0):
            raise ValueError("invalid requested start time")
        if self.operation_type == "TASK_BIND":
            if self.loop is None:
                raise ValueError("TASK_BIND requires the intended complete loop")
        elif self.loop is not None:
            raise ValueError("only TASK_BIND may carry a new loop")
        if self.operation_type == "TASK_UNBIND" and not self.resource_id:
            raise ValueError("TASK_UNBIND must identify one resource binding")
        if self.operation_type not in ("TASK_BIND", "TASK_UNBIND") and self.resource_id is not None:
            raise ValueError("resource_id belongs only to task relation operations")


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
    resource_id: str | None = None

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


def _candidate_ready(network: NetworkDefinition, state: NetworkState,
                     target_id: str, loop: CombatLoop) -> bool:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    bound = state.active_bindings()
    if any((target_id, rid) not in bound or rid not in state.available_nodes
           or rid not in state.prepared_resources for rid in loop.resources):
        return False
    return all(eid in state.available_edges
               and edges[eid].source in state.available_nodes
               and edges[eid].target in state.available_nodes
               and (edges[eid].relation not in INFO_RELATIONS
                    or eid in state.configured_info_edges)
               for eid in loop.edge_ids)


def _can_commit(network: NetworkDefinition, state: NetworkState,
                target_id: str, loop: CombatLoop) -> bool:
    old = state.assignment_map()[target_id]
    old_only = set(old.resources) - set(loop.resources) if old is not None else set()
    bound = state.active_bindings()
    return (_candidate_ready(network, state, target_id, loop)
            and all((target_id, rid) not in bound for rid in old_only))


def _cost_and_duration(network: NetworkDefinition, state: NetworkState,
                       request: OperationRequest, params: ModelParameters
                       ) -> tuple[float, float, bool]:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    kind, obj, rid = request.operation_type, request.object_id, request.resource_id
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
            cost = information_link_enable_cost(edge, params)
        else:
            healthy = (obj in state.available_edges and edge.source in state.available_nodes
                       and edge.target in state.available_nodes)
            cost = params.link_disable_gamma * spec.base_link_cost if healthy else 0.0
        return cost if needed else 0.0, params.link_duration if needed else 0.0, needed
    assignments = state.assignment_map()
    if obj not in assignments:
        raise ValueError("unknown target")
    if kind == "TASK_UNBIND":
        node = nodes.get(rid)
        if not isinstance(node, ResourceNode):
            raise ValueError("TASK_UNBIND requires one resource node")
        needed = (obj, rid) in state.active_bindings()
        healthy = rid in state.available_nodes
        return (node.unbind_cost if needed and healthy else 0.0,
                params.assignment_duration if needed else 0.0, needed)
    loop = request.loop
    if loop is None or loop.target_id != obj or not loop_is_candidate(network, loop):
        raise ValueError("TASK_BIND requires a candidate loop for its target")
    pending = dict(state.pending_loops).get(obj)
    if pending is not None and pending != loop:
        raise ValueError("a different loop is already pending for this target")
    if rid is None:
        if not _can_commit(network, state, obj, loop):
            raise ValueError("complete loop is not ready for atomic commitment")
        needed = assignments[obj] != loop or pending is not None
        # 逐资源 TASK_BIND 已各自计时；完整循环提交仅切换 X(t)。
        return 0.0, 0.0, needed
    node = nodes.get(rid)
    if (not isinstance(node, ResourceNode) or rid not in loop.resources
            or rid not in state.available_nodes or rid not in state.prepared_resources):
        raise ValueError("new binding requires a healthy prepared resource in the loop")
    needed = (obj, rid) not in state.active_bindings()
    return (node.bind_cost if needed else 0.0,
            params.assignment_duration if needed else 0.0, needed)


def prepare_operation(network: NetworkDefinition, state: NetworkState,
                      request: OperationRequest, params: ModelParameters,
                      event_id: str) -> OperationEvent:
    start = max(state.time, state.time if request.start_time is None else request.start_time)
    cost, duration, needed = _cost_and_duration(network, state, request, params)
    return OperationEvent(event_id, request.operation_type, request.object_id,
                          start, duration, start + duration, cost,
                          "PENDING" if needed else "SKIPPED", request.loop,
                          request.resource_id)


def _finish_pending(network: NetworkDefinition, state: NetworkState,
                    target_id: str) -> NetworkState:
    pending = dict(state.pending_loops)
    loop = pending.get(target_id)
    if loop is None or not _can_commit(network, state, target_id, loop):
        return state
    assignments = state.assignment_map()
    assignments[target_id] = loop
    pending.pop(target_id)
    return replace(
        state, assignments=tuple(assignments.items()),
        pending_loops=tuple(pending.items()),
        staged_bindings=frozenset((tid, rid) for tid, rid in state.staged_bindings
                                   if tid != target_id),
        released_bindings=frozenset((tid, rid) for tid, rid in state.released_bindings
                                     if tid != target_id),
    )


def apply_operation(network: NetworkDefinition, state: NetworkState,
                    event: OperationEvent) -> tuple[NetworkState, OperationEvent]:
    if event.start_time < state.time:
        raise ValueError("operation starts before current state")
    if event.status == "SKIPPED":
        return replace(state, time=event.effective_time), event
    if event.status != "PENDING":
        raise ValueError("operation must be pending")
    kind, obj, rid = event.operation_type, event.object_id, event.resource_id
    updated = replace(state, time=event.effective_time)
    if kind == "RESOURCE_ACTIVATE":
        updated = replace(updated, prepared_resources=updated.prepared_resources | {obj})
    elif kind == "LINK_ENABLE":
        updated = replace(updated, configured_info_edges=updated.configured_info_edges | {obj})
    elif kind == "LINK_DISABLE":
        updated = replace(updated, configured_info_edges=updated.configured_info_edges - {obj})
    elif kind == "TASK_UNBIND":
        pair = (obj, rid)
        if pair in updated.staged_bindings:
            updated = replace(updated, staged_bindings=updated.staged_bindings - {pair})
        else:
            updated = replace(updated, released_bindings=updated.released_bindings | {pair})
        old = updated.assigned_loop(obj)
        if old is not None and obj not in dict(updated.pending_loops) and not any(
                (obj, old_rid) in updated.active_bindings() for old_rid in old.resources):
            assignments = updated.assignment_map()
            assignments[obj] = None
            updated = replace(updated, assignments=tuple(assignments.items()),
                              released_bindings=frozenset(
                                  pair for pair in updated.released_bindings if pair[0] != obj))
    else:
        pending = dict(updated.pending_loops)
        pending[obj] = event.loop
        staged = updated.staged_bindings
        if rid is not None:
            staged = staged | {(obj, rid)}
        updated = replace(updated, pending_loops=tuple(pending.items()),
                          staged_bindings=staged)
    if kind in ("LINK_ENABLE", "TASK_UNBIND", "TASK_BIND"):
        for tid, _ in tuple(updated.pending_loops):
            updated = _finish_pending(network, updated, tid)
    check = validate_configuration(network, updated)
    if not check.is_legal:
        raise ValueError(f"operation would produce illegal configuration: {check.violations}")
    if kind == "TASK_BIND" and obj not in dict(updated.pending_loops):
        if not check.target_operational[obj]:
            raise ValueError("committed loop is not operational")
    return updated, replace(event, status="APPLIED")


def summarize_costs(events: tuple[OperationEvent, ...]) -> CostBreakdown:
    applied = tuple(event for event in events if event.status == "APPLIED")
    resource = sum(event.cost for event in applied if event.operation_type == "RESOURCE_ACTIVATE")
    assignment = sum(event.cost for event in applied
                     if event.operation_type in ("TASK_BIND", "TASK_UNBIND"))
    communication = sum(event.cost for event in applied
                        if event.operation_type in ("LINK_ENABLE", "LINK_DISABLE"))
    return CostBreakdown(resource, assignment, communication)
