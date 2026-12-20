"""Execute a proposed assignment through the shared operation and time model."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.models import INFO_RELATIONS, CombatLoop, GeneratedNetwork, NetworkState
from ssw.operations import OperationRequest, apply_operation, prepare_operation
from ssw.simulation import SimulationTrace, StateSnapshot
from ssw.validation import validate_configuration


@dataclass(frozen=True)
class PlanExecution:
    trace: SimulationTrace
    plan_completed: bool
    recovery_completed: bool
    any_recovery: bool
    deadline_reached: bool
    full_effectiveness_recovery: bool
    final_effectiveness: float
    status: str
    nonmonotone_event_ids: tuple[str, ...]


def _requests(bundle: GeneratedNetwork, damaged_state: NetworkState,
              affected: tuple[str, ...],
              plan: Mapping[str, CombatLoop | None]) -> tuple[OperationRequest, ...]:
    network = bundle.network
    initial = bundle.initial_state.assignment_map()
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    before = evaluate_network(network, bundle.initial_state)
    after = evaluate_network(network, damaged_state)
    order = sorted(affected,
                   key=lambda tid: (-(before.target_effectiveness[tid]
                                      - after.target_effectiveness[tid]), tid))
    if plan and set(plan) != set(affected):
        raise ValueError("recovery plan must cover every affected target")
    selected = {tid: plan[tid] for tid in order if tid in plan}
    requests: list[OperationRequest] = []
    for tid in order:
        if tid not in selected:
            continue
        new = selected[tid]
        old = initial[tid]
        assert old is not None
        for rid in old.resources:
            if new is None or rid not in new.resources:
                requests.append(OperationRequest("TASK_UNBIND", tid, resource_id=rid))
    activated: set[str] = set()
    enabled: set[str] = set()
    for tid in order:
        new = selected.get(tid)
        if new is None:
            continue
        old = initial[tid]
        assert old is not None
        for rid in new.resources:
            if rid not in damaged_state.prepared_resources and rid not in activated:
                requests.append(OperationRequest("RESOURCE_ACTIVATE", rid))
                activated.add(rid)
        for eid in new.edge_ids:
            if (edges[eid].relation in INFO_RELATIONS
                    and eid not in damaged_state.configured_info_edges
                    and eid not in enabled):
                requests.append(OperationRequest("LINK_ENABLE", eid))
                enabled.add(eid)
        for rid in new.resources:
            if rid not in old.resources:
                requests.append(OperationRequest("TASK_BIND", tid, new, rid))
        requests.append(OperationRequest("TASK_BIND", tid, new))
    return tuple(requests)


def execute_plan(bundle: GeneratedNetwork, faults: tuple[FaultEvent, ...],
                 damaged_state: NetworkState, affected: tuple[str, ...],
                 plan: Mapping[str, CombatLoop | None], *, horizon: float = 30.0
                 ) -> PlanExecution:
    """Apply faults and operations; keep third-chapter evaluation outside this module."""
    network, params = bundle.network, bundle.parameters
    state = bundle.initial_state
    snapshots = [StateSnapshot(state.time, state, "INITIAL")]
    for fault in faults:
        state = apply_fault(network, state, fault)
        snapshots.append(StateSnapshot(state.time, state, "FAULT", fault.event_id))
    operations = []
    stopped = False
    p0 = evaluate_network(network, bundle.initial_state).network_effectiveness
    pd = evaluate_network(network, damaged_state).network_effectiveness
    previous_p = pd
    nonmonotone = []
    for index, request in enumerate(_requests(bundle, damaged_state, affected, plan), 1):
        event = prepare_operation(network, state, request, params, f"OP{index:05d}")
        if (request.operation_type == "TASK_UNBIND"
                and request.object_id in affected):
            event = replace(event, cost=0.0)
        if event.effective_time > damaged_state.time + horizon:
            stopped = True
            break
        if event.start_time > state.time:
            state = replace(state, time=event.start_time)
            snapshots.append(StateSnapshot(state.time, state, "WAIT", event.event_id))
        state, applied = apply_operation(network, state, event)
        operations.append(applied)
        snapshots.append(StateSnapshot(state.time, state, "OPERATION", event.event_id))
        current_p = evaluate_network(network, state).network_effectiveness
        if current_p < previous_p - 1e-12:
            nonmonotone.append(event.event_id)
        previous_p = current_p
    trace = SimulationTrace(network, params, bundle.initial_state, tuple(snapshots),
                            faults, tuple(operations))
    final = evaluate_network(network, trace.final_state).network_effectiveness
    valid = validate_configuration(network, trace.final_state)
    recovered = all(valid.target_operational[tid] for tid in affected)
    any_recovery = final > pd + 1e-12
    status = ("NO_EFFECT" if p0 <= pd + 1e-12 else
              "WINDOW_LIMITED" if stopped else
              "VALID" if any_recovery else "NO_RECOVERY")
    return PlanExecution(trace, not stopped, recovered, any_recovery,
                         stopped, final >= p0 - 1e-12, final, status,
                         tuple(nonmonotone))
