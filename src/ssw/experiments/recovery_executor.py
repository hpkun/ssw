"""将算法配置统一转为顺序操作，按实际生效事件记录效能。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from ssw.effectiveness import evaluate_network
from ssw.evaluation import ReconstructionEvaluation, evaluate_reconstruction
from ssw.models import INFO_RELATIONS, CombatLoop, GeneratedNetwork, NetworkState
from ssw.operations import (OperationRequest, apply_operation, prepare_operation)
from ssw.simulation import SimulationTrace, StateSnapshot
from ssw.validation import validate_configuration

from .scenarios import CaseScenario


@dataclass(frozen=True)
class RecoveryRun:
    trace: SimulationTrace
    evaluation: ReconstructionEvaluation | None
    plan_completed: bool
    recovery_completed: bool
    any_recovery: bool
    deadline_reached: bool
    full_effectiveness_recovery: bool
    status: str
    nonmonotone_event_ids: tuple[str, ...]
    exclusion_reason: str | None = None


def _requests(bundle: GeneratedNetwork, scenario: CaseScenario,
              plan: Mapping[str, CombatLoop | None]) -> tuple[OperationRequest, ...]:
    network = bundle.network
    initial = bundle.initial_state.assignment_map()
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    before = evaluate_network(network, bundle.initial_state)
    after = evaluate_network(network, scenario.damaged_state)
    order = sorted(scenario.affected,
                   key=lambda tid: (-(before.target_effectiveness[tid]
                                      - after.target_effectiveness[tid]), tid))
    selected = {tid: plan.get(tid) for tid in order if plan.get(tid) is not None}
    requests: list[OperationRequest] = []
    # 所有受损旧绑定先释放，防止跨目标顺序导致暂时超额占用。
    for tid in order:
        new = selected.get(tid)
        if new is None:
            continue
        old = initial[tid]
        assert old is not None
        for rid in old.resources:
            if rid not in new.resources:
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
            if rid not in scenario.damaged_state.prepared_resources and rid not in activated:
                requests.append(OperationRequest("RESOURCE_ACTIVATE", rid))
                activated.add(rid)
        for eid in new.edge_ids:
            if (edges[eid].relation in INFO_RELATIONS
                    and eid not in scenario.damaged_state.configured_info_edges
                    and eid not in enabled):
                requests.append(OperationRequest("LINK_ENABLE", eid))
                enabled.add(eid)
        for rid in new.resources:
            if rid not in old.resources:
                requests.append(OperationRequest("TASK_BIND", tid, new, rid))
        requests.append(OperationRequest("TASK_BIND", tid, new))
    return tuple(requests)


def execute_recovery(bundle: GeneratedNetwork, scenario: CaseScenario,
                     plan: Mapping[str, CombatLoop | None], *, horizon: float = 30.0
                     ) -> RecoveryRun:
    """在统一观察窗内执行；窗口外操作不计成本，也不提前贡献效能。"""
    network, params = bundle.network, bundle.parameters
    faults = scenario.faults
    state = bundle.initial_state
    snapshots = [StateSnapshot(state.time, state, "INITIAL")]
    from ssw.disturbances import apply_fault
    for fault in faults:
        state = apply_fault(network, state, fault)
        snapshots.append(StateSnapshot(state.time, state, "FAULT", fault.event_id))
    operations = []
    stopped = False
    previous_p = scenario.pd
    nonmonotone = []
    for index, request in enumerate(_requests(bundle, scenario, plan), 1):
        event = prepare_operation(network, state, request, params, f"OP{index:05d}")
        if (request.operation_type == "TASK_UNBIND"
                and request.object_id in scenario.affected):
            # 旧循环已由外部扰动失效；清理残余绑定不收健康解绑成本。
            event = replace(event, cost=0.0)
        if event.effective_time > scenario.damaged_state.time + horizon:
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
    recovered = all(valid.target_operational[tid] for tid in scenario.affected)
    any_recovery = final > scenario.pd + 1e-12
    if scenario.p0 <= scenario.pd + 1e-12:
        status, evaluation, reason = "NO_EFFECT", None, "P0 <= Pd"
    else:
        try:
            evaluation = evaluate_reconstruction(network, trace, params,
                                                 observation_window=horizon)
            status = "VALID" if any_recovery else "NO_RECOVERY"
            reason = None
        except ValueError as exc:
            evaluation, status, reason = None, "OUT_OF_BASELINE", str(exc)
    return RecoveryRun(trace, evaluation, not stopped, recovered, any_recovery,
                       stopped, final >= scenario.p0 - 1e-12, status,
                       tuple(nonmonotone), reason)
