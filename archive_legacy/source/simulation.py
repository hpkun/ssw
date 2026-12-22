"""故障与顺序配置操作的离散状态仿真。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from .disturbances import FaultEvent, apply_fault
from .models import NetworkDefinition, NetworkState
from .operations import (OperationEvent, OperationRequest, apply_operation,
                         prepare_operation)
from .parameters import ModelParameters
from .validation import validate_configuration


@dataclass(frozen=True)
class StateSnapshot:
    time: float
    state: NetworkState
    cause: str
    event_id: str | None = None


@dataclass(frozen=True)
class SimulationTrace:
    network: NetworkDefinition
    parameters: ModelParameters
    initial_state: NetworkState
    snapshots: tuple[StateSnapshot, ...]
    faults: tuple[FaultEvent, ...]
    operations: tuple[OperationEvent, ...]

    @property
    def final_state(self) -> NetworkState:
        return self.snapshots[-1].state

    def state_at(self, time: float) -> NetworkState:
        if time < self.initial_state.time:
            raise ValueError("time precedes the simulation")
        return next(snapshot.state for snapshot in reversed(self.snapshots)
                    if snapshot.time <= time)


def simulate(network: NetworkDefinition, initial_state: NetworkState,
             faults: Iterable[FaultEvent] = (),
             operations: Iterable[OperationRequest] = (),
             params: ModelParameters | None = None) -> SimulationTrace:
    """按故障时间再按操作顺序执行；每项操作在生效时才改变状态。"""
    if params is None:
        raise ValueError("simulate requires the network's explicit ModelParameters")
    if not validate_configuration(network, initial_state).is_legal:
        raise ValueError("illegal initial configuration")
    snapshots = [StateSnapshot(initial_state.time, initial_state, "INITIAL")]
    state = initial_state
    fault_log = []
    for fault in sorted(tuple(faults), key=lambda event: (event.time, event.event_id)):
        state = apply_fault(network, state, fault)
        fault_log.append(fault)
        snapshots.append(StateSnapshot(state.time, state, "FAULT", fault.event_id))
    operation_log = []
    for index, request in enumerate(operations, 1):
        # 本章的顺序模型先施加外部扰动、再执行配置操作；禁止把本应
        # 在扰动前开始的操作静默推迟到最后一次故障之后。
        if request.start_time is not None and request.start_time < state.time:
            raise ValueError("operation start precedes the completed fault phase")
        event = prepare_operation(network, state, request, params, f"OP{index:04d}")
        if event.start_time > state.time:
            state = replace(state, time=event.start_time)
            snapshots.append(StateSnapshot(state.time, state, "WAIT", event.event_id))
        # 在等待区间仍返回操作前配置；完整循环仅在 TASK_BIND 生效时切换。
        state, completed = apply_operation(network, state, event)
        operation_log.append(completed)
        snapshots.append(StateSnapshot(state.time, state, "OPERATION", event.event_id))
    return SimulationTrace(network, params, initial_state, tuple(snapshots),
                           tuple(fault_log), tuple(operation_log))
