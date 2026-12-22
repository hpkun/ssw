"""32 节点环境的同刻扰动、主动操作和分段恒定时间线。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from .air_defense import (Environment, State, TaskPath, network_effectiveness,
                          path_edges, task_effectiveness, validate_configuration)


@dataclass(frozen=True)
class Fault:
    object_id: str
    time_s: float


@dataclass(frozen=True)
class Operation:
    kind: str
    object_id: str
    task_id: str | None
    time_s: float
    duration_s: float
    cost: float
    path: TaskPath | None = None


@dataclass(frozen=True)
class Snapshot:
    time_s: float
    state: State
    cause: str
    P: float


@dataclass(frozen=True)
class Trace:
    before: State
    damaged: State
    final: State
    faults: tuple[Fault, ...]
    operations: tuple[Operation, ...]
    snapshots: tuple[Snapshot, ...]
    plan_valid: bool
    completed: bool


def apply_faults(env: Environment, state: State,
                 faults: tuple[Fault, ...]) -> State:
    """先在同一扰动前快照校验全部对象，再同时施加故障。"""
    if not faults:
        raise ValueError("at least one fault required")
    if len({fault.time_s for fault in faults}) != 1:
        raise ValueError("compound faults must occur at one time")
    if len({fault.object_id for fault in faults}) != len(faults):
        raise ValueError("duplicate fault object")
    nodes = env.node_map()
    edges = env.edge_map()
    failed_nodes: set[str] = set()
    failed_edges: set[str] = set()
    for fault in faults:
        if fault.object_id in nodes:
            if nodes[fault.object_id].kind not in "SDI":
                raise ValueError(f"target node fault forbidden: {fault.object_id}")
            if fault.object_id not in state.available_nodes:
                raise ValueError(f"fault object is not currently active: {fault.object_id}")
            failed_nodes.add(fault.object_id)
        elif fault.object_id in edges:
            edge = edges[fault.object_id]
            if (edge.relation != "SD" or
                    fault.object_id not in state.available_edges or
                    fault.object_id not in state.active_edges or
                    edge.source not in state.available_nodes or
                    edge.target not in state.available_nodes):
                raise ValueError(f"fault object is not currently active SD edge: {fault.object_id}")
            failed_edges.add(fault.object_id)
        else:
            raise ValueError(f"unknown fault object: {fault.object_id}")
    if len(faults) > 2 or (len(faults) == 2 and
                           (len(failed_nodes) != 1 or len(failed_edges) != 1)):
        raise ValueError("compound fault requires one D node and one SD edge")
    if failed_nodes:
        node_id = next(iter(failed_nodes))
        if failed_edges and (nodes[node_id].kind != "D" or
                             node_id in (edges[next(iter(failed_edges))].source,
                                         edges[next(iter(failed_edges))].target)):
            raise ValueError("compound fault objects are not independent")
    return replace(state, time_s=faults[0].time_s,
                   available_nodes=state.available_nodes - failed_nodes,
                   available_edges=state.available_edges - failed_edges)


def affected_tasks(env: Environment, before: State, damaged: State) -> tuple[str, ...]:
    return tuple(task.task_id for task in env.tasks
                 if task_effectiveness(env, before, task.task_id) >
                 task_effectiveness(env, damaged, task.task_id) + 1e-12)


def proposed_state(env: Environment, damaged: State,
                   plan: Mapping[str, TaskPath | None]) -> State:
    assignments = damaged.assignment_map()
    for task_id in affected_tasks(env, env.initial_state, damaged):
        assignments[task_id] = None
    assignments.update(plan)
    active = set(damaged.active_edges)
    prepared = set(damaged.prepared_resources)
    for task_id, path in plan.items():
        if path is None:
            continue
        task = env.task_map()[task_id]
        active.update(path_edges(path, task))
        prepared.update(path.resources)
    return replace(damaged, assignments=tuple(sorted(assignments.items())),
                   active_edges=frozenset(active),
                   prepared_resources=frozenset(prepared))


def execute_plan(env: Environment, faults: tuple[Fault, ...],
                 plan: Mapping[str, TaskPath | None], *,
                 horizon_s: float = 30.0) -> Trace:
    """先认证完整联合方案，再按资源、连接和任务关系顺序执行。"""
    damaged = apply_faults(env, env.initial_state, faults)
    affected = set(affected_tasks(env, env.initial_state, damaged))
    if not set(plan) <= affected:
        raise ValueError("plan may only reconfigure affected tasks")
    proposed = proposed_state(env, damaged, plan)
    valid = validate_configuration(env, proposed).valid
    if not valid:
        raise ValueError("illegal joint reconstruction plan")
    state = damaged
    snapshots = [Snapshot(damaged.time_s, damaged, "FAULT",
                          network_effectiveness(env, damaged))]
    operations: list[Operation] = []
    clock = damaged.time_s
    activation_duration, bind_duration, link_duration = env.operation_durations_s
    bind_cost, unbind_cost, link_cost = env.operation_costs
    nodes = env.node_map()

    def commit(kind: str, object_id: str, task_id: str | None,
               duration: float, cost: float, next_state: State,
               path: TaskPath | None = None) -> None:
        nonlocal clock, state
        clock += duration
        if clock > damaged.time_s + horizon_s + 1e-12:
            return
        state = replace(next_state, time_s=clock)
        operations.append(Operation(kind, object_id, task_id, clock, duration, cost, path))
        snapshots.append(Snapshot(clock, state, "OPERATION",
                                  network_effectiveness(env, state)))

    initial = damaged.assignment_map()
    for task_id in sorted(plan):
        new = plan[task_id]
        old = initial[task_id]
        if new == old:
            continue
        if new is not None:
            for rid in new.resources:
                if rid not in state.prepared_resources:
                    commit("RESOURCE_ACTIVATE", rid, task_id, activation_duration,
                           nodes[rid].activation_cost,
                           replace(state, prepared_resources=state.prepared_resources | {rid}))
            sd_edge = path_edges(new, env.task_map()[task_id])[1]
            if sd_edge not in state.active_edges:
                commit("SD_LINK_ENABLE", sd_edge, task_id, link_duration, link_cost,
                       replace(state, active_edges=state.active_edges | {sd_edge}))
        if old is not None:
            for rid_old, rid_new in zip(old.resources,
                                        new.resources if new is not None else (None,) * 3):
                if rid_old != rid_new:
                    # 外部故障造成的资源失效不产生主动解绑收费。
                    cost = unbind_cost if rid_old in damaged.available_nodes else 0.0
                    commit("TASK_UNBIND", rid_old, task_id, bind_duration, cost, state)
        if new is not None:
            for rid_old, rid_new in zip(old.resources if old else (None,) * 3,
                                        new.resources):
                if rid_old != rid_new:
                    commit("TASK_BIND", rid_new, task_id, bind_duration, bind_cost, state)
        updated = state.assignment_map()
        updated[task_id] = new
        commit("TASK_SWITCH", task_id, task_id, 0.0, 0.0,
               replace(state, assignments=tuple(sorted(updated.items()))), new)
        if old is not None:
            old_sd = path_edges(old, env.task_map()[task_id])[1]
            still_used = any(
                current is not None and
                path_edges(current, env.task_map()[tid])[1] == old_sd and
                task_effectiveness(env, state, tid) > 0
                for tid, current in state.assignments)
            if (not still_used and old_sd in state.active_edges and
                    old_sd in state.available_edges):
                commit("SD_LINK_DISABLE", old_sd, task_id, link_duration, link_cost,
                       replace(state, active_edges=state.active_edges - {old_sd}))
    snapshots.append(Snapshot(damaged.time_s + horizon_s,
                              replace(state, time_s=damaged.time_s + horizon_s),
                              "HORIZON", network_effectiveness(env, state)))
    return Trace(env.initial_state, damaged, state, faults, tuple(operations),
                 tuple(snapshots), valid,
                 clock <= damaged.time_s + horizon_s + 1e-12)
