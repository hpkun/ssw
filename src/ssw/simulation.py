"""全局配置差分的串行离散事件执行和分段恒定效能轨迹。"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

from .constraints import validate_configuration
from .disturbances import apply_faults
from .effectiveness import network_effectiveness
from .models import Environment, Fault, OperationEvent, Snapshot, State, TaskPath, Trace
from .reconstruction.plans import GlobalPlan, proposed_state
from .topology import path_edges


def _operations(env: Environment, damaged: State, plan: GlobalPlan
                ) -> list[tuple[str, str, tuple[str, ...], float, float, TaskPath | None]]:
    old, new = damaged.assignment_map(), plan.assignment_map()
    changed = tuple(sorted(tid for tid in new if new[tid] != old[tid]))
    if not changed:
        return []
    nodes = env.node_map()
    activation_s, bind_s, link_s = env.operation_durations_s
    bind_cost, unbind_cost, link_cost = env.operation_costs
    events = []
    required_resources = {rid for tid in changed if new[tid] is not None
                          for rid in new[tid].resources}
    for rid in sorted(required_resources - damaged.prepared_resources):
        related = tuple(tid for tid in changed if new[tid] is not None and
                        rid in new[tid].resources)
        events.append(("RESOURCE_ACTIVATE", rid, related, activation_s,
                       nodes[rid].activation_cost, None))
    required_sd = {path_edges(path, env.task_map()[tid])[1]
                   for tid, path in new.items() if path is not None}
    for edge in sorted(required_sd - damaged.active_edges):
        related = tuple(tid for tid, path in new.items() if path is not None and
                        path_edges(path, env.task_map()[tid])[1] == edge)
        events.append(("SD_LINK_ENABLE", edge, related, link_s, link_cost, None))
    for tid in changed:
        previous, target = old[tid], new[tid]
        if previous is not None:
            for index, rid in enumerate(previous.resources):
                if target is None or target.resources[index] != rid:
                    cost = unbind_cost if rid in damaged.available_nodes else 0.0
                    events.append(("TASK_UNBIND", rid, (tid,), bind_s, cost, None))
    for tid in changed:
        previous, target = old[tid], new[tid]
        if target is not None:
            for index, rid in enumerate(target.resources):
                if previous is None or previous.resources[index] != rid:
                    events.append(("TASK_BIND", rid, (tid,), bind_s, bind_cost, None))
    for tid in changed:
        events.append(("TASK_SWITCH", tid, (tid,), 0.0, 0.0, new[tid]))
    for edge in sorted((damaged.active_edges - required_sd) & damaged.available_edges):
        if not edge.startswith("SD:"):
            continue
        related = tuple(tid for tid in changed if old[tid] is not None and
                        path_edges(old[tid], env.task_map()[tid])[1] == edge)
        events.append(("SD_LINK_DISABLE", edge, related, link_s, link_cost, None))
    return events


def execute_plan(env: Environment, faults: tuple[Fault, ...],
                 plan: GlobalPlan | None, *, horizon_s: float = 100.0,
                 planning_s: float | None = None) -> Trace:
    """规划阶段保持受损效能；操作仅在各自结束时刻生效。"""
    if not isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be positive")
    damaged = apply_faults(env, env.initial_state, faults)
    baseline = plan is None
    if baseline and planning_s is not None:
        raise ValueError("M0 has no planning time")
    if not baseline and (planning_s is None or not isfinite(planning_s) or planning_s < 0):
        raise ValueError("planning_s must be a measured nonnegative duration")
    valid = False if baseline else validate_configuration(
        env, proposed_state(env, damaged, plan)).valid
    if not baseline and not valid:
        raise ValueError("illegal complete GlobalPlan")
    scheduled = [] if baseline else _operations(env, damaged, plan)
    t0 = faults[0].time_s
    t_h = t0 + horizon_s
    t_ps = None if baseline else t0
    t_pe = None if baseline else t0 + planning_s
    t_es = t_pe if scheduled and t_pe <= t_h else None
    state = damaged
    snapshots = [Snapshot(t0, damaged, "FAULT", network_effectiveness(env, damaged))]
    operations: list[OperationEvent] = []
    completed = True
    reason = None
    if t_pe is not None:
        if t_pe > t_h + 1e-12:
            completed, reason = False, "PLANNING_EXCEEDS_WINDOW"
        else:
            snapshots.append(Snapshot(t_pe, replace(state, time_s=t_pe),
                                      "PLAN_READY", snapshots[0].P))
    clock = t_pe if t_pe is not None else t0
    commit_pending = False
    if completed:
        for kind, obj, related, duration, cost, path in scheduled:
            if commit_pending and kind != "TASK_SWITCH":
                snapshots.append(Snapshot(clock, state, "GLOBAL_COMMIT",
                                          network_effectiveness(env, state)))
                commit_pending = False
            start, end = clock, clock + duration
            if end > t_h + 1e-12:
                completed, reason = False, "EXECUTION_EXCEEDS_WINDOW"
                break
            if kind == "RESOURCE_ACTIVATE":
                state = replace(state, prepared_resources=state.prepared_resources | {obj})
            elif kind == "SD_LINK_ENABLE":
                state = replace(state, active_edges=state.active_edges | {obj})
            elif kind == "SD_LINK_DISABLE":
                state = replace(state, active_edges=state.active_edges - {obj})
            elif kind == "TASK_SWITCH":
                assignments = state.assignment_map()
                assignments[related[0]] = path
                state = replace(state, assignments=tuple(sorted(assignments.items())))
            clock = end
            state = replace(state, time_s=clock)
            operations.append(OperationEvent(f"E{len(operations)+1:04d}", kind, obj,
                                             related, start, end, duration, cost,
                                             "APPLIED", path))
            if kind == "TASK_SWITCH":
                commit_pending = True
            else:
                snapshots.append(Snapshot(clock, state, "OPERATION",
                                          network_effectiveness(env, state)))
    if commit_pending:
        snapshots.append(Snapshot(clock, state, "GLOBAL_COMMIT",
                                  network_effectiveness(env, state)))
    t_f = clock if completed and scheduled else None
    snapshots.append(Snapshot(t_h, replace(state, time_s=t_h), "HORIZON",
                              network_effectiveness(env, state)))
    return Trace(env.initial_state, damaged, state, faults, tuple(operations),
                 tuple(snapshots), valid, completed, t_ps, t_pe, t_es, t_f,
                 planning_s, reason)
