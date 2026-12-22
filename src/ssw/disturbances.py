"""同刻故障应用与直接受扰任务识别；不限制重构权限。"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

from .effectiveness import task_effectiveness
from .models import Environment, Fault, State


def apply_faults(env: Environment, state: State,
                 faults: tuple[Fault, ...]) -> State:
    if not faults or len(faults) > 2:
        raise ValueError("one or two faults required")
    if len({fault.time_s for fault in faults}) != 1 or any(
        not isfinite(fault.time_s) or fault.time_s < state.time_s for fault in faults
    ):
        raise ValueError("faults must share a valid time")
    if len({fault.object_id for fault in faults}) != len(faults):
        raise ValueError("duplicate fault object")
    nodes, edges = env.node_map(), env.edge_map()
    failed_nodes: set[str] = set()
    failed_edges: set[str] = set()
    for fault in faults:
        obj = fault.object_id
        if obj in nodes:
            if nodes[obj].kind not in {"S", "D", "I"}:
                raise ValueError(f"target node fault forbidden: {obj}")
            if obj not in state.available_nodes:
                raise ValueError(f"fault object is not currently active: {obj}")
            failed_nodes.add(obj)
        elif obj in edges:
            edge = edges[obj]
            if (edge.relation != "SD" or obj not in state.available_edges or
                    obj not in state.active_edges or
                    edge.source not in state.available_nodes or
                    edge.target not in state.available_nodes):
                raise ValueError(f"fault object is not currently active SD edge: {obj}")
            failed_edges.add(obj)
        else:
            raise ValueError(f"unknown fault object: {obj}")
    if len(faults) == 2:
        if len(failed_nodes) != 1 or len(failed_edges) != 1:
            raise ValueError("compound fault needs one D node and one SD edge")
        node_id, edge_id = next(iter(failed_nodes)), next(iter(failed_edges))
        if nodes[node_id].kind != "D" or node_id in (edges[edge_id].source,
                                                     edges[edge_id].target):
            raise ValueError("compound fault objects are not independent")
    failed_edges.update(edge.edge_id for edge in env.edges
                        if edge.relation == "SD" and
                        (edge.source in failed_nodes or edge.target in failed_nodes))
    return replace(state, time_s=faults[0].time_s,
                   available_nodes=state.available_nodes - failed_nodes,
                   available_edges=state.available_edges - failed_edges,
                   active_edges=state.active_edges - failed_edges)


def affected_tasks(env: Environment, before: State, damaged: State) -> tuple[str, ...]:
    return tuple(task.task_id for task in env.tasks
                 if task_effectiveness(env, before, task.task_id) >
                 task_effectiveness(env, damaged, task.task_id) + 1e-12)
