"""当前配置下的任务效能及网络加权效能。"""

from __future__ import annotations

from .models import Environment, State
from .topology import path_edges


def task_effectiveness(env: Environment, state: State, task_id: str) -> float:
    path = state.assignment_map()[task_id]
    if path is None:
        return 0.0
    task = env.task_map()[task_id]
    if any(rid not in state.available_nodes or rid not in state.prepared_resources
           for rid in path.resources):
        return 0.0
    if any(eid not in state.available_edges or eid not in state.active_edges
           for eid in path_edges(path, task)):
        return 0.0
    nodes = env.node_map()
    return (nodes[path.sensor].capability * nodes[path.decision].capability *
            nodes[path.interceptor].capability)


def network_effectiveness(env: Environment, state: State) -> float:
    return (sum(task.weight * task_effectiveness(env, state, task.task_id)
                for task in env.tasks) / sum(task.weight for task in env.tasks))
