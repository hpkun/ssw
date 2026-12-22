"""完整枚举单任务满足空间、健康、能力和时限的路径。"""

from __future__ import annotations

from .constraints import path_delay_s
from .models import Environment, State, TaskPath
from .topology import path_edges


def enumerate_task_paths(env: Environment, task_id: str,
                         state: State | None = None) -> tuple[TaskPath, ...]:
    state = state or env.initial_state
    task = env.task_map()[task_id]
    nodes, edges = env.node_map(), env.edge_map()
    output = []
    for sensor in (node for node in env.nodes if node.kind == "S"):
        for decision in (node for node in env.nodes if node.kind == "D"):
            for interceptor in (node for node in env.nodes if node.kind == "I"):
                path = TaskPath(task_id, sensor.node_id, decision.node_id,
                                interceptor.node_id)
                required = path_edges(path, task)
                if any(eid not in edges or eid not in state.available_edges
                       for eid in required):
                    continue
                if any(rid not in state.available_nodes or
                       nodes[rid].capability < minimum for rid, minimum in
                       zip(path.resources, task.min_capability)):
                    continue
                if path_delay_s(env, path) <= task.deadline_s:
                    output.append(path)
    return tuple(output)
