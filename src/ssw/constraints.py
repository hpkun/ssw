"""单一权威配置合法性判据：类型、健康、关系、时限与全局容量。"""

from __future__ import annotations

from collections import Counter

from .models import Environment, State, TaskPath, ValidationResult
from .topology import path_edges


def path_delay_s(env: Environment, path: TaskPath) -> float:
    task = env.task_map()[path.task_id]
    nodes, edges = env.node_map(), env.edge_map()
    return (sum(nodes[rid].processing_time_s for rid in path.resources) +
            sum(edges[eid].delay_s for eid in path_edges(path, task)))


def validate_configuration(env: Environment, state: State) -> ValidationResult:
    nodes, tasks, edges = env.node_map(), env.task_map(), env.edge_map()
    assignments = state.assignment_map()
    reasons: list[str] = []
    if set(assignments) != set(tasks) or len(state.assignments) != len(tasks):
        reasons.append("task assignment set differs from environment")
    usage: Counter[str] = Counter()
    for task_id, path in assignments.items():
        if path is None:
            continue
        task = tasks.get(task_id)
        if task is None or path.task_id != task_id:
            reasons.append(f"{task_id}: unknown task or path task mismatch")
            continue
        if any(rid not in nodes or nodes[rid].kind != kind
               for rid, kind in zip(path.resources, "SDI")):
            reasons.append(f"{task_id}: wrong resource role")
            continue
        if any(rid not in state.available_nodes or rid not in state.prepared_resources
               or nodes[rid].capability < minimum
               for rid, minimum in zip(path.resources, task.min_capability)):
            reasons.append(f"{task_id}: unhealthy, unprepared or underqualified resource")
        required = path_edges(path, task)
        if any(eid not in edges or eid not in state.available_edges or
               eid not in state.active_edges for eid in required):
            reasons.append(f"{task_id}: missing active necessary relation")
        elif any(edges[eid].source not in state.available_nodes or
                 edges[eid].target not in state.available_nodes for eid in required):
            reasons.append(f"{task_id}: relation endpoint unavailable")
        if all(eid in edges for eid in required) and path_delay_s(env, path) > task.deadline_s:
            reasons.append(f"{task_id}: deadline exceeded")
        usage.update(path.resources)
    for rid, count in usage.items():
        if rid in nodes and count > nodes[rid].capacity:
            reasons.append(f"{rid}: capacity {count}>{nodes[rid].capacity}")
    return ValidationResult(not reasons, tuple(reasons))
