"""所有模块共同使用的配置合法性判据。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .models import Assignment, Network, coverage_violation_reason


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    task_valid: dict[str, bool]
    errors: tuple[str, ...]
    consistent: bool = False


def validate_configuration(
    network: Network, assignments: Iterable[Assignment]
) -> ValidationResult:
    """检查指定配置；缺失任务无效，容量按全部已配置任务累计。"""
    assignments = tuple(assignments)
    nodes = {n.node_id: n for n in network.nodes}
    resources = {r.resource_id: r for r in network.resources}
    tasks = {t.task_id: t for t in network.tasks}
    enabled_links = {(l.source, l.target) for l in network.links if l.enabled}
    task_valid = {task_id: False for task_id in tasks}
    errors: list[str] = []
    counts = Counter(a.task_id for a in assignments)
    usage: Counter[str] = Counter()
    users: dict[str, set[str]] = defaultdict(set)

    for task_id in tasks:
        if counts[task_id] > 1:
            errors.append(f"task {task_id}: duplicate assignment")
    for assignment in assignments:
        task = tasks.get(assignment.task_id)
        if task is None:
            errors.append(f"unknown task: {assignment.task_id}")
            continue
        okay = counts[task.task_id] == 1
        selected = []
        for resource_id, expected_type in zip(assignment.resource_ids, task.required_functions):
            resource = resources.get(resource_id)
            if resource is None or resource.function_type != expected_type:
                errors.append(f"task {task.task_id}: wrong or missing {expected_type} resource")
                okay = False
            elif not resource.available or not nodes[resource.node_id].alive:
                errors.append(f"task {task.task_id}: unavailable resource {resource_id}")
                okay = False
            elif (reason := coverage_violation_reason(nodes[resource.node_id], resource, task)) is not None:
                errors.append(f"task {task.task_id}: resource {resource_id}: {reason}")
                okay = False
            selected.append(resource)
            if resource is not None:
                usage[resource_id] += task.demand
                users[resource_id].add(task.task_id)
        if all(r is not None for r in selected):
            for left, right in ((selected[0], selected[1]), (selected[1], selected[2])):
                if left.node_id != right.node_id and (left.node_id, right.node_id) not in enabled_links:
                    errors.append(f"task {task.task_id}: missing directed link {left.node_id}->{right.node_id}")
                    okay = False
        task_valid[task.task_id] = okay

    for resource_id, amount in usage.items():
        resource = resources[resource_id]
        if amount > resource.capacity:
            errors.append(f"resource {resource_id}: capacity {amount}>{resource.capacity}")
            for task_id in users[resource_id]:
                task_valid[task_id] = False
    consistent = not errors
    return ValidationResult(consistent and all(task_valid.values()), task_valid,
                            tuple(errors), consistent)
