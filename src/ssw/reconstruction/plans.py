"""覆盖全部任务的最终配置及其与扰动后状态的差分。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from ..constraints import validate_configuration
from ..effectiveness import task_effectiveness
from ..models import Environment, State, TaskPath
from ..topology import path_edges


@dataclass(frozen=True)
class GlobalPlan:
    assignments: tuple[tuple[str, TaskPath | None], ...]

    @classmethod
    def from_mapping(cls, env: Environment,
                     assignments: Mapping[str, TaskPath | None]) -> GlobalPlan:
        expected = {task.task_id for task in env.tasks}
        if set(assignments) != expected:
            raise ValueError("GlobalPlan must explicitly cover every task")
        if any(path is not None and path.task_id != tid
               for tid, path in assignments.items()):
            raise ValueError("GlobalPlan path task mismatch")
        return cls(tuple(sorted(assignments.items())))

    def assignment_map(self) -> dict[str, TaskPath | None]:
        return dict(self.assignments)


def proposed_state(env: Environment, damaged: State, plan: GlobalPlan) -> State:
    assignments = plan.assignment_map()
    if set(assignments) != set(env.task_map()):
        raise ValueError("GlobalPlan task set incomplete")
    active = set(damaged.active_edges)
    prepared = set(damaged.prepared_resources)
    for tid, path in assignments.items():
        if path is not None:
            active.update(path_edges(path, env.task_map()[tid]))
            prepared.update(path.resources)
    return replace(damaged, assignments=plan.assignments,
                   active_edges=frozenset(active),
                   prepared_resources=frozenset(prepared))


def valid_baseline(env: Environment, damaged: State) -> GlobalPlan:
    """将已失效的旧链显式置为未配置，正常旧链保持原样。"""
    assignments = damaged.assignment_map()
    for tid in assignments:
        if task_effectiveness(env, damaged, tid) == 0:
            assignments[tid] = None
    plan = GlobalPlan.from_mapping(env, assignments)
    if not validate_configuration(env, proposed_state(env, damaged, plan)).valid:
        raise ValueError("damaged baseline is not jointly legal")
    return plan


def changed_tasks(damaged: State, plan: GlobalPlan) -> tuple[str, ...]:
    old = damaged.assignment_map()
    return tuple(tid for tid, path in plan.assignments if old[tid] != path)
