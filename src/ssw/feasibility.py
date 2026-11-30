"""小规模全局配置回溯搜索，与运行策略独立。"""

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Iterable

from .models import Assignment, Network
from .validation import validate_configuration


class FeasibilityStatus(str, Enum):
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class FeasibilityResult:
    status: FeasibilityStatus
    assignments: tuple[Assignment, ...] | None
    examined: int


def find_feasible_configuration(
    network: Network,
    original: Iterable[Assignment] = (),
    budget: int = 100_000,
) -> FeasibilityResult:
    """每次检查一个部分配置消耗一次预算；预算耗尽返回 UNKNOWN。"""
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    original_by_task = {a.task_id: a for a in original}
    original_status = validate_configuration(network, original_by_task.values())
    # 未受扰任务先固定尝试原配置；如有必要，回溯仍可改动它们。
    tasks = sorted(network.tasks, key=lambda t: (not original_status.task_valid[t.task_id], t.task_id))
    resources = {
        kind: sorted((r.resource_id for r in network.resources if r.function_type == kind))
        for kind in ("S", "D", "A")
    }
    candidates: dict[str, list[Assignment]] = {}
    for task in tasks:
        options = [Assignment(task.task_id, *ids) for ids in product(
            resources["S"], resources["D"], resources["A"]
        )]
        preferred = original_by_task.get(task.task_id)
        if preferred in options:
            options.remove(preferred)
            options.insert(0, preferred)
        candidates[task.task_id] = options

    examined = 0
    exhausted = False
    solution: tuple[Assignment, ...] | None = None

    def visit(index: int, chosen: list[Assignment]) -> bool:
        nonlocal examined, exhausted, solution
        if index == len(tasks):
            solution = tuple(sorted(chosen, key=lambda a: a.task_id))
            return True
        task_id = tasks[index].task_id
        for candidate in candidates[task_id]:
            if examined >= budget:
                exhausted = True
                return False
            examined += 1
            partial = chosen + [candidate]
            check = validate_configuration(network, partial)
            if all(check.task_valid[a.task_id] for a in partial) and visit(index + 1, partial):
                return True
        return False

    found = visit(0, [])
    status = (FeasibilityStatus.FEASIBLE if found else
              FeasibilityStatus.UNKNOWN if exhausted else FeasibilityStatus.INFEASIBLE)
    return FeasibilityResult(status, solution, examined)
