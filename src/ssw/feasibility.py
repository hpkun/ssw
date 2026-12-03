"""小规模全局配置回溯搜索，与运行策略独立。"""

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Iterator

from .models import Assignment, Network
from .topology import build_available_topology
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
    topology = build_available_topology(network)
    available = topology.resources
    resources = topology.by_type
    resource_sets = {kind: set(ids) for kind, ids in resources.items()}

    def candidate_ids(task_id: str) -> Iterator[tuple[str, ...]]:
        """保持原配置优先、其余按 S/D/A ID 排序的确定性顺序。"""
        preferred = original_by_task.get(task_id)
        preferred_ids = preferred.resource_ids if preferred else None
        if (preferred_ids
                and all(resource_id in resource_sets[kind] for resource_id, kind in
                        zip(preferred_ids, ("S", "D", "A")))
                and topology.connected(preferred_ids[0], preferred_ids[1])
                and topology.connected(preferred_ids[1], preferred_ids[2])):
            yield preferred_ids
        for s in resources["S"]:
            for d in topology.reachable_d[available[s].node_id]:
                for a in topology.reachable_a[available[d].node_id]:
                    if (s, d, a) != preferred_ids:
                        yield s, d, a

    examined = 0
    exhausted = False
    solution: tuple[Assignment, ...] | None = None
    used: dict[str, int] = {}

    def visit(index: int, chosen: list[Assignment]) -> bool:
        nonlocal examined, exhausted, solution
        if index == len(tasks):
            candidate_solution = tuple(sorted(chosen, key=lambda a: a.task_id))
            if validate_configuration(network, candidate_solution).valid:
                solution = candidate_solution
                return True
            return False
        task = tasks[index]
        task_id = task.task_id
        for ids in candidate_ids(task_id):
            if examined >= budget:
                exhausted = True
                return False
            examined += 1
            if any(used.get(rid, 0) + task.demand > available[rid].capacity for rid in ids):
                continue
            candidate = Assignment(task_id, *ids)
            chosen.append(candidate)
            for rid in ids:
                used[rid] = used.get(rid, 0) + task.demand
            if visit(index + 1, chosen):
                return True
            chosen.pop()
            for rid in ids:
                remaining = used[rid] - task.demand
                if remaining:
                    used[rid] = remaining
                else:
                    del used[rid]
            if exhausted:
                return False
        return False

    found = visit(0, [])
    status = (FeasibilityStatus.FEASIBLE if found else
              FeasibilityStatus.UNKNOWN if exhausted else FeasibilityStatus.INFEASIBLE)
    return FeasibilityResult(status, solution, examined)
