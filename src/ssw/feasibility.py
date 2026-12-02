"""小规模全局配置回溯搜索，与运行策略独立。"""

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Iterator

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
    alive_nodes = {node.node_id for node in network.nodes if node.alive}
    available = {r.resource_id: r for r in network.resources
                 if r.available and r.node_id in alive_nodes}
    resources = {
        kind: sorted(r.resource_id for r in available.values() if r.function_type == kind)
        for kind in ("S", "D", "A")
    }
    links = {(link.source, link.target) for link in network.links if link.enabled}

    def connected(left: str, right: str) -> bool:
        source, target = available[left].node_id, available[right].node_id
        return source == target or (source, target) in links

    def candidate_ids(task_id: str) -> Iterator[tuple[str, ...]]:
        """保持原配置优先、其余按 S/D/A ID 排序的确定性顺序。"""
        preferred = original_by_task.get(task_id)
        preferred_ids = preferred.resource_ids if preferred else None
        if (preferred_ids
                and all(resource_id in resources[kind] for resource_id, kind in
                        zip(preferred_ids, ("S", "D", "A")))
                and connected(preferred_ids[0], preferred_ids[1])
                and connected(preferred_ids[1], preferred_ids[2])):
            yield preferred_ids
        for s in resources["S"]:
            for d in resources["D"]:
                if not connected(s, d):
                    continue
                for a in resources["A"]:
                    if connected(d, a) and (s, d, a) != preferred_ids:
                        yield s, d, a

    examined = 0
    exhausted = False
    solution: tuple[Assignment, ...] | None = None

    def visit(index: int, chosen: list[Assignment]) -> bool:
        nonlocal examined, exhausted, solution
        if index == len(tasks):
            solution = tuple(sorted(chosen, key=lambda a: a.task_id))
            return True
        task_id = tasks[index].task_id
        for ids in candidate_ids(task_id):
            if examined >= budget:
                exhausted = True
                return False
            examined += 1
            candidate = Assignment(task_id, *ids)
            partial = chosen + [candidate]
            check = validate_configuration(network, partial)
            if all(check.task_valid[a.task_id] for a in partial) and visit(index + 1, partial):
                return True
            if exhausted:
                return False
        return False

    found = visit(0, [])
    status = (FeasibilityStatus.FEASIBLE if found else
              FeasibilityStatus.UNKNOWN if exhausted else FeasibilityStatus.INFEASIBLE)
    return FeasibilityResult(status, solution, examined)
