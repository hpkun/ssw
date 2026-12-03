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


@dataclass(frozen=True)
class NecessaryConditionResult:
    """NC2 只能排除不可行实例；通过不构成可行性证明。"""

    feasible_possible: bool
    reason: str | None = None


@dataclass(frozen=True)
class FeasibilityEvidence:
    status: FeasibilityStatus
    assignments: tuple[Assignment, ...] | None
    examined: int
    sources: tuple[str, ...]
    nc_reason: str | None


def check_necessary_conditions(network: Network) -> NecessaryConditionResult:
    """按任务需求阈值检查可参加直接有向 S→D→A 链的容量上界。"""
    if any(task.target_position is not None for task in network.tasks):
        return _check_spatial_necessary_conditions(network)
    topology = build_available_topology(network)
    resources = topology.resources
    for threshold in sorted({task.demand for task in network.tasks}):
        selected_tasks = tuple(task for task in network.tasks
                               if task.demand >= threshold)
        demand = sum(task.demand for task in selected_tasks)
        equal_demand = all(task.demand == threshold for task in selected_tasks)
        eligible = {kind: {rid for rid in topology.by_type[kind]
                           if resources[rid].capacity >= threshold}
                    for kind in ("S", "D", "A")}
        participating = {kind: set() for kind in ("S", "D", "A")}
        # 一个 D 节点只需存在至少一个合格的 S 前驱和 A 后继；
        # 同节点协作已由拓扑索引中的自环覆盖。
        for d_node, grouped in topology.by_node.items():
            ds = eligible["D"].intersection(grouped["D"])
            if not ds:
                continue
            ss = {rid for s_node in topology.incoming[d_node]
                  for rid in topology.by_node[s_node]["S"]
                  if rid in eligible["S"]}
            aa = {rid for a_node in topology.outgoing[d_node]
                  for rid in topology.by_node[a_node]["A"]
                  if rid in eligible["A"]}
            if ss and aa:
                participating["S"].update(ss)
                participating["D"].update(ds)
                participating["A"].update(aa)
        for kind in ("S", "D", "A"):
            capacity = sum(((resources[rid].capacity // threshold) * threshold
                            if equal_demand else resources[rid].capacity)
                           for rid in participating[kind])
            if capacity < demand:
                return NecessaryConditionResult(
                    False, f"NC2 theta={threshold} function={kind} "
                           f"available_capacity={capacity} demand={demand}")
    return NecessaryConditionResult(True)


def _check_spatial_necessary_conditions(network: Network) -> NecessaryConditionResult:
    """空间 NC2-a 局部链与 NC2-b 阈值参与容量；二者均只作必要条件。"""
    topology = build_available_topology(network)
    resources = topology.resources
    per_task: dict[str, dict[str, set[str]]] = {}
    for task in network.tasks:
        participating = {kind: set() for kind in ("S", "D", "A")}
        for d_node, grouped in topology.by_node.items():
            ds = {rid for rid in grouped["D"]
                  if resources[rid].capacity >= task.demand}
            if not ds:
                continue
            ss = {rid for s_node in topology.incoming[d_node]
                  for rid in topology.by_node[s_node]["S"]
                  if resources[rid].capacity >= task.demand
                  and topology.covers(rid, task)}
            aa = {rid for a_node in topology.outgoing[d_node]
                  for rid in topology.by_node[a_node]["A"]
                  if resources[rid].capacity >= task.demand
                  and topology.covers(rid, task)}
            if ss and aa:
                participating["S"].update(ss)
                participating["D"].update(ds)
                participating["A"].update(aa)
        if not participating["D"]:
            return NecessaryConditionResult(
                False, f"NC2_single_task task={task.task_id} theta={task.demand} "
                       f"function=chain available_capacity=0 demand={task.demand}")
        per_task[task.task_id] = participating
    for threshold in sorted({task.demand for task in network.tasks}):
        selected = [task for task in network.tasks if task.demand >= threshold]
        demand = sum(task.demand for task in selected)
        equal_demand = all(task.demand == threshold for task in selected)
        participating = {kind: set() for kind in ("S", "D", "A")}
        for task in selected:
            for kind in participating:
                participating[kind].update(per_task[task.task_id][kind])
        for kind in ("S", "D", "A"):
            capacity = sum(((resources[rid].capacity // threshold) * threshold
                            if equal_demand else resources[rid].capacity)
                           for rid in participating[kind])
            if capacity < demand:
                return NecessaryConditionResult(
                    False, f"NC2 theta={threshold} function={kind} "
                           f"available_capacity={capacity} demand={demand}")
    return NecessaryConditionResult(True)


def fuse_feasibility_evidence(
    network: Network, search_result: FeasibilityResult,
    witnesses: Iterable[tuple[Assignment, ...]] = (), *,
    nc_result: NecessaryConditionResult | None = None,
) -> FeasibilityEvidence:
    """融合严格反证与完整合法见证，保留所有实际命中的证据来源。"""
    sources: set[str] = set()
    if search_result.status != FeasibilityStatus.UNKNOWN:
        sources.add("EXACT_SEARCH")
    nc_impossible = nc_result is not None and not nc_result.feasible_possible
    if nc_impossible:
        sources.add("NECESSARY_CONDITION_CAPACITY")
    verified = None
    for witness in witnesses:
        if witness is None:
            continue
        candidate = tuple(witness)
        if (candidate and all(isinstance(item, Assignment) for item in candidate)
                and validate_configuration(network, candidate).valid):
            verified = candidate
            break
    if verified is not None:
        sources.add("VERIFIED_WITNESS")
    if ((search_result.status == FeasibilityStatus.INFEASIBLE or nc_impossible)
            and (verified is not None or search_result.status == FeasibilityStatus.FEASIBLE)):
        raise AssertionError("strict infeasibility proof conflicts with a feasible witness")
    if search_result.status == FeasibilityStatus.FEASIBLE:
        if (search_result.assignments is None
                or not validate_configuration(network, search_result.assignments).valid):
            raise AssertionError("search result contains no valid complete configuration")
        status = FeasibilityStatus.FEASIBLE
        assignments = tuple(search_result.assignments)
    elif verified is not None:
        status = FeasibilityStatus.FEASIBLE
        assignments = verified
    elif search_result.status == FeasibilityStatus.INFEASIBLE or nc_impossible:
        status = FeasibilityStatus.INFEASIBLE
        assignments = None
    else:
        status = FeasibilityStatus.UNKNOWN
        assignments = None
        sources.add("UNRESOLVED")
    return FeasibilityEvidence(status, assignments, search_result.examined,
                               tuple(sorted(sources)),
                               nc_result.reason if nc_impossible else None)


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
        task = next(task for task in tasks if task.task_id == task_id)
        preferred = original_by_task.get(task_id)
        preferred_ids = preferred.resource_ids if preferred else None
        if (preferred_ids
                and all(resource_id in resource_sets[kind] for resource_id, kind in
                        zip(preferred_ids, ("S", "D", "A")))
                and topology.connected(preferred_ids[0], preferred_ids[1])
                and topology.connected(preferred_ids[1], preferred_ids[2])
                and topology.covers(preferred_ids[0], task)
                and topology.covers(preferred_ids[2], task)):
            yield preferred_ids
        for s in resources["S"]:
            if not topology.covers(s, task):
                continue
            for d in topology.reachable_d[available[s].node_id]:
                for a in topology.reachable_a[available[d].node_id]:
                    if (s, d, a) != preferred_ids and topology.covers(a, task):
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
