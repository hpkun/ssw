"""确定性的运行参考机制。"""

from collections import Counter
from math import isfinite
from numbers import Real
from statistics import fmean
from typing import Protocol

from .models import Assignment, Network, Resource, Task, node_distance
from .topology import build_available_topology
from .validation import validate_configuration


class ReconfigurationPolicy(Protocol):
    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None: ...


class NoReconfiguration:
    def plan(self, network: Network, current: tuple[Assignment, ...]) -> None:
        return None


def _ordered(ids: tuple[str, ...], preferred: str | None) -> tuple[str, ...]:
    return ((preferred,) + tuple(rid for rid in ids if rid != preferred)
            if preferred in ids else ids)


def _usage(assignments: dict[str, Assignment], tasks: dict[str, Task]) -> Counter[str]:
    used: Counter[str] = Counter()
    for assignment in assignments.values():
        for rid in assignment.resource_ids:
            used[rid] += tasks[assignment.task_id].demand
    return used


def _fits(used: Counter[str], ids: tuple[str, str, str], demand: int,
          available: dict[str, Resource]) -> bool:
    return all(used[rid] + demand <= available[rid].capacity for rid in ids)


def _adjust(used: Counter[str], ids: tuple[str, str, str], amount: int) -> None:
    for rid in ids:
        used[rid] += amount


class FirstFitReconfiguration:
    """逐项修复失效任务，固定资源顺序；不回溯已选配置。"""

    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None:
        task_ids = {task.task_id for task in network.tasks}
        current_ids = [a.task_id for a in current]
        if len(current_ids) != len(set(current_ids)) or set(current_ids) - task_ids:
            return None
        before = validate_configuration(network, current)
        if before.valid:
            return None
        healthy = {tid for tid, valid in before.task_valid.items() if valid}
        original = {a.task_id: a for a in current}
        # 失效任务先解除旧绑定，幸存资源可以参与其他任务的修复。
        result = {a.task_id: a for a in current if a.task_id in healthy}
        topology = build_available_topology(network)
        available = topology.resources
        tasks = {task.task_id: task for task in network.tasks}
        used = _usage(result, tasks)

        repaired = 0
        for task in sorted(network.tasks, key=lambda t: t.task_id):
            if task.task_id in healthy:
                continue
            old = original.get(task.task_id)
            # 保留未失效的绑定优先；候选三元组仍由统一校验器判定。
            old_ids = old.resource_ids if old is not None else (None, None, None)
            s_choices = _ordered(topology.by_type["S"], old_ids[0])
            found = False
            for s in s_choices:
                if available[s].capacity < task.demand or not topology.covers(s, task):
                    continue
                d_choices = _ordered(topology.reachable_d[available[s].node_id], old_ids[1])
                for d in d_choices:
                    if available[d].capacity < task.demand:
                        continue
                    a_choices = _ordered(topology.reachable_a[available[d].node_id], old_ids[2])
                    for a in a_choices:
                        if not topology.covers(a, task):
                            continue
                        ids = (s, d, a)
                        if _fits(used, ids, task.demand, available):
                            result[task.task_id] = Assignment(task.task_id, *ids)
                            _adjust(used, ids, task.demand)
                            repaired += 1
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
        planned = tuple(result[tid] for tid in sorted(result))
        check = validate_configuration(network, planned)
        return (planned if repaired > 0 and planned != tuple(sorted(current, key=lambda a: a.task_id))
                and check.consistent and all(check.task_valid[tid] for tid in healthy) else None)


class PrioritySwapReconfiguration:
    """按权重修复，必要时在预算内腾挪一个正常任务。"""

    def __init__(self, max_relocations: int = 1, max_candidate_checks: int = 10_000) -> None:
        if type(max_relocations) is not int or max_relocations < 0:
            raise ValueError("max_relocations must be a nonnegative integer")
        if type(max_candidate_checks) is not int or max_candidate_checks < 1:
            raise ValueError("max_candidate_checks must be a positive integer")
        self.max_relocations = max_relocations
        self.max_candidate_checks = max_candidate_checks

    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None:
        tasks = {task.task_id: task for task in network.tasks}
        current_ids = [a.task_id for a in current]
        if len(current_ids) != len(set(current_ids)) or set(current_ids) - set(tasks):
            return None
        before = validate_configuration(network, current)
        if before.valid:
            return None
        original = {a.task_id: a for a in current}
        healthy = {tid for tid, valid in before.task_valid.items() if valid}
        result = {tid: original[tid] for tid in healthy}
        affected = sorted((task for task in network.tasks if task.task_id not in healthy),
                          key=lambda task: (-task.weight, task.task_id))
        topology = build_available_topology(network)
        available = topology.resources
        used = _usage(result, tasks)

        def candidates(task_id: str):
            task = tasks[task_id]
            old = original.get(task_id)
            old_ids = old.resource_ids if old is not None else (None, None, None)
            s_choices = _ordered(topology.by_type["S"], old_ids[0])
            for s in s_choices:
                if available[s].capacity < task.demand or not topology.covers(s, task):
                    continue
                d_choices = _ordered(topology.reachable_d[available[s].node_id], old_ids[1])
                for d in d_choices:
                    if available[d].capacity < task.demand:
                        continue
                    a_choices = _ordered(topology.reachable_a[available[d].node_id], old_ids[2])
                    for a in a_choices:
                        if available[a].capacity >= task.demand and topology.covers(a, task):
                            yield Assignment(task_id, s, d, a)

        checks = 0
        repaired = 0
        relocations_used = 0
        for task in affected:
            found = False
            for proposal in candidates(task.task_id):
                if checks >= self.max_candidate_checks:
                    break
                checks += 1
                if _fits(used, proposal.resource_ids, task.demand, available):
                    result[task.task_id] = proposal
                    _adjust(used, proposal.resource_ids, task.demand)
                    repaired += 1
                    found = True
                    break
            if found:
                continue
            if checks >= self.max_candidate_checks:
                break
            if relocations_used < self.max_relocations:
                for proposal in candidates(task.task_id):
                    overloaded = {rid for rid in proposal.resource_ids
                                  if used[rid] + task.demand > available[rid].capacity}
                    blockers = sorted(tid for tid in healthy if tid in result
                                      and overloaded.intersection(result[tid].resource_ids))
                    for healthy_id in blockers:
                        if checks >= self.max_candidate_checks:
                            break
                        checks += 1
                        blocker = result[healthy_id]
                        blocker_demand = tasks[healthy_id].demand
                        partial_used = used.copy()
                        _adjust(partial_used, blocker.resource_ids, -blocker_demand)
                        if not _fits(partial_used, proposal.resource_ids,
                                     task.demand, available):
                            continue
                        _adjust(partial_used, proposal.resource_ids, task.demand)
                        for replacement in candidates(healthy_id):
                            if checks >= self.max_candidate_checks:
                                break
                            checks += 1
                            if _fits(partial_used, replacement.resource_ids,
                                     blocker_demand, available):
                                complete = dict(result)
                                complete[task.task_id] = proposal
                                complete[healthy_id] = replacement
                                validation = validate_configuration(network, complete.values())
                                if not (validation.consistent
                                        and validation.task_valid[task.task_id]
                                        and all(validation.task_valid[tid] for tid in healthy)):
                                    continue
                                result = complete
                                used = partial_used
                                _adjust(used, replacement.resource_ids, blocker_demand)
                                repaired += 1
                                relocations_used += 1
                                found = True
                                break
                        if found or checks >= self.max_candidate_checks:
                            break
                    if found or checks >= self.max_candidate_checks:
                        break
            if checks >= self.max_candidate_checks and not found:
                break
        planned = tuple(result[tid] for tid in sorted(result))
        final = validate_configuration(network, planned)
        return (planned if repaired > 0 and planned != tuple(sorted(current, key=lambda a: a.task_id))
                and final.consistent and all(final.task_valid[tid] for tid in healthy) else None)


class SpatialNearestReconfiguration:
    """保持健康配置，在检查预算内按参数化切换时延选低代价修复。"""

    def __init__(self, per_changed_slot: float = .05,
                 per_distance_unit: float = .025,
                 max_candidate_checks: int = 2_000) -> None:
        for label, value in (("per_changed_slot", per_changed_slot),
                             ("per_distance_unit", per_distance_unit)):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f"{label} must be a finite nonnegative real number")
        if type(max_candidate_checks) is not int or max_candidate_checks < 1:
            raise ValueError("max_candidate_checks must be a positive integer")
        self.per_changed_slot = float(per_changed_slot)
        self.per_distance_unit = float(per_distance_unit)
        self.max_candidate_checks = max_candidate_checks

    def plan(self, network: Network,
             current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None:
        tasks = {task.task_id: task for task in network.tasks}
        ids = [assignment.task_id for assignment in current]
        if len(ids) != len(set(ids)) or set(ids) - set(tasks):
            return None
        before = validate_configuration(network, current)
        if before.valid:
            return None
        original = {assignment.task_id: assignment for assignment in current}
        healthy = {task_id for task_id, valid in before.task_valid.items() if valid}
        result = {task_id: original[task_id] for task_id in healthy}
        affected = sorted((task for task in network.tasks if task.task_id not in healthy),
                          key=lambda task: (-task.weight, task.task_id))
        topology = build_available_topology(network)
        available = topology.resources
        all_resources = {resource.resource_id: resource for resource in network.resources}
        nodes = {node.node_id: node for node in network.nodes}
        used = _usage(result, tasks)
        checks = 0
        repaired = 0

        for index, task in enumerate(affected):
            if checks >= self.max_candidate_checks:
                break
            remaining_tasks = len(affected) - index
            task_budget_cap = checks + max(
                1, (self.max_candidate_checks - checks) // remaining_tasks)
            old = original.get(task.task_id)
            old_ids = old.resource_ids if old is not None else (None, None, None)

            def shift(slot: int, rid: str) -> float:
                old_id = old_ids[slot]
                if old_id == rid or old_id not in all_resources:
                    return 0.0
                left = nodes[all_resources[old_id].node_id]
                right = nodes[all_resources[rid].node_id]
                return node_distance(left, right)

            def order(slot: int, choices) -> list[str]:
                return sorted((rid for rid in choices
                               if available[rid].capacity >= task.demand
                               and (slot == 1 or topology.covers(rid, task))),
                              key=lambda rid: (rid != old_ids[slot],
                                               shift(slot, rid), rid))

            def score(chosen: tuple[str, str, str]):
                changed = [(slot, rid) for slot, rid in enumerate(chosen)
                           if rid != old_ids[slot]]
                shifts = [shift(slot, rid) for slot, rid in changed
                          if old_ids[slot] in all_resources
                          and nodes[all_resources[old_ids[slot]].node_id].position is not None
                          and nodes[all_resources[rid].node_id].position is not None]
                mean_shift = fmean(shifts) if shifts else 0.0
                cost = (self.per_changed_slot * len(changed)
                        + self.per_distance_unit * mean_shift)
                return cost, len(changed), mean_shift, chosen

            best: tuple[str, str, str] | None = None
            best_score = None
            a_cache: dict[str, list[str]] = {}
            for s in order(0, topology.by_type["S"]):
                if checks >= task_budget_cap:
                    break
                if used[s] + task.demand > available[s].capacity:
                    continue
                for d in order(1, topology.reachable_d[available[s].node_id]):
                    if checks >= task_budget_cap:
                        break
                    if used[d] + (task.demand if d != s else 2 * task.demand) > available[d].capacity:
                        continue
                    if d not in a_cache:
                        a_cache[d] = order(2, topology.reachable_a[available[d].node_id])
                    for a in a_cache[d]:
                        if checks >= task_budget_cap:
                            break
                        checks += 1
                        chosen = (s, d, a)
                        if not _fits(used, chosen, task.demand, available):
                            continue
                        value = score(chosen)
                        if best_score is None or value < best_score:
                            best, best_score = chosen, value
            if best is not None:
                result[task.task_id] = Assignment(task.task_id, *best)
                _adjust(used, best, task.demand)
                repaired += 1
        planned = tuple(result[task_id] for task_id in sorted(result))
        final = validate_configuration(network, planned)
        return (planned if repaired > 0
                and planned != tuple(sorted(current, key=lambda assignment: assignment.task_id))
                and final.consistent and all(final.task_valid[task_id] for task_id in healthy)
                else None)
