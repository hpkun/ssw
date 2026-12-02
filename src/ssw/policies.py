"""确定性的运行参考机制。"""

from collections import Counter
from typing import Protocol

from .models import Assignment, Network
from .validation import validate_configuration


class ReconfigurationPolicy(Protocol):
    def plan(self, network: Network, current: tuple[Assignment, ...]) -> tuple[Assignment, ...] | None: ...


class NoReconfiguration:
    def plan(self, network: Network, current: tuple[Assignment, ...]) -> None:
        return None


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
        alive_nodes = {n.node_id for n in network.nodes if n.alive}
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

        repaired = 0
        for task in sorted(network.tasks, key=lambda t: t.task_id):
            if task.task_id in healthy:
                continue
            old = original.get(task.task_id)
            # 保留未失效的绑定优先；候选三元组仍由统一校验器判定。
            choices = []
            old_ids = old.resource_ids if old is not None else (None, None, None)
            for old_id, kind in zip(old_ids, ("S", "D", "A")):
                ids = resources[kind].copy()
                if old_id in ids:
                    ids.remove(old_id)
                    ids.insert(0, old_id)
                choices.append(ids)
            found = False
            for s in choices[0]:
                for d in choices[1]:
                    if not connected(s, d):
                        continue
                    for a in choices[2]:
                        if not connected(d, a):
                            continue
                        proposal = Assignment(task.task_id, s, d, a)
                        trial = dict(result)
                        trial[task.task_id] = proposal
                        check = validate_configuration(network, trial.values())
                        if (check.consistent and check.task_valid[task.task_id]
                                and all(check.task_valid[tid] for tid in healthy)):
                            result = trial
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
        alive = {node.node_id for node in network.nodes if node.alive}
        available = {r.resource_id: r for r in network.resources
                     if r.available and r.node_id in alive}
        by_type = {kind: sorted(r.resource_id for r in available.values()
                                if r.function_type == kind)
                   for kind in ("S", "D", "A")}
        adjacent = {node_id: {node_id} for node_id in alive}
        for link in network.links:
            if link.enabled and link.source in alive and link.target in alive:
                adjacent[link.source].add(link.target)

        def connected(left: str, right: str) -> bool:
            return available[right].node_id in adjacent[available[left].node_id]

        def candidates(task_id: str):
            task = tasks[task_id]
            choices = []
            old = original.get(task_id)
            old_ids = old.resource_ids if old is not None else (None, None, None)
            for old_id, kind in zip(old_ids, ("S", "D", "A")):
                ids = [rid for rid in by_type[kind] if available[rid].capacity >= task.demand]
                if old_id in ids:
                    ids.remove(old_id)
                    ids.insert(0, old_id)
                choices.append(ids)
            for s in choices[0]:
                for d in choices[1]:
                    if not connected(s, d):
                        continue
                    for a in choices[2]:
                        if connected(d, a):
                            yield Assignment(task_id, s, d, a)

        checks = 0

        def checked(assignments: dict[str, Assignment]):
            nonlocal checks
            if checks >= self.max_candidate_checks:
                return None
            checks += 1
            return validate_configuration(network, assignments.values())

        repaired = 0
        relocations_used = 0
        for task in affected:
            found = False
            for proposal in candidates(task.task_id):
                trial = dict(result)
                trial[task.task_id] = proposal
                validation = checked(trial)
                if validation is None:
                    break
                if (validation.consistent and validation.task_valid[task.task_id]
                        and all(validation.task_valid[tid] for tid in healthy)):
                    result = trial
                    repaired += 1
                    found = True
                    break
            if found:
                continue
            if checks >= self.max_candidate_checks:
                break
            if relocations_used < self.max_relocations:
                for proposal in candidates(task.task_id):
                    trial = dict(result)
                    trial[task.task_id] = proposal
                    usage: Counter[str] = Counter()
                    for assignment in trial.values():
                        for rid in assignment.resource_ids:
                            usage[rid] += tasks[assignment.task_id].demand
                    overloaded = {rid for rid, amount in usage.items()
                                  if amount > available[rid].capacity}
                    blockers = sorted(tid for tid in healthy if tid in result
                                      and overloaded.intersection(result[tid].resource_ids))
                    for healthy_id in blockers:
                        without_healthy = dict(trial)
                        del without_healthy[healthy_id]
                        partial = checked(without_healthy)
                        if partial is None:
                            break
                        if not partial.consistent:
                            continue
                        for replacement in candidates(healthy_id):
                            complete = dict(without_healthy)
                            complete[healthy_id] = replacement
                            validation = checked(complete)
                            if validation is None:
                                break
                            if (validation.consistent and validation.task_valid[task.task_id]
                                    and all(validation.task_valid[tid] for tid in healthy)):
                                result = complete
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
