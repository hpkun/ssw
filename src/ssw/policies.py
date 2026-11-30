"""确定性的运行参考机制。"""

from itertools import product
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
        if {a.task_id for a in current} != task_ids or len(current) != len(task_ids):
            return None
        result = {a.task_id: a for a in current}
        before = validate_configuration(network, current)
        if before.valid:
            return None
        resources = {
            kind: sorted((r.resource_id for r in network.resources if r.function_type == kind))
            for kind in ("S", "D", "A")
        }
        for task in sorted(network.tasks, key=lambda t: t.task_id):
            if before.task_valid[task.task_id]:
                continue
            old = result[task.task_id]
            # 保留未失效的绑定优先；候选三元组仍由统一校验器判定。
            choices = []
            for old_id, kind in zip(old.resource_ids, ("S", "D", "A")):
                ids = resources[kind].copy()
                if old_id in ids:
                    ids.remove(old_id)
                    ids.insert(0, old_id)
                choices.append(ids)
            found = False
            for ids in product(*choices):
                proposal = Assignment(task.task_id, *ids)
                trial = dict(result)
                trial[task.task_id] = proposal
                check = validate_configuration(network, trial.values())
                if check.task_valid[task.task_id] and all(
                    check.task_valid[tid] for tid, valid in before.task_valid.items() if valid
                ):
                    result = trial
                    found = True
                    break
            if not found:
                return None
        planned = tuple(result[task.task_id] for task in sorted(network.tasks, key=lambda t: t.task_id))
        return planned if planned != tuple(sorted(current, key=lambda a: a.task_id)) and validate_configuration(network, planned).valid else None
