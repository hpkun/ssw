"""Single-objective capability evaluation problem."""

from __future__ import annotations

from math import isfinite
from typing import Mapping

from ssw.models import INFO_RELATIONS, CombatLoop, NetworkDefinition, NetworkState

from ..common.assignment_constraints import AssignmentContext
from ..common.candidate_catalog import CandidateCatalog, _loop_value


class CapabilityEvaluationProblem(AssignmentContext):
    """固定未受扰任务；局部效能和统一容量限制对应同一个合法配置。"""

    def __init__(self, network: NetworkDefinition, damaged: NetworkState,
                 affected: tuple[str, ...], catalog: CandidateCatalog,
                 task_priorities: Mapping[str, float] | None = None):
        super().__init__(network, damaged, affected)
        self.weights = {node.node_id: node.task_weight for node in network.nodes
                        if node.node_type == "T"}
        # 第四章四个单目标基准只使用 weights；补丁算法保留显式优先级接口。
        self.task_priorities = {tid: self.weights[tid] for tid in affected}
        if task_priorities is not None:
            if set(task_priorities) != set(affected) or any(
                    not isinstance(value, (int, float)) or not isfinite(value)
                    or value <= 0 for value in task_priorities.values()):
                raise ValueError("task priorities must cover affected targets with positive weights")
            self.task_priorities.update(task_priorities)
        self.denominator = sum(self.weights.values())
        reliabilities = {edge.edge_id: edge.reliability for edge in network.allowed_edges
                         if edge.relation in INFO_RELATIONS}
        fixed = damaged.assignment_map()
        self.fixed = {tid: loop for tid, loop in fixed.items() if tid not in affected}
        self.old_resources = {tid: (damaged.assigned_loop(tid).resources
                                    if damaged.assigned_loop(tid) else ())
                              for tid in affected}
        self.repair_order = tuple(sorted(affected, key=lambda tid: (
            -self.weights[tid] * (_loop_value(damaged.assigned_loop(tid),
                                             self.resources, reliabilities)
                                  if damaged.assigned_loop(tid) else 0.0), tid)))
        self.base_value = sum(
            self.weights[tid] * _loop_value(loop, self.resources, reliabilities)
            for tid, loop in self.fixed.items() if loop is not None) / self.denominator
        self.options: dict[str, tuple[CombatLoop, ...]] = {}
        self.option_ids: dict[str, frozenset[str]] = {}
        self.values: dict[str, float] = {}
        for tid in affected:
            healthy = []
            for loop in catalog.loops[tid]:
                if self.candidate_is_available(loop):
                    healthy.append(loop)
                    self.values[loop.loop_id] = (
                        self.weights[tid] * _loop_value(loop, self.resources,
                                                        reliabilities) / self.denominator)
            self.options[tid] = tuple(sorted(healthy,
                                             key=lambda loop: (-self.values[loop.loop_id],
                                                               loop.loop_id)))
            self.option_ids[tid] = frozenset(loop.loop_id for loop in self.options[tid])

    def repair(self, proposed: Mapping[str, CombatLoop | None]
               ) -> dict[str, CombatLoop | None]:
        used = self.available_usage()
        result: dict[str, CombatLoop | None] = {}
        for tid in self.repair_order:
            loop = proposed.get(tid)
            if (loop is not None and loop.loop_id in self.option_ids[tid]
                    and self.feasible(loop, used)):
                result[tid] = loop
                self.take(loop, used)
            else:
                result[tid] = None
        return result

    def value(self, plan: Mapping[str, CombatLoop | None]) -> float:
        return self.base_value + sum(self.values[loop.loop_id]
                                     for loop in plan.values() if loop is not None)

