"""四维 16 项原始指标；保留原始 NA，不进行赋权。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Mapping

from ..constraints import validate_configuration
from ..disturbances import affected_tasks
from ..effectiveness import network_effectiveness, task_effectiveness
from ..models import Environment, State, Trace
from ..paths import enumerate_task_paths


@dataclass(frozen=True)
class RawEvaluation:
    status: str
    metrics: Mapping[str, float | None]
    P0: float
    Pd: float
    Pr: float
    Pmin: float
    affected: tuple[str, ...]
    recovered: tuple[str, ...]
    fully_recovered: tuple[str, ...]
    final_valid: bool
    t_min: float
    t_r: float | None
    ATR_unclipped: float | None
    NER_unclipped: float | None


def _gini(values: list[float]) -> float:
    if not values or sum(values) == 0:
        return 0.0
    ordered = sorted(values)
    return sum((2 * i - len(values) - 1) * value
               for i, value in enumerate(ordered, 1)) / (len(values) * sum(values))


def potential(env: Environment, damaged: State) -> dict[str, float]:
    """对全体任务统计局部替代潜力；不假装已解决联合竞争。"""
    nodes, tasks = env.node_map(), env.task_map()
    old = env.initial_state.assignment_map()
    active = {tid for tid in tasks if task_effectiveness(env, damaged, tid) > 0}
    counts, plan_counts = [], []
    for tid in tasks:
        task = tasks[tid]
        background: Counter[str] = Counter(
            rid for other, path in damaged.assignments
            if other != tid and other in active and path is not None
            for rid in path.resources)
        for index, kind in enumerate("SDI"):
            counts.append(sum(node.kind == kind and
                              node.node_id != old[tid].resources[index] and
                              node.node_id in damaged.available_nodes and
                              node.capability >= task.min_capability[index] and
                              background[node.node_id] < node.capacity
                              for node in env.nodes))
        alternatives = enumerate_task_paths(env, tid, damaged)
        plan_counts.append(sum(path != old[tid] and all(
            background[rid] < nodes[rid].capacity for rid in path.resources)
                               for path in alternatives))
    return dict(RSC=sum(count > 0 for count in counts) / len(counts),
                NAR=mean(counts),
                LCR=sum(count > 0 for count in plan_counts) / len(plan_counts),
                ALN=mean(plan_counts))


def recovery_times(trace: Trace) -> tuple[float, float | None, float]:
    """谷底首次出现时刻、最终效能首次稳定时刻及谷底效能。"""
    points = trace.snapshots
    minimum = min(point.P for point in points)
    t_min = next(point.time_s for point in points if abs(point.P - minimum) <= 1e-12)
    final_p = points[-1].P
    if not trace.completed or final_p <= minimum + 1e-12:
        return t_min, None, minimum
    for index, point in enumerate(points):
        if abs(point.P - final_p) <= 1e-12 and all(
            abs(later.P - final_p) <= 1e-12 for later in points[index:]
        ):
            return t_min, point.time_s, minimum
    return t_min, None, minimum


def evaluate_trace(env: Environment, trace: Trace) -> RawEvaluation:
    before, damaged, final = trace.before, trace.damaged, trace.final
    affected = affected_tasks(env, before, damaged)
    p0, pd, pr = (network_effectiveness(env, state)
                  for state in (before, damaged, final))
    values: dict[str, float | None] = potential(env, damaged)
    restored = tuple(tid for tid in affected if
                     task_effectiveness(env, final, tid) >
                     task_effectiveness(env, damaged, tid) + 1e-12)
    complete = tuple(tid for tid in affected if
                     task_effectiveness(env, final, tid) + 1e-12 >=
                     task_effectiveness(env, before, tid))
    t_min, t_r, p_min = recovery_times(trace)
    depths = []
    unbounded_depths = []
    for tid in affected:
        lost = (task_effectiveness(env, before, tid) -
                task_effectiveness(env, damaged, tid))
        gained = (task_effectiveness(env, final, tid) -
                  task_effectiveness(env, damaged, tid))
        unbounded_depths.append(gained / lost)
        depths.append(min(1.0, max(0.0, gained / lost)))
    operations = trace.operations
    divisor = len(env.tasks)
    values.update(
        Tplan=trace.planning_s,
        Texec=(trace.t_f - trace.t_es if trace.t_f is not None and
               trace.t_es is not None else None),
        Vrec=((pr - p_min) / (t_r - t_min) if t_r is not None and
              t_r > t_min + 1e-12 else 0.0),
        Svalid=(1.0 if trace.plan_valid else 0.0) if trace.t_ps is not None else None,
        TCR=len(restored) / len(affected) if affected else None,
        ATR=mean(depths) if depths else None,
        NER=(min(1.0, max(0.0, (pr - pd) / (p0 - pd)))
             if p0 > pd + 1e-12 else None),
        FTR=len(complete) / len(affected) if affected else None,
        CAI=sum(op.cost for op in operations if op.operation_type == "RESOURCE_ACTIVATE") / divisor,
        CBI=sum(op.cost for op in operations if op.operation_type in
                {"TASK_BIND", "TASK_UNBIND"}) / divisor,
        CLI=sum(op.cost for op in operations if op.operation_type in
                {"SD_LINK_ENABLE", "SD_LINK_DISABLE"}) / divisor,
    )
    load: Counter[str] = Counter(rid for tid, path in final.assignments
                                 if path is not None and
                                 task_effectiveness(env, final, tid) > 0
                                 for rid in path.resources)
    by_kind = {kind: [load[node.node_id] / node.capacity for node in env.nodes
                      if node.kind == kind and node.node_id in final.available_nodes]
               for kind in "SDI"}
    values["RLB"] = mean(1 - _gini(by_kind[kind]) for kind in "SDI")
    final_valid = trace.completed and validate_configuration(env, final).valid
    status = ("NO_EFFECT" if not affected else "WINDOW_LIMITED"
              if not trace.completed else "NO_RECOVERY"
              if pr <= pd + 1e-12 else "VALID")
    return RawEvaluation(status, values, p0, pd, pr, p_min, affected, restored,
                         complete, final_valid, t_min, t_r,
                         mean(unbounded_depths) if unbounded_depths else None,
                         (pr-pd)/(p0-pd) if p0>pd+1e-12 else None)
