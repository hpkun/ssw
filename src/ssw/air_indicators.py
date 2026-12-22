"""V1.1 四维 17 项指标及统一 NA 口径。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite, log
from statistics import mean
from typing import Iterable, Mapping

from .air_defense import (Environment, State, enumerate_task_paths,
                          network_effectiveness, task_effectiveness,
                          validate_configuration)
from .air_simulation import Trace, affected_tasks


DIMENSIONS = {
    "potential": ("RSC", "NAR", "LCR", "ALN"),
    "efficiency": ("Tresp", "Tplan", "Texec", "Vrec"),
    "effectiveness": ("Svalid", "TCR", "ATR", "NER", "FTR"),
    "economy": ("CAI", "CBI", "CLI", "RLB"),
}
AHP_LOCAL = {
    "potential": (.1601, .0954, .4673, .2772),
    "efficiency": (.2562, .1078, .1644, .4717),
    "effectiveness": (.1429, .1429, .2857, .2857, .1429),
    "economy": (.2270, .2270, .1223, .4236),
}
AHP_TOP = {"potential": .2, "efficiency": .2,
           "effectiveness": .4, "economy": .2}
AHP_MATRICES = {
    "top": ((1, 1, .5, 1), (1, 1, .5, 1),
            (2, 2, 1, 2), (1, 1, .5, 1)),
    "potential": ((1, 2, 1/3, .5), (.5, 1, .25, 1/3),
                  (3, 4, 1, 2), (2, 3, .5, 1)),
    "efficiency": ((1, 2, 2, .5), (.5, 1, .5, .25),
                   (.5, 2, 1, 1/3), (2, 4, 3, 1)),
    "effectiveness": ((1, 1, .5, .5, 1), (1, 1, .5, .5, 1),
                      (2, 2, 1, 1, 2), (2, 2, 1, 1, 2),
                      (1, 1, .5, .5, 1)),
    "economy": ((1, 1, 2, .5), (1, 1, 2, .5),
                (.5, .5, 1, 1/3), (2, 2, 3, 1)),
}
REFERENCES = {"NAR": 1, "ALN": 1, "Vrec": .05,
              "Tresp": 5, "Tplan": 1, "Texec": 8,
              "CAI": 3, "CBI": 2, "CLI": 2}
LOWER_IS_BETTER = frozenset(("Tresp", "Tplan", "Texec", "CAI", "CBI", "CLI"))


def ahp_weights(matrix: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], float]:
    """幂迭代求主特征向量并返回 Saaty 一致性比率。"""
    n = len(matrix)
    if n < 2 or any(len(row) != n for row in matrix):
        raise ValueError("AHP matrix must be square")
    for i in range(n):
        for j in range(n):
            if matrix[i][j] <= 0 or abs(matrix[i][j] * matrix[j][i] - 1) > 1e-9:
                raise ValueError("AHP matrix must be positive reciprocal")
    weights = [1 / n] * n
    for _ in range(10000):
        product = [sum(value * weight for value, weight in zip(row, weights))
                   for row in matrix]
        updated = [value / sum(product) for value in product]
        if max(abs(a - b) for a, b in zip(weights, updated)) < 1e-13:
            weights = updated
            break
        weights = updated
    eigenvalue = mean(sum(value * weight for value, weight in zip(row, weights)) / weights[i]
                      for i, row in enumerate(matrix))
    random_index = {2: 0, 3: .58, 4: .90, 5: 1.12}
    cr = (eigenvalue - n) / ((n - 1) * random_index[n]) if n > 2 else 0.0
    return tuple(weights), cr


# 以真实判断矩阵特征向量作为计算权重，表中四位小数仅用于展示。
AHP_LOCAL = {name: ahp_weights(AHP_MATRICES[name])[0] for name in DIMENSIONS}


@dataclass(frozen=True)
class RawEvaluation:
    status: str
    metrics: Mapping[str, float | None]
    P0: float
    Pd: float
    Pr: float
    affected: tuple[str, ...]
    recovered: tuple[str, ...]
    fully_recovered: tuple[str, ...]
    final_valid: bool


def _gini(values: list[float]) -> float:
    if not values or sum(values) == 0:
        return 0.0
    ordered = sorted(values)
    return sum((2 * i - len(values) - 1) * value
               for i, value in enumerate(ordered, 1)) / (len(values) * sum(values))


def _background_load(env: Environment, state: State,
                     affected: set[str]) -> Counter[str]:
    usage: Counter[str] = Counter()
    for tid, path in state.assignments:
        if tid not in affected and path is not None:
            usage.update(path.resources)
    return usage


def _potential(env: Environment, damaged: State,
               affected: tuple[str, ...]) -> dict[str, float | None]:
    if not affected:
        return {name: None for name in DIMENSIONS["potential"]}
    nodes = env.node_map()
    tasks = env.task_map()
    background = _background_load(env, damaged, set(affected))
    old = env.initial_state.assignment_map()
    counts = []
    plan_counts = []
    for task_id in affected:
        task = tasks[task_id]
        for index, kind in enumerate("SDI"):
            counts.append(sum(node.kind == kind and
                              node.node_id != old[task_id].resources[index] and
                              node.node_id in damaged.available_nodes and
                              node.capability >= task.min_capability[index] and
                              background[node.node_id] < node.capacity
                              for node in env.nodes))
        candidates = enumerate_task_paths(env, task_id, damaged)
        plan_counts.append(sum(path != old[task_id] and all(
            background[rid] < nodes[rid].capacity for rid in path.resources)
                               for path in candidates))
    return dict(RSC=sum(count > 0 for count in counts) / len(counts),
                NAR=sum(counts) / len(counts),
                LCR=sum(count > 0 for count in plan_counts) / len(plan_counts),
                ALN=sum(plan_counts) / len(plan_counts))


def _final_legality(env: Environment, state: State) -> bool:
    from dataclasses import replace
    assignments = state.assignment_map()
    for task_id in assignments:
        if task_effectiveness(env, state, task_id) == 0:
            assignments[task_id] = None
    return validate_configuration(env, replace(
        state, assignments=tuple(sorted(assignments.items())))).valid


def evaluate_trace(env: Environment, trace: Trace, *, attempted: bool,
                   plan_seconds: float | None) -> RawEvaluation:
    """原始指标只取统一网络状态、任务路径和已生效事件。"""
    before, damaged, final = trace.before, trace.damaged, trace.final
    affected = affected_tasks(env, before, damaged)
    p0 = network_effectiveness(env, before)
    pd = network_effectiveness(env, damaged)
    pr = network_effectiveness(env, final)
    values = _potential(env, damaged, affected)
    affected_n = len(affected)
    restored = tuple(tid for tid in affected
                     if task_effectiveness(env, final, tid) >
                     task_effectiveness(env, damaged, tid) + 1e-12)
    complete = tuple(tid for tid in affected if
                     task_effectiveness(env, final, tid) + 1e-12 >=
                     task_effectiveness(env, before, tid))
    operations = trace.operations
    t0 = trace.faults[0].time_s
    t_first = operations[0].time_s if operations else None
    t_final = operations[-1].time_s if operations else None
    costs = dict(CAI=sum(op.cost for op in operations if op.kind == "RESOURCE_ACTIVATE"),
                 CBI=sum(op.cost for op in operations if op.kind in
                         ("TASK_BIND", "TASK_UNBIND")),
                 CLI=sum(op.cost for op in operations if op.kind in
                         ("SD_LINK_ENABLE", "SD_LINK_DISABLE")))
    depths = []
    for tid in affected:
        lost = (task_effectiveness(env, before, tid) -
                task_effectiveness(env, damaged, tid))
        gained = (task_effectiveness(env, final, tid) -
                  task_effectiveness(env, damaged, tid))
        depths.append(min(1.0, max(0.0, gained / lost)))
    values.update(Tresp=(t_first - t0 if t_first is not None else None),
                  Tplan=(plan_seconds if attempted else None),
                  Texec=(t_final - t0 if t_final is not None and
                         trace.completed else None),
                  Vrec=((pr - pd) / (t_final - t0) if restored and
                        t_final is not None and t_final > t0 else 0.0),
                  Svalid=(1.0 if trace.plan_valid else 0.0) if attempted else None,
                  TCR=(len(restored) / affected_n if affected_n else None),
                  ATR=(mean(depths) if depths else None),
                  NER=(min(1.0, max(0.0, (pr - pd) / (p0 - pd)))
                       if p0 > pd + 1e-12 else None),
                  FTR=(len(complete) / affected_n if affected_n else None))
    values.update({key: value / affected_n if affected_n else None
                   for key, value in costs.items()})
    valid_paths = {tid: path for tid, path in final.assignments
                   if path is not None and task_effectiveness(env, final, tid) > 0}
    load: Counter[str] = Counter(rid for path in valid_paths.values()
                                 for rid in path.resources)
    by_kind = {kind: [load[node.node_id] / node.capacity for node in env.nodes
                      if node.kind == kind and node.node_id in final.available_nodes]
               for kind in "SDI"}
    values["RLB"] = mean(1 - _gini(by_kind[kind]) for kind in "SDI")
    status = ("NO_EFFECT" if not affected else "WINDOW_LIMITED"
              if not trace.completed
              else "NO_RECOVERY" if not restored else "VALID")
    return RawEvaluation(status, values, p0, pd, pr, affected, restored,
                         complete, _final_legality(env, final))


def normalize(metrics: Mapping[str, float | None],
              references: Mapping[str, float] = REFERENCES, *,
              structural_missing: frozenset[str] = frozenset(),
              baseline: bool = False
              ) -> dict[str, float | None]:
    """保留原始 NA；仅把已确认的结构性失败映射为评价零分。"""
    result = {}
    for name in (indicator for group in DIMENSIONS.values() for indicator in group):
        value = metrics[name]
        if value is None:
            if baseline:
                result[name] = None
            elif name in structural_missing:
                result[name] = 0.0
            else:
                raise ValueError(f"unexpected missing indicator: {name}")
        elif not isfinite(value):
            raise ValueError(f"non-finite indicator: {name}")
        elif name in LOWER_IS_BETTER:
            result[name] = 1 / (1 + value / references[name])
        elif name in ("NAR", "ALN", "Vrec"):
            result[name] = value / (value + references[name])
        else:
            result[name] = min(1.0, max(0.0, value))
    return result


def entropy_weights(samples: Iterable[Mapping[str, object]]) -> dict[str, tuple[float, ...]]:
    """四种重构策略使用同一批完整样本；整维无差异时退回 AHP。"""
    rows = tuple(row for row in samples if row.get("strategy") != "M0")
    names_all = tuple(name for group in DIMENSIONS.values() for name in group)
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id", f"row[{index}]")
        for name in names_all:
            value = row.get(name)
            if not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{sample_id}: invalid normalized {name}={value!r}")
    output = {}
    for dimension, names in DIMENSIONS.items():
        if len(rows) < 2:
            output[dimension] = AHP_LOCAL[dimension]
            continue
        columns = [[float(row[name]) for row in rows] for name in names]
        differences = []
        for column in columns:
            total = sum(column)
            if total == 0 or len(set(column)) == 1:
                differences.append(0.0)
                continue
            probabilities = [value / total for value in column]
            entropy = -sum(p * log(p) for p in probabilities if p > 0) / log(len(column))
            differences.append(max(0.0, 1 - entropy))
        output[dimension] = (tuple(value / sum(differences) for value in differences)
                             if sum(differences) > 0 else AHP_LOCAL[dimension])
    return output


def combine_weights(entropy: Mapping[str, tuple[float, ...]],
                    alpha: float = .5) -> dict[str, tuple[float, ...]]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha outside [0,1]")
    combined = {}
    for dimension, subjective in AHP_LOCAL.items():
        objective = entropy[dimension]
        if len(objective) != len(subjective) or any(
            not isfinite(value) or value < 0 for value in objective
        ) or abs(sum(objective) - 1) > 1e-9:
            raise ValueError(f"invalid entropy weights: {dimension}")
        if objective == subjective:
            combined[dimension] = subjective
            continue
        products = [a ** alpha * e ** (1 - alpha)
                    for a, e in zip(subjective, objective)]
        if sum(products) == 0:
            combined[dimension] = tuple(value / sum(subjective) for value in subjective)
        else:
            combined[dimension] = tuple(value / sum(products) for value in products)
    return combined


def comprehensive(raw: RawEvaluation, normalized: Mapping[str, float | None],
                  weights: Mapping[str, tuple[float, ...]], *,
                  baseline: bool = False) -> dict:
    if baseline:  # M0：自然状态对照，没有重构方案评分。
        return dict(dimensions={name: None for name in DIMENSIONS},
                    Q=None, gate=False, Q_star=0.0)
    scores = {}
    for dimension, names in DIMENSIONS.items():
        values = [normalized.get(name) for name in names]
        if (len(weights[dimension]) != len(names) or
                abs(sum(weights[dimension]) - 1) > 1e-9 or any(
            not isinstance(value, (int, float)) or not isfinite(value) or
            not 0 <= value <= 1
            for value in values
        )):
            raise ValueError(f"incomplete normalized indicators: {dimension}")
        scores[dimension] = sum(value * weight for value, weight in
                                zip(values, weights[dimension]))
    q = sum(AHP_TOP[name] * scores[name] for name in DIMENSIONS)
    gate = raw.final_valid and bool(raw.recovered)
    return dict(dimensions=scores, Q=q, gate=gate, Q_star=q if gate else 0.0)
