"""四种单目标函数基准算法，共享候选、容量约束和评价预算。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from bisect import bisect_left
from heapq import heappush, heapreplace
from math import isfinite, prod
from random import Random
from time import perf_counter
from typing import Mapping

from ssw.loops import iter_loops
from ssw.models import (INFO_RELATIONS, LOOP_TEMPLATES, CombatLoop,
                        NetworkDefinition, NetworkState, ResourceNode)
from ssw.validation import validate_configuration


LOOP_TYPES = ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7")


@dataclass(frozen=True)
class CandidateCatalog:
    loops: Mapping[str, tuple[CombatLoop, ...]]
    counts: Mapping[tuple[str, str], int]
    sampled: bool
    per_type_limit: int | None


def _loop_value(loop: CombatLoop, resources: Mapping[str, ResourceNode],
                reliabilities: Mapping[str, float]) -> float:
    return prod(resources[rid].capability for rid in loop.resources) * prod(
        reliabilities[eid] for eid in loop.edge_ids if eid in reliabilities)


def build_catalog(network: NetworkDefinition, *, seed: int,
                  per_type_limit: int | None = None,
                  targets: tuple[str, ...] | None = None) -> CandidateCatalog:
    """穷举统计所有候选；有限采样时显式报告，不把样本冒充完整集合。"""
    resources = {node.node_id: node for node in network.nodes
                 if isinstance(node, ResourceNode)}
    reliabilities = {edge.edge_id: edge.reliability for edge in network.allowed_edges
                     if edge.relation in INFO_RELATIONS}
    all_loops: dict[str, tuple[CombatLoop, ...]] = {}
    counts: dict[tuple[str, str], int] = {}
    sampled = False
    node_types = {node.node_id: node.node_type for node in network.nodes}
    adjacency: dict[str, list] = {}
    for edge in network.allowed_edges:
        adjacency.setdefault(edge.source, []).append(edge)
    for outgoing in adjacency.values():
        outgoing.sort(key=lambda edge: (edge.target, edge.edge_id))
    target_ids = (tuple(node.node_id for node in network.nodes
                        if node.node_type == "T") if targets is None else targets)
    for target in target_ids:
        kept: list[CombatLoop] = []
        for loop_type in LOOP_TYPES:
            if per_type_limit is None:
                group = tuple(iter_loops(network, target, (loop_type,)))
                counts[target, loop_type] = len(group)
                kept.extend(group)
                continue
            if per_type_limit < 1:
                raise ValueError("per_type_limit must be positive")
            # 保留高效能候选及遍历全空间的均匀蓄水池样本；两部分大小明确记录。
            top_size = max(1, per_type_limit // 2)
            random_size = per_type_limit - top_size
            heap: list[tuple[float, int, tuple[str, ...], tuple[str, ...]]] = []
            reservoir: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
            rng = Random(f"{seed}:{target}:{loop_type}")
            count = 0
            template = LOOP_TEMPLATES[loop_type]
            path = [target]
            edge_path: list[str] = []

            def record(score: float) -> None:
                nonlocal count
                count += 1
                if len(heap) < top_size:
                    heappush(heap, (score, count, tuple(path), tuple(edge_path)))
                elif score > heap[0][0]:
                    heapreplace(heap, (score, count, tuple(path), tuple(edge_path)))
                if random_size:
                    if len(reservoir) < random_size:
                        reservoir.append((tuple(path), tuple(edge_path)))
                    else:
                        slot = rng.randrange(count)
                        if slot < random_size:
                            reservoir[slot] = (tuple(path), tuple(edge_path))

            def walk(index: int, score: float) -> None:
                if index == len(template) - 1:
                    if path[-1] == target:
                        record(score)
                    return
                expected = template[index + 1]
                for edge in adjacency.get(path[-1], ()):
                    if node_types[edge.target] != expected:
                        continue
                    if expected == "T":
                        if edge.target != target:
                            continue
                    elif edge.target in path:
                        continue
                    next_score = score
                    if expected != "T":
                        next_score *= resources[edge.target].capability
                    if edge.edge_id in reliabilities:
                        next_score *= reliabilities[edge.edge_id]
                    path.append(edge.target)
                    edge_path.append(edge.edge_id)
                    walk(index + 1, next_score)
                    path.pop()
                    edge_path.pop()

            walk(0, 1.0)
            counts[target, loop_type] = count
            if count > per_type_limit:
                sampled = True
            seen: set[str] = set()
            for node_ids, edge_ids in ([item[2:] for item in heap] + reservoir):
                loop_id = f"{loop_type}:{':'.join(node_ids)}"
                if loop_id not in seen:
                    kept.append(CombatLoop(loop_id, target, loop_type,
                                           node_ids, edge_ids))
                    seen.add(loop_id)
        all_loops[target] = tuple(kept)
    return CandidateCatalog(all_loops, counts, sampled, per_type_limit)


@dataclass(frozen=True)
class SearchResult:
    algorithm: str
    plan: Mapping[str, CombatLoop | None]
    best_p: float
    evaluations: int
    cpu_seconds: float
    convergence: tuple[tuple[int, float], ...]
    seed: int
    stop_reason: str


class SearchProblem:
    """固定未受扰任务；局部效能和统一容量限制对应同一个合法配置。"""

    def __init__(self, network: NetworkDefinition, damaged: NetworkState,
                 affected: tuple[str, ...], catalog: CandidateCatalog,
                 task_priorities: Mapping[str, float] | None = None):
        self.network = network
        self.damaged = damaged
        self.affected = affected
        self.resources = {node.node_id: node for node in network.nodes
                          if isinstance(node, ResourceNode)}
        self.weights = {node.node_id: node.task_weight for node in network.nodes
                        if node.node_type == "T"}
        self.task_priorities = {tid: 1.0 for tid in affected}
        if task_priorities is not None:
            if set(task_priorities) != set(affected) or any(
                    not isinstance(value, (int, float)) or not isfinite(value)
                    or value <= 0
                    for value in task_priorities.values()):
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
        self.used_base = Counter(rid for tid, rid in damaged.active_bindings()
                                 if tid not in affected)
        self.base_value = sum(
            self.weights[tid] * _loop_value(loop, self.resources, reliabilities)
            for tid, loop in self.fixed.items() if loop is not None) / self.denominator
        self.options: dict[str, tuple[CombatLoop, ...]] = {}
        self.option_ids: dict[str, frozenset[str]] = {}
        self.values: dict[str, float] = {}
        for tid in affected:
            healthy = []
            for loop in catalog.loops[tid]:
                if (all(rid in damaged.available_nodes for rid in loop.resources)
                        and all(eid in damaged.available_edges for eid in loop.edge_ids)
                        and all(self.used_base[rid] < self.resources[rid].capacity
                                for rid in loop.resources)):
                    healthy.append(loop)
                    self.values[loop.loop_id] = (
                        self.weights[tid] * _loop_value(loop, self.resources,
                                                        reliabilities) / self.denominator)
            self.options[tid] = tuple(sorted(healthy,
                                             key=lambda loop: (-self.values[loop.loop_id],
                                                               loop.loop_id)))
            self.option_ids[tid] = frozenset(loop.loop_id for loop in self.options[tid])

    def feasible(self, loop: CombatLoop, used: Counter[str]) -> bool:
        return all(used[rid] < self.resources[rid].capacity
                   for rid in loop.resources)

    def take(self, loop: CombatLoop, used: Counter[str]) -> None:
        used.update(loop.resources)

    def available_usage(self) -> Counter[str]:
        """Occupancy from unaffected tasks after releasing every affected old binding."""
        return self.used_base.copy()

    def repair(self, proposed: Mapping[str, CombatLoop | None]
               ) -> dict[str, CombatLoop | None]:
        used = self.available_usage()
        result: dict[str, CombatLoop | None] = {}
        for tid in self.affected:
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

    def check(self, plan: Mapping[str, CombatLoop | None]) -> bool:
        from dataclasses import replace
        assignments = self.damaged.assignment_map()
        if set(plan) != set(self.affected):
            return False
        assignments.update(plan)
        loops = [loop for loop in assignments.values() if loop is not None]
        prepared = self.damaged.prepared_resources | frozenset(
            rid for loop in loops for rid in loop.resources)
        info_ids = {edge.edge_id for edge in self.network.allowed_edges
                    if edge.relation in INFO_RELATIONS}
        configured = self.damaged.configured_info_edges | frozenset(
            eid for loop in loops for eid in loop.edge_ids if eid in info_ids)
        state = replace(self.damaged, assignments=tuple(sorted(assignments.items())),
                        prepared_resources=prepared, configured_info_edges=configured,
                        staged_bindings=frozenset(), released_bindings=frozenset(),
                        pending_loops=())
        check = validate_configuration(self.network, state)
        return check.is_legal and all(check.target_operational[tid]
                                      for tid, loop in plan.items() if loop is not None)


def search(problem: SearchProblem, algorithm: str, *, seed: int,
           budget: int = 5000) -> SearchResult:
    if algorithm not in ("RA", "Greedy", "GA", "ACO") or budget < 1:
        raise ValueError("unknown algorithm or invalid budget")
    rng = Random(seed)
    started = perf_counter()
    best = {tid: None for tid in problem.affected}
    best_p = problem.value(best)
    convergence: list[tuple[int, float]] = []
    evaluated = 0

    def draw(tid: str) -> CombatLoop | None:
        options = problem.options[tid]
        index = rng.randrange(len(options) + 1)
        return options[index] if index < len(options) else None

    def assess(plan: Mapping[str, CombatLoop | None]) -> float:
        nonlocal evaluated, best_p, best
        if evaluated >= budget:
            raise RuntimeError("objective evaluation budget exceeded")
        valid = problem.repair(plan)
        value = problem.value(valid)
        evaluated += 1
        if value > best_p + 1e-15:
            best, best_p = valid, value
        convergence.append((evaluated, best_p))
        return value

    if algorithm == "RA":
        for _ in range(budget):
            used = problem.used_base.copy()
            proposed: dict[str, CombatLoop | None] = {}
            order = list(problem.affected)
            rng.shuffle(order)
            for tid in order:
                choices = problem.options[tid]
                if not choices:
                    proposed[tid] = None
                    continue
                # 候选已由共享目录随机覆盖全空间；单次求解只做预算内采样。
                offset = rng.randrange(len(choices))
                loop = next((choices[(offset + i) % len(choices)]
                             for i in range(len(choices))
                             if problem.feasible(choices[(offset + i) % len(choices)],
                                                 used)), None)
                proposed[tid] = loop
                if loop is not None:
                    problem.take(loop, used)
            assess(proposed)
    elif algorithm == "Greedy":
        used = problem.used_base.copy()
        current = best.copy()
        while evaluated < budget:
            winner: tuple[float, str, CombatLoop] | None = None
            for tid in problem.affected:
                if current[tid] is not None:
                    continue
                for loop in problem.options[tid]:
                    if not problem.feasible(loop, used):
                        continue
                    assess({**current, tid: loop})
                    item = (problem.values[loop.loop_id], tid, loop)
                    if winner is None or item[0] > winner[0] or (
                            item[0] == winner[0] and (tid, loop.loop_id) <
                            (winner[1], winner[2].loop_id)):
                        winner = item
                    if evaluated >= budget:
                        break
                if evaluated >= budget:
                    break
            if winner is None or winner[0] <= 0:
                break
            _, tid, loop = winner
            current[tid] = loop
            problem.take(loop, used)
    elif algorithm == "GA":
        pop_size = min(50, budget)
        population = []
        for _ in range(pop_size):
            gene = {tid: draw(tid)
                    for tid in problem.affected}
            population.append((assess(gene), problem.repair(gene)))
        generation = 1
        while evaluated < budget and generation < 100:
            elite = max(population, key=lambda item: item[0])
            next_population = [elite]
            while len(next_population) < pop_size and evaluated < budget:
                p1 = max(rng.sample(population, min(3, len(population))), key=lambda x: x[0])[1]
                p2 = max(rng.sample(population, min(3, len(population))), key=lambda x: x[0])[1]
                child = dict(p1)
                if rng.random() < .8:
                    cut = rng.randrange(len(problem.affected) + 1)
                    for tid in problem.affected[cut:]:
                        child[tid] = p2[tid]
                for tid in problem.affected:
                    if rng.random() < .1:
                        child[tid] = draw(tid)
                valid = problem.repair(child)
                next_population.append((assess(valid), valid))
            population = next_population
            generation += 1
    else:
        pheromone = {(tid, loop.loop_id): 1.0
                     for tid in problem.affected for loop in problem.options[tid]}
        iteration = 0
        while evaluated < budget and iteration < 100:
            round_best: tuple[float, Mapping[str, CombatLoop | None]] | None = None
            weighted = {}
            for tid in problem.affected:
                cumulative = []
                total = 0.0
                for loop in problem.options[tid]:
                    total += (pheromone[tid, loop.loop_id]
                              * max(problem.values[loop.loop_id], 1e-9) ** 2)
                    cumulative.append(total)
                weighted[tid] = (cumulative, total)
            for _ in range(min(50, budget - evaluated)):
                used = problem.used_base.copy()
                proposed = {}
                for tid in problem.affected:
                    options = problem.options[tid]
                    if not options:
                        proposed[tid] = None
                        continue
                    cumulative, total = weighted[tid]
                    chosen = None
                    for _attempt in range(12):
                        candidate = options[bisect_left(cumulative, rng.random() * total)]
                        if problem.feasible(candidate, used):
                            chosen = candidate
                            break
                    if chosen is None:
                        feasible = [loop for loop in options
                                    if problem.feasible(loop, used)]
                        if feasible:
                            weights = [pheromone[tid, loop.loop_id]
                                       * max(problem.values[loop.loop_id], 1e-9) ** 2
                                       for loop in feasible]
                            chosen = rng.choices(feasible, weights=weights, k=1)[0]
                    if chosen is None:
                        proposed[tid] = None
                        continue
                    proposed[tid] = chosen
                    problem.take(chosen, used)
                value = assess(proposed)
                if round_best is None or value > round_best[0]:
                    round_best = (value, proposed)
            for key in pheromone:
                pheromone[key] = max(1e-9, .8 * pheromone[key])
            if round_best:
                for tid, loop in round_best[1].items():
                    if loop is not None:
                        pheromone[tid, loop.loop_id] += round_best[0]
            iteration += 1
    if not problem.check(best):
        raise AssertionError("algorithm returned an illegal configuration")
    return SearchResult(algorithm, best, best_p, evaluated,
                        perf_counter() - started, tuple(convergence), seed,
                        "BUDGET" if evaluated >= budget else
                        "GENERATIONS" if algorithm == "GA" else
                        "ITERATIONS" if algorithm == "ACO" else
                        "NO_POSITIVE_GAIN")
