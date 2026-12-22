"""RA, Greedy, GA and ACO capability-evaluation search strategies."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from random import Random
from time import perf_counter
from typing import Mapping

from ssw.models import CombatLoop

from .problem import CapabilityEvaluationProblem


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
    repaired_drops: int = 0


def search(problem: CapabilityEvaluationProblem, algorithm: str, *, seed: int,
           budget: int = 5000) -> SearchResult:
    if algorithm not in ("RA", "Greedy", "GA", "ACO") or budget < 1:
        raise ValueError("unknown algorithm or invalid budget")
    rng = Random(seed)
    started = perf_counter()
    best = {tid: None for tid in problem.affected}
    best_p = problem.value(best)
    convergence: list[tuple[int, float]] = []
    evaluated = 0
    repaired_drops = 0

    def draw(tid: str) -> CombatLoop | None:
        options = problem.options[tid]
        index = rng.randrange(len(options) + 1)
        return options[index] if index < len(options) else None

    def assess(plan: Mapping[str, CombatLoop | None]
               ) -> tuple[float, dict[str, CombatLoop | None]]:
        nonlocal evaluated, best_p, best, repaired_drops
        if evaluated >= budget:
            raise RuntimeError("objective evaluation budget exceeded")
        valid = problem.repair(plan)
        repaired_drops += sum(loop is not None and valid[tid] is None
                              for tid, loop in plan.items())
        value = problem.value(valid)
        evaluated += 1
        if value > best_p + 1e-15:
            best, best_p = valid, value
        convergence.append((evaluated, best_p))
        return value, valid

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
                # 独立均匀拒绝采样：首次命中的可行循环在可行集合上均匀。
                # 命中率低时回退全量筛选，仍保持同一均匀分布。
                loop = None
                for _try in range(min(32, len(choices))):
                    candidate = choices[rng.randrange(len(choices))]
                    if problem.feasible(candidate, used):
                        loop = candidate
                        break
                if loop is None:
                    feasible = [candidate for candidate in choices
                                if problem.feasible(candidate, used)]
                    loop = rng.choice(feasible) if feasible else None
                proposed[tid] = loop
                if loop is not None:
                    problem.take(loop, used)
            assess(proposed)
    elif algorithm == "Greedy":
        used = problem.used_base.copy()
        current = best.copy()
        current_value = problem.value(current)
        while evaluated < budget:
            winner: tuple[float, str, CombatLoop] | None = None
            for tid in problem.affected:
                if current[tid] is not None:
                    continue
                for loop in problem.options[tid]:
                    if not problem.feasible(loop, used):
                        continue
                    trial_value, _ = assess({**current, tid: loop})
                    item = (trial_value - current_value, tid, loop)
                    if winner is None or item[0] > winner[0] or (
                            item[0] == winner[0] and (tid, loop.loop_id) <
                            (winner[1], winner[2].loop_id)):
                        winner = item
                    # 同一目标的候选按效能降序排列；固定其余目标时，
                    # 第一条容量可行循环已是该目标的最大真实边际增益。
                    break
                if evaluated >= budget:
                    break
            if winner is None or winner[0] <= 0:
                break
            _, tid, loop = winner
            current[tid] = loop
            problem.take(loop, used)
            current_value += winner[0]
    elif algorithm == "GA":
        pop_size = min(50, budget)
        population = []
        for _ in range(pop_size):
            gene = {tid: draw(tid)
                    for tid in problem.affected}
            population.append(assess(gene))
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
                next_population.append(assess(child))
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
                value, valid = assess(proposed)
                if round_best is None or value > round_best[0]:
                    round_best = (value, valid)
            for key in pheromone:
                pheromone[key] = max(1e-9, .8 * pheromone[key])
            if round_best:
                for tid, loop in round_best[1].items():
                    if loop is not None:
                        pheromone[tid, loop.loop_id] += max(
                            0.0, round_best[0] - problem.base_value)
            iteration += 1
    if not problem.check(best):
        raise AssertionError("algorithm returned an illegal configuration")
    return SearchResult(algorithm, best, best_p, evaluated,
                        perf_counter() - started, tuple(convergence), seed,
                        "BUDGET" if evaluated >= budget else
                        "GENERATIONS" if algorithm == "GA" else
                        "ITERATIONS" if algorithm == "ACO" else
                        "NO_POSITIVE_GAIN", repaired_drops)
