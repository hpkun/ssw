"""固定环境的五种评价对照输入；只优化 P，不读取评价得分。"""

from __future__ import annotations

from random import Random

from .air_defense import (Environment, State, TaskPath, enumerate_task_paths,
                          network_effectiveness, validate_configuration)
from .air_simulation import affected_tasks, proposed_state


NAMES = ("M0", "RA", "Greedy", "GA", "ACO")


def _catalog(env: Environment, damaged: State) -> dict[str, tuple[TaskPath | None, ...]]:
    return {tid: (None, *enumerate_task_paths(env, tid, damaged))
            for tid in affected_tasks(env, env.initial_state, damaged)}


def _repair(env: Environment, damaged: State,
            selections: dict[str, TaskPath | None]) -> dict[str, TaskPath | None]:
    result: dict[str, TaskPath | None] = {}
    for tid in sorted(selections):
        candidate = selections[tid]
        tentative = {**result, tid: candidate}
        if validate_configuration(env, proposed_state(env, damaged, tentative)).valid:
            result[tid] = candidate
        else:
            result[tid] = None
    return result


def _value(env: Environment, damaged: State,
           plan: dict[str, TaskPath | None]) -> float:
    return network_effectiveness(env, proposed_state(env, damaged, plan))


def plan(env: Environment, damaged: State, name: str, *, seed: int,
         budget: int = 100) -> dict[str, TaskPath | None]:
    """每种策略在同一候选目录、容量验证器和评价预算下工作。"""
    if name not in NAMES or budget < 1:
        raise ValueError("unknown strategy or invalid budget")
    if name == "M0":
        return {}
    catalog = _catalog(env, damaged)
    tasks = tuple(sorted(catalog))
    if not tasks:
        return {}
    rng = Random(seed)
    if name == "Greedy":
        selected: dict[str, TaskPath | None] = {}
        checks = 0
        for tid in tasks:
            best, best_value = None, _value(env, damaged, selected)
            for candidate in catalog[tid][1:]:
                if checks >= budget:
                    break
                checks += 1
                trial = _repair(env, damaged, {**selected, tid: candidate})
                value = _value(env, damaged, trial)
                if trial[tid] is not None and value > best_value + 1e-12:
                    best, best_value = candidate, value
            selected[tid] = best
        return selected
    if name == "RA":
        selected = {}
        checks = 0
        for tid in tasks:
            options = list(catalog[tid][1:])
            rng.shuffle(options)
            for candidate in options:
                if checks >= budget:
                    break
                checks += 1
                trial = _repair(env, damaged, {**selected, tid: candidate})
                if trial[tid] is not None:
                    selected[tid] = candidate
                    break
            selected.setdefault(tid, None)
        return selected

    def decode(genome: tuple[int, ...]) -> dict[str, TaskPath | None]:
        return _repair(env, damaged, {tid: catalog[tid][index]
                                      for tid, index in zip(tasks, genome)})

    def random_genome() -> tuple[int, ...]:
        return tuple(rng.randrange(len(catalog[tid])) for tid in tasks)

    if name == "GA":
        population = [random_genome() for _ in range(min(12, budget))]
        best_plan: dict[str, TaskPath | None] = {}
        best_value = _value(env, damaged, best_plan)
        evaluations = 0
        while evaluations < budget:
            ranked = []
            for genome in population:
                if evaluations >= budget:
                    break
                candidate = decode(genome)
                value = _value(env, damaged, candidate)
                evaluations += 1
                ranked.append((value, genome))
                if value > best_value + 1e-12:
                    best_plan, best_value = candidate, value
            if not ranked:
                break
            ranked.sort(key=lambda item: item[0], reverse=True)
            elite = [genome for _, genome in ranked[:max(1, len(ranked)//3)]]
            next_generation = elite[:]
            while len(next_generation) < len(population):
                mother, father = rng.choice(elite), rng.choice(elite)
                child = [rng.choice((a, b)) for a, b in zip(mother, father)]
                for i, tid in enumerate(tasks):
                    if rng.random() < .1:
                        child[i] = rng.randrange(len(catalog[tid]))
                next_generation.append(tuple(child))
            population = next_generation
        return best_plan

    # ACO: 逐任务抽样、以 P 作为启发值更新候选信息素。
    pheromone = {tid: [1.0] * len(catalog[tid]) for tid in tasks}
    best_plan = {}
    best_value = _value(env, damaged, best_plan)
    for _ in range(budget):
        indices = []
        for tid in tasks:
            weights = pheromone[tid]
            index = rng.choices(range(len(weights)), weights=weights)[0]
            indices.append(index)
        candidate = decode(tuple(indices))
        value = _value(env, damaged, candidate)
        for tid in tasks:
            pheromone[tid] = [max(.01, .8 * weight) for weight in pheromone[tid]]
        for tid, index in zip(tasks, indices):
            pheromone[tid][index] += max(0.0, value)
        if value > best_value + 1e-12:
            best_plan, best_value = candidate, value
    return best_plan
