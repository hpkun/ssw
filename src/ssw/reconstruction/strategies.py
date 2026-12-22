"""M0、RA、Greedy、GA、ACO 作为全局重构评价的对照输入。"""

from __future__ import annotations

from random import Random

from ..constraints import validate_configuration
from ..effectiveness import network_effectiveness
from ..models import Environment, State, TaskPath
from ..paths import enumerate_task_paths
from .plans import GlobalPlan, proposed_state, valid_baseline


NAMES = ("M0", "RA", "Greedy", "GA", "ACO")


def _catalog(env: Environment, damaged: State
             ) -> dict[str, tuple[TaskPath | None, ...]]:
    """所有任务都有候选；旧配置在可用时排在最前。"""
    old = damaged.assignment_map()
    catalog = {}
    for task in env.tasks:
        tid = task.task_id
        candidates = enumerate_task_paths(env, tid, damaged)
        ordered = ((old[tid],) if old[tid] in candidates else ()) + tuple(
            path for path in candidates if path != old[tid])
        catalog[tid] = (*ordered, None)
    return catalog


def _try(env: Environment, damaged: State,
         assignments: dict[str, TaskPath | None]) -> tuple[GlobalPlan, float] | None:
    candidate = GlobalPlan.from_mapping(env, assignments)
    state = proposed_state(env, damaged, candidate)
    if not validate_configuration(env, state).valid:
        return None
    return candidate, network_effectiveness(env, state)


def plan_with_diagnostics(env: Environment, damaged: State, name: str, *, seed: int,
                          budget: int = 100) -> tuple[GlobalPlan, dict]:
    """策略只读取效能和统一约束，不读取评价权重或 Q*。"""
    if name not in NAMES or budget < 1:
        raise ValueError("unknown strategy or invalid budget")
    if name == "M0":
        return GlobalPlan.from_mapping(env, damaged.assignment_map()), dict(
            total_evaluations=0, budget=budget, greedy_task_checks={})
    catalog = _catalog(env, damaged)
    base = valid_baseline(env, damaged)
    best = base
    best_value = network_effectiveness(env, proposed_state(env, damaged, best))
    rng = Random(seed)
    task_ids = tuple(sorted(catalog))
    checks = 0
    task_checks = {tid: 0 for tid in task_ids} if name == "Greedy" else {}

    def diagnostics() -> dict:
        return dict(total_evaluations=checks, budget=budget,
                    greedy_task_checks=task_checks.copy())

    if name == "Greedy":
        while checks < budget:
            improvement: tuple[GlobalPlan, float] | None = None
            current = best.assignment_map()
            queues = {tid: [candidate for candidate in catalog[tid]
                            if candidate != current[tid]] for tid in task_ids}
            for queue in queues.values():
                rng.shuffle(queue)
            order = list(task_ids)
            rng.shuffle(order)
            while checks < budget and any(queues.values()):
                for tid in order:
                    if checks >= budget:
                        break
                    if not queues[tid]:
                        continue
                    candidate = queues[tid].pop()
                    trial = best.assignment_map()
                    trial[tid] = candidate
                    checks += 1
                    task_checks[tid] += 1
                    outcome = _try(env, damaged, trial)
                    if outcome and outcome[1] > (improvement[1] if improvement else best_value) + 1e-12:
                        improvement = outcome
            if improvement is None:
                break
            best, best_value = improvement
        return best, diagnostics()

    if name == "RA":
        while checks < budget:
            tid = rng.choice(task_ids)
            candidate = rng.choice(catalog[tid])
            trial = best.assignment_map()
            trial[tid] = candidate
            checks += 1
            outcome = _try(env, damaged, trial)
            if outcome and outcome[1] > best_value + 1e-12:
                best, best_value = outcome
        return best, diagnostics()

    if name == "GA":
        population = [base]
        while checks < budget:
            parent = rng.choice(population)
            trial = parent.assignment_map()
            for tid in rng.sample(task_ids, k=rng.choice((1, 2))):
                trial[tid] = rng.choice(catalog[tid])
            checks += 1
            outcome = _try(env, damaged, trial)
            if outcome:
                candidate, value = outcome
                if value > best_value + 1e-12:
                    best, best_value = candidate, value
                if candidate not in population:
                    population.append(candidate)
                    population.sort(key=lambda item: network_effectiveness(
                        env, proposed_state(env, damaged, item)), reverse=True)
                    del population[12:]
        return best, diagnostics()

    pheromone = {tid: [1.0] * len(catalog[tid]) for tid in task_ids}
    while checks < budget:
        trial = best.assignment_map()
        indices = {}
        for tid in rng.sample(task_ids, k=rng.choice((1, 2))):
            indices[tid] = rng.choices(range(len(catalog[tid])),
                                       weights=pheromone[tid])[0]
            trial[tid] = catalog[tid][indices[tid]]
        checks += 1
        outcome = _try(env, damaged, trial)
        for tid in indices:
            pheromone[tid] = [max(.01, .9 * value) for value in pheromone[tid]]
        if outcome:
            candidate, value = outcome
            for tid, index in indices.items():
                pheromone[tid][index] += max(.01, value)
            if value > best_value + 1e-12:
                best, best_value = candidate, value
    return best, diagnostics()


def plan(env: Environment, damaged: State, name: str, *, seed: int,
         budget: int = 100) -> GlobalPlan:
    return plan_with_diagnostics(env, damaged, name, seed=seed, budget=budget)[0]
