"""NSGA-III selection and path-gene evolution for the SDIT patching experiments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite, sqrt
from random import Random
from typing import Callable, Mapping, Protocol

import numpy as np

from ssw.models import CombatLoop


class Individual(Protocol):
    plan: Mapping[str, CombatLoop | None]
    objectives: tuple[float, float, float]


@dataclass(frozen=True)
class FrontSnapshot:
    generation: int
    evaluations: int
    objectives: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class EvolutionResult:
    front: tuple[Individual, ...]
    evaluations: int
    front_sizes: tuple[int, ...]
    snapshots: tuple[FrontSnapshot, ...]


def dominates(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    return all(a <= b + 1e-12 for a, b in zip(left, right)) and any(
        a < b - 1e-12 for a, b in zip(left, right))


def fronts(items: list[Individual]) -> list[list[int]]:
    if not items:
        return []
    values = np.asarray([item.objectives for item in items], dtype=float)
    dominates_matrix = (np.all(values[:, None, :] <= values[None, :, :] + 1e-12,
                               axis=2)
                        & np.any(values[:, None, :] < values[None, :, :] - 1e-12,
                                 axis=2))
    remaining = dominates_matrix.sum(axis=0).astype(int)
    pending = np.ones(len(items), dtype=bool)
    layers = []
    while pending.any():
        current = np.flatnonzero(pending & (remaining == 0))
        if not len(current):
            raise AssertionError("non-dominated sorting produced a dominance cycle")
        layers.append(current.tolist())
        pending[current] = False
        remaining -= dominates_matrix[current].sum(axis=0)
    return layers


def reference_directions(count: int) -> tuple[tuple[float, float, float], ...]:
    if count < 1:
        raise ValueError("reference direction count must be positive")
    divisions = 1
    while (divisions + 1) * (divisions + 2) // 2 < count:
        divisions += 1
    lattice = [(a / divisions, b / divisions, (divisions - a - b) / divisions)
               for a in range(divisions + 1) for b in range(divisions - a + 1)]
    if count == 1:
        return ((1 / 3, 1 / 3, 1 / 3),)
    chosen = [point for point in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                  (0.0, 0.0, 1.0))[:count]]
    while len(chosen) < count:
        remaining = (point for point in lattice if point not in chosen)
        chosen.append(max(remaining, key=lambda point: (
            min(sum((a - b) ** 2 for a, b in zip(point, other))
                for other in chosen), point)))
    return tuple(chosen)


def _solve_3x3(matrix: list[list[float]], rhs: list[float]) -> tuple[float, ...] | None:
    work = [row[:] + [value] for row, value in zip(matrix, rhs)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(work[row][column]))
        if abs(work[pivot][column]) < 1e-12:
            return None
        work[column], work[pivot] = work[pivot], work[column]
        scale = work[column][column]
        work[column] = [value / scale for value in work[column]]
        for row in range(3):
            if row == column:
                continue
            factor = work[row][column]
            work[row] = [a - factor * b for a, b in zip(work[row], work[column])]
    return tuple(row[3] for row in work)


def normalize_objectives(values: list[tuple[float, float, float]]
                         ) -> tuple[tuple[float, float, float], ...]:
    """Ideal-point and ASF-intercept scaling, with a finite range fallback."""
    if not values:
        return ()
    ideal = tuple(min(row[k] for row in values) for k in range(3))
    shifted = [tuple(row[k] - ideal[k] for k in range(3)) for row in values]
    spans = tuple(max(row[k] for row in shifted) for k in range(3))
    extreme = []
    for axis in range(3):
        weights = tuple(1.0 if k == axis else 1e-6 for k in range(3))
        extreme.append(min(shifted, key=lambda row: max(
            row[k] / weights[k] for k in range(3))))
    solution = _solve_3x3([list(row) for row in extreme], [1.0] * 3)
    if (solution is None or any(value <= 1e-12 or not isfinite(value)
                                for value in solution)):
        intercepts = tuple(span or 1.0 for span in spans)
    else:
        raw = tuple(1 / value for value in solution)
        intercepts = (raw if all(isfinite(value) and value > 1e-12 for value in raw)
                      else tuple(span or 1.0 for span in spans))
    return tuple(tuple(row[k] / intercepts[k] for k in range(3))
                 for row in shifted)


def associate(values: list[tuple[float, float, float]],
              directions: tuple[tuple[float, float, float], ...]
              ) -> list[tuple[int, float]]:
    normalized = normalize_objectives(values)
    associated = []
    for point in normalized:
        distances = []
        for direction in directions:
            length_sq = sum(value * value for value in direction)
            projection = sum(a * b for a, b in zip(point, direction)) / length_sq
            distances.append(sqrt(sum((a - projection * b) ** 2
                                      for a, b in zip(point, direction))))
        index = min(range(len(distances)), key=lambda i: (distances[i], i))
        associated.append((index, distances[index]))
    return associated


def environmental_select(items: list[Individual], size: int,
                         directions: tuple[tuple[float, float, float], ...],
                         rng: Random) -> list[Individual]:
    layers = fronts(items)
    chosen: list[int] = []
    for layer in layers:
        if len(chosen) + len(layer) <= size:
            chosen.extend(layer)
            continue
        associations = associate([item.objectives for item in items], directions)
        occupancy = Counter(associations[i][0] for i in chosen)
        pools: dict[int, list[int]] = {}
        for index in layer:
            pools.setdefault(associations[index][0], []).append(index)
        while len(chosen) < size and pools:
            least = min(occupancy.get(direction, 0) for direction in pools)
            available = sorted(direction for direction in pools
                               if occupancy.get(direction, 0) == least)
            direction = rng.choice(available)
            pool = pools[direction]
            selected = (min(pool, key=lambda i: (associations[i][1], i))
                        if least == 0 else rng.choice(pool))
            chosen.append(selected)
            occupancy[direction] += 1
            pool.remove(selected)
            if not pool:
                del pools[direction]
        break
    return [items[index] for index in chosen]


def evolve(*, affected: tuple[str, ...],
           options: Mapping[str, tuple[CombatLoop, ...]],
           evaluate: Callable[[Mapping[str, CombatLoop | None]], Individual],
           guided: Callable[[str], CombatLoop | None],
           directed: Callable[[str, CombatLoop | None, Random], CombatLoop | None],
           population_size: int, generations: int, crossover_probability: float,
           mutation_probability: float, directed_mutation_probability: float,
           guided_initialization: bool, directed_mutation: bool,
           reference_points: int, seed: int,
           snapshot_interval: int = 10) -> EvolutionResult:
    rng = Random(seed)
    directions = reference_directions(reference_points)
    option_paths = {tid: {(loop.node_ids, loop.edge_ids): loop for loop in loops}
                    for tid, loops in options.items()}

    def random_gene(tid: str) -> CombatLoop | None:
        choices = options[tid]
        index = rng.randrange(len(choices) + 1)
        return choices[index] if index < len(choices) else None

    def cross_path(tid: str, left: CombatLoop | None,
                   right: CombatLoop | None) -> CombatLoop | None:
        if left is None or right is None:
            return left
        pairs = [(i, j) for i, nid in enumerate(left.node_ids)
                 for j, other in enumerate(right.node_ids) if nid == other]
        spans = [(a, b) for a in pairs for b in pairs
                 if a[0] < b[0] and a[1] < b[1]]
        rng.shuffle(spans)
        for (li, ri), (lj, rj) in spans:
            node_ids = left.node_ids[:li] + right.node_ids[ri:rj] + left.node_ids[lj:]
            edge_ids = left.edge_ids[:li] + right.edge_ids[ri:rj] + left.edge_ids[lj:]
            candidate = option_paths[tid].get((node_ids, edge_ids))
            if candidate is not None:
                return candidate
        return left

    core = {tid: guided(tid) for tid in affected} if guided_initialization else {}
    population = []
    if guided_initialization:
        population.append(evaluate(core))
    population.append(evaluate({tid: None for tid in affected}))
    while len(population) < population_size:
        if guided_initialization and len(population) < population_size // 2:
            trial = dict(core)
            for tid in affected:
                if rng.random() < .2:
                    trial[tid] = random_gene(tid)
        else:
            trial = {tid: random_gene(tid) for tid in affected}
        population.append(evaluate(trial))
    evaluations = len(population)
    snapshots = []
    front_sizes = []

    def snapshot(generation: int) -> None:
        first = fronts(population)[0]
        front_sizes.append(len(first))
        if (generation == 0 or generation == generations
                or generation % snapshot_interval == 0):
            snapshots.append(FrontSnapshot(generation, evaluations,
                                           tuple(population[i].objectives for i in first)))

    snapshot(0)
    for generation in range(1, generations + 1):
        ranks = {i: rank for rank, layer in enumerate(fronts(population)) for i in layer}

        def parent() -> Individual:
            left, right = rng.sample(range(population_size), 2)
            if ranks[left] == ranks[right]:
                return population[rng.choice((left, right))]
            return population[left if ranks[left] < ranks[right] else right]

        children = []
        while len(children) < population_size:
            a, b = parent(), parent()
            child = dict(a.plan)
            if rng.random() < crossover_probability:
                if len(affected) >= 2:
                    left = rng.randrange(len(affected))
                    right = rng.randrange(left + 1, len(affected) + 1)
                    for tid in affected[left:right]:
                        child[tid] = b.plan[tid]
                for tid in affected:
                    child[tid] = cross_path(tid, child[tid], b.plan[tid])
            for tid in affected:
                if rng.random() < mutation_probability:
                    if directed_mutation and rng.random() < directed_mutation_probability:
                        child[tid] = directed(tid, child[tid], rng)
                    else:
                        child[tid] = random_gene(tid)
            children.append(evaluate(child))
        evaluations += len(children)
        population = environmental_select(population + children,
                                          population_size, directions, rng)
        snapshot(generation)
    unique = {}
    for item in population:
        key = tuple((tid, item.plan[tid].loop_id if item.plan[tid] else None)
                    for tid in affected)
        unique[key] = item
    candidates = list(unique.values())
    first = fronts(candidates)[0]
    front = tuple(sorted((candidates[i] for i in first),
                         key=lambda item: item.objectives))
    return EvolutionResult(front, evaluations, tuple(front_sizes), tuple(snapshots))
