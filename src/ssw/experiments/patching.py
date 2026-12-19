"""丁伟等（2026）的局部补网与转换矩阵引导 NSGA-III 的 SDIT 适配。

论文的实体可承担多功能，当前模型的 S/D/I 资源只承担一种功能。因此同类型
资源代表功能匹配；能力比是功能相似度的可复现代理量。论文未给出 alpha_ij
的具体权重和 NSGA-III 退化情形的处理，这里将选择显式化，不声称复现论文表值。
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import dist, log1p, sqrt
from random import Random
from time import perf_counter
from typing import Mapping

from ssw.loops import iter_loops
from ssw.models import CombatLoop, NetworkDefinition, NetworkState, ResourceNode

from .algorithms import CandidateCatalog, SearchProblem


@dataclass(frozen=True)
class PatchConfig:
    radius: int = 2
    similarity_threshold: float = .75
    max_distance: float = 150.0
    population_size: int = 100
    generations: int = 300
    crossover_probability: float = .7
    mutation_probability: float = .1
    directed_mutation_probability: float = .5
    reference_points: int = 40
    link_fixed_cost: float = 1.0
    link_distance_cost: float = .02
    link_fixed_delay: float = 5.0
    link_distance_delay: float = .02
    max_task_delay: float | None = 500.0

    def __post_init__(self) -> None:
        if self.radius < 0 or self.max_distance <= 0:
            raise ValueError("invalid patch radius or distance")
        if not 0 <= self.similarity_threshold <= 1:
            raise ValueError("similarity threshold must be in [0, 1]")
        if self.population_size < 2 or self.generations < 0 or self.reference_points < 1:
            raise ValueError("invalid evolutionary settings")
        for value in (self.crossover_probability, self.mutation_probability,
                      self.directed_mutation_probability):
            if not 0 <= value <= 1:
                raise ValueError("probabilities must be in [0, 1]")
        if any(value < 0 for value in (self.link_fixed_cost, self.link_distance_cost,
                                       self.link_fixed_delay, self.link_distance_delay)):
            raise ValueError("cost and delay coefficients must be nonnegative")
        if self.max_task_delay is not None and self.max_task_delay <= 0:
            raise ValueError("max_task_delay must be positive")


@dataclass(frozen=True)
class PatchZone:
    centers: frozenset[str]
    replacement_nodes: frozenset[str]
    # Healthy old-path nodes are inherited and do not become new search decisions.
    anchors: Mapping[str, frozenset[str]]
    transformation: Mapping[str, Mapping[str, float]]


def build_patch_zone(network: NetworkDefinition, initial: NetworkState,
                     damaged: NetworkState, affected: tuple[str, ...],
                     config: PatchConfig = PatchConfig()) -> PatchZone:
    """Equations (2)-(4): original-topology hop, function and spatial intersection."""
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    lost_nodes = initial.available_nodes - damaged.available_nodes
    lost_edges = initial.available_edges - damaged.available_edges
    centers = set(lost_nodes)
    for eid in lost_edges:
        centers.update((edges[eid].source, edges[eid].target))
    if not centers:
        raise ValueError("patch zone requires a node or link failure")
    adjacency: dict[str, set[str]] = {nid: set() for nid in nodes}
    for eid in network.initial_edge_ids:
        edge = edges[eid]
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    hops = {nid: 0 for nid in centers}
    queue = deque(centers)
    while queue:
        nid = queue.popleft()
        if hops[nid] == config.radius:
            continue
        for neighbor in adjacency[nid]:
            if neighbor not in hops:
                hops[neighbor] = hops[nid] + 1
                queue.append(neighbor)
    # Link-only failures use their endpoints as functional centers. They can retain
    # the same healthy resources while choosing a different allowed information edge.
    functional_centers = {nid for nid in centers if isinstance(nodes[nid], ResourceNode)}
    replacement: set[str] = set()
    transformation: dict[str, dict[str, float]] = {}
    for old_id in sorted(functional_centers):
        old = nodes[old_id]
        assert isinstance(old, ResourceNode)
        row: dict[str, float] = {}
        for nid, node in nodes.items():
            if (nid == old_id or nid not in hops or nid not in damaged.available_nodes
                    or not isinstance(node, ResourceNode)
                    or node.node_type != old.node_type):
                continue
            similarity = (min(old.capability, node.capability)
                          / max(old.capability, node.capability)
                          if max(old.capability, node.capability) else 1.0)
            distance = dist(old.position, node.position)
            if similarity < config.similarity_threshold or distance > config.max_distance:
                continue
            # An explicit proxy for the paper's unspecified replacement confidence.
            confidence = .5 * similarity + .5 * (1 - distance / config.max_distance)
            row[nid] = confidence
            replacement.add(nid)
        transformation[old_id] = row
    anchors = {}
    for tid in affected:
        old_loop = initial.assigned_loop(tid)
        anchors[tid] = frozenset(rid for rid in old_loop.resources
                                 if rid in damaged.available_nodes) if old_loop else frozenset()
    return PatchZone(frozenset(centers), frozenset(replacement), anchors,
                     transformation)


def build_patch_catalog(network: NetworkDefinition, damaged: NetworkState,
                        affected: tuple[str, ...], zone: PatchZone) -> CandidateCatalog:
    """Enumerate all locally allowed loops, retaining exact counts and no silent cap."""
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    loops: dict[str, tuple[CombatLoop, ...]] = {}
    counts: dict[tuple[str, str], int] = {}
    for tid in affected:
        permitted_nodes = zone.replacement_nodes | zone.anchors[tid] | {tid}
        permitted_edges = frozenset(eid for eid, edge in edges.items()
                                    if eid in damaged.available_edges
                                    and edge.source in permitted_nodes
                                    and edge.target in permitted_nodes)
        found = tuple(loop for loop in iter_loops(network, tid,
                                                  edge_ids=permitted_edges)
                      if all(rid in damaged.available_nodes for rid in loop.resources))
        loops[tid] = found
        counts.update({(tid, kind): sum(loop.loop_type == kind for loop in found)
                       for kind in ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7")})
    return CandidateCatalog(loops, counts, False, None)


@dataclass(frozen=True)
class PatchSolution:
    plan: Mapping[str, CombatLoop | None]
    task_recovery: float
    resource_cost: float
    task_delay: float
    network_effectiveness: float

    @property
    def objectives(self) -> tuple[float, float, float]:
        return (-self.task_recovery, self.resource_cost, self.task_delay)


@dataclass(frozen=True)
class PatchSearchResult:
    zone: PatchZone
    solutions: tuple[PatchSolution, ...]
    evaluations: int
    cpu_seconds: float
    generation_front_sizes: tuple[int, ...]
    seed: int


def _dominates(a: PatchSolution, b: PatchSolution) -> bool:
    return (all(x <= y + 1e-12 for x, y in zip(a.objectives, b.objectives))
            and any(x < y - 1e-12 for x, y in zip(a.objectives, b.objectives)))


def _fronts(items: list[PatchSolution]) -> list[list[int]]:
    dominated = [[] for _ in items]
    remaining = [0] * len(items)
    first = []
    for i, left in enumerate(items):
        for j in range(i + 1, len(items)):
            right = items[j]
            if _dominates(left, right):
                dominated[i].append(j)
                remaining[j] += 1
            elif _dominates(right, left):
                dominated[j].append(i)
                remaining[i] += 1
    first = [i for i, count in enumerate(remaining) if count == 0]
    fronts = []
    while first:
        fronts.append(first)
        following = []
        for i in first:
            for j in dominated[i]:
                remaining[j] -= 1
                if remaining[j] == 0:
                    following.append(j)
        first = following
    return fronts


def _reference_directions(count: int) -> tuple[tuple[float, float, float], ...]:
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
        selected = max(remaining, key=lambda point: (
            min(sum((a - b) ** 2 for a, b in zip(point, other))
                for other in chosen), point))
        chosen.append(selected)
    return tuple(chosen)


def _association(items: list[PatchSolution], directions: tuple[tuple[float, ...], ...]
                 ) -> list[tuple[int, float]]:
    values = [item.objectives for item in items]
    ideal = [min(row[k] for row in values) for k in range(3)]
    span = [max(row[k] for row in values) - ideal[k] for k in range(3)]
    associated = []
    for row in values:
        point = tuple((row[k] - ideal[k]) / (span[k] or 1.0) for k in range(3))
        choices = []
        for direction in directions:
            norm = sum(x * x for x in direction)
            projection = sum(x * y for x, y in zip(point, direction)) / norm
            distance = sqrt(sum((x - projection * y) ** 2
                                for x, y in zip(point, direction)))
            choices.append(distance)
        index = min(range(len(choices)), key=lambda i: (choices[i], i))
        associated.append((index, choices[index]))
    return associated


def _environmental_select(items: list[PatchSolution], size: int,
                          directions: tuple[tuple[float, ...], ...],
                          rng: Random) -> list[PatchSolution]:
    fronts = _fronts(items)
    chosen: list[int] = []
    for front in fronts:
        if len(chosen) + len(front) <= size:
            chosen.extend(front)
            continue
        association = _association(items, directions)
        occupancy = Counter(association[i][0] for i in chosen)
        pools: dict[int, list[int]] = {}
        for i in front:
            pools.setdefault(association[i][0], []).append(i)
        while len(chosen) < size and pools:
            least = min(occupancy.get(direction, 0) for direction in pools)
            directions_here = sorted(direction for direction in pools
                                     if occupancy.get(direction, 0) == least)
            direction = rng.choice(directions_here)
            pool = pools[direction]
            if least == 0:
                selected = min(pool, key=lambda i: (association[i][1], i))
            else:
                selected = rng.choice(pool)
            chosen.append(selected)
            occupancy[direction] += 1
            pool.remove(selected)
            if not pool:
                del pools[direction]
        break
    return [items[i] for i in chosen]


def _solution(problem: SearchProblem, proposed: Mapping[str, CombatLoop | None],
              config: PatchConfig, edges: Mapping[str, object],
              resources: Mapping[str, ResourceNode]) -> PatchSolution:
    plan = problem.repair(proposed)
    used_nodes = {rid for loop in plan.values() if loop for rid in loop.resources}
    used_edges = {eid for loop in plan.values() if loop for eid in loop.edge_ids}
    cost = sum(resources[rid].activation_cost for rid in used_nodes)
    cost += sum(config.link_fixed_cost + config.link_distance_cost
                * log1p(edges[eid].distance) for eid in used_edges)
    delay = sum(config.link_fixed_delay + config.link_distance_delay
                * edges[eid].distance
                for loop in plan.values() if loop for eid in loop.edge_ids)
    recovery = sum(problem.weights[tid] for tid, loop in plan.items() if loop)
    return PatchSolution(plan, recovery, cost, delay, problem.value(plan))


def search_patching(network: NetworkDefinition, initial: NetworkState,
                    damaged: NetworkState, affected: tuple[str, ...], *, seed: int,
                    config: PatchConfig = PatchConfig()) -> PatchSearchResult:
    """Return the approximate Pareto front for recovery, cost and path delay."""
    start = perf_counter()
    zone = build_patch_zone(network, initial, damaged, affected, config)
    catalog = build_patch_catalog(network, damaged, affected, zone)
    problem = SearchProblem(network, damaged, affected, catalog)
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    resources = problem.resources
    rng = Random(seed)
    options = {}
    option_paths = {}
    for tid in affected:
        options[tid] = tuple(loop for loop in problem.options[tid]
                             if config.max_task_delay is None or
                             sum(config.link_fixed_delay + config.link_distance_delay
                                 * edges[eid].distance for eid in loop.edge_ids)
                             <= config.max_task_delay)
        option_paths[tid] = {(loop.node_ids, loop.edge_ids): loop
                             for loop in options[tid]}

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
            node_ids = (left.node_ids[:li] + right.node_ids[ri:rj]
                        + left.node_ids[lj:])
            edge_ids = (left.edge_ids[:li] + right.edge_ids[ri:rj]
                        + left.edge_ids[lj:])
            candidate = option_paths[tid].get((node_ids, edge_ids))
            if candidate is not None:
                return candidate
        return left

    def guided(tid: str) -> CombatLoop | None:
        old = initial.assigned_loop(tid)
        if old is None or not options[tid]:
            return None
        def score(loop: CombatLoop) -> tuple[float, str]:
            kept = sum(a == b for a, b in zip(old.resources, loop.resources))
            replacement = sum(zone.transformation.get(a, {}).get(b, 0.0)
                              for a, b in zip(old.resources, loop.resources) if a != b)
            return (kept + replacement - abs(len(loop.resources) - len(old.resources)),
                    loop.loop_id)
        return max(options[tid], key=score)

    def random_gene(tid: str) -> CombatLoop | None:
        choices = options[tid]
        if not choices:
            return None
        index = rng.randrange(len(choices) + 1)
        return choices[index] if index < len(choices) else None

    def evaluate(proposed: Mapping[str, CombatLoop | None]) -> PatchSolution:
        return _solution(problem, proposed, config, edges, resources)

    core = {tid: guided(tid) for tid in affected}
    population = [evaluate(core), evaluate({tid: None for tid in affected})]
    while len(population) < config.population_size:
        if len(population) < config.population_size // 2:
            trial = dict(core)
            for tid in affected:
                if rng.random() < .2:
                    trial[tid] = random_gene(tid)
        else:
            trial = {tid: random_gene(tid) for tid in affected}
        population.append(evaluate(trial))
    evaluations = len(population)
    directions = _reference_directions(config.reference_points)
    front_sizes = [len(_fronts(population)[0])]
    for _ in range(config.generations):
        ranks = {i: rank for rank, front in enumerate(_fronts(population)) for i in front}
        def parent() -> PatchSolution:
            a, b = rng.sample(range(len(population)), 2)
            winner = min((a, b), key=lambda i: (ranks[i],
                                                population[i].resource_cost,
                                                population[i].task_delay, i))
            return population[winner]
        children = []
        while len(children) < config.population_size:
            a, b = parent(), parent()
            child = dict(a.plan)
            if rng.random() < config.crossover_probability:
                if len(affected) >= 2:
                    left = rng.randrange(len(affected))
                    right = rng.randrange(left + 1, len(affected) + 1)
                    for tid in affected[left:right]:
                        child[tid] = b.plan[tid]
                for tid in affected:
                    child[tid] = cross_path(tid, child[tid], b.plan[tid])
            for tid in affected:
                if rng.random() < config.mutation_probability:
                    if rng.random() < config.directed_mutation_probability:
                        child[tid] = guided(tid)
                    else:
                        child[tid] = random_gene(tid)
            children.append(evaluate(child))
        evaluations += len(children)
        population = _environmental_select(population + children,
                                           config.population_size, directions, rng)
        front_sizes.append(len(_fronts(population)[0]))
    unique = {}
    for item in population:
        key = tuple((tid, item.plan[tid].loop_id if item.plan[tid] else None)
                    for tid in affected)
        unique[key] = item
    candidates = list(unique.values())
    front = tuple(sorted((candidates[i] for i in _fronts(candidates)[0]),
                         key=lambda item: (-item.task_recovery,
                                           item.resource_cost, item.task_delay)))
    if any(not problem.check(item.plan) for item in front):
        raise AssertionError("patching returned an illegal configuration")
    return PatchSearchResult(zone, front, evaluations, perf_counter() - start,
                             tuple(front_sizes), seed)
