"""丁伟等（2026）的局部补网与转换矩阵引导 NSGA-III 的 SDIT 适配。

论文的实体可承担多功能，当前模型的 S/D/I 资源只承担一种功能。因此同类型
资源代表功能匹配；能力比是功能相似度的可复现代理量。论文未给出 alpha_ij
的具体权重和 NSGA-III 退化情形的处理，这里将选择显式化，不声称复现论文表值。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import dist, isfinite
from random import Random
from time import perf_counter
from typing import Mapping

from ssw.loops import iter_loops
from ssw.models import CombatLoop, NetworkDefinition, NetworkState, ResourceNode

from ..common.candidate_catalog import CandidateCatalog
from .nsga3 import FrontSnapshot, evolve
from .problem import PatchingProblem, path_delay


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
    guided_initialization: bool = True
    directed_mutation: bool = True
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
    local_resources: frozenset[str]
    replacement_nodes: frozenset[str]
    # Healthy old-path nodes are inherited and do not become new search decisions.
    anchors: Mapping[str, frozenset[str]]
    transformation: Mapping[str, Mapping[str, float]]
    patch_edges: Mapping[str, frozenset[str]]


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
    local_resources = frozenset(
        nid for nid, node in nodes.items()
        if isinstance(node, ResourceNode) and nid in hops
        and nid in damaged.available_nodes
        and any(dist(node.position, nodes[center].position) <= config.max_distance
                for center in centers))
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
    patch_edges = {}
    for tid in affected:
        permitted = local_resources | anchors[tid] | {tid}
        patch_edges[tid] = frozenset(
            eid for eid, edge in edges.items() if eid in damaged.available_edges
            and edge.source in permitted and edge.target in permitted)
    return PatchZone(frozenset(centers), local_resources,
                     frozenset(replacement), anchors, transformation, patch_edges)


def build_patch_catalog(network: NetworkDefinition, damaged: NetworkState,
                        affected: tuple[str, ...], zone: PatchZone) -> CandidateCatalog:
    """Enumerate all locally allowed loops, retaining exact counts and no silent cap."""
    loops: dict[str, tuple[CombatLoop, ...]] = {}
    counts: dict[tuple[str, str], int] = {}
    for tid in affected:
        found = tuple(loop for loop in iter_loops(network, tid,
                                                  edge_ids=zone.patch_edges[tid])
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
    snapshots: tuple[FrontSnapshot, ...] = ()
    candidate_counts: Mapping[tuple[str, str], int] | None = None
    candidate_sampled: bool = False


@dataclass(frozen=True)
class PatchPrepared:
    zone: PatchZone
    catalog: CandidateCatalog
    problem: PatchingProblem
    options: Mapping[str, tuple[CombatLoop, ...]]
    guided: Mapping[str, CombatLoop | None]
    directed: Mapping[str, tuple[CombatLoop, ...]]
    target_deadlines: Mapping[str, float | None]


def _guidance_score(old: CombatLoop, loop: CombatLoop, zone: PatchZone,
                    damaged: NetworkState) -> float:
    """Order-preserving match; inserted CL stages are not false replacements."""
    previous = [0.0] * (len(loop.resources) + 1)
    for old_id in old.resources:
        current = [0.0] * (len(loop.resources) + 1)
        for index, new_id in enumerate(loop.resources, 1):
            reward = (1.0 if old_id == new_id and old_id in damaged.available_nodes
                      else zone.transformation.get(old_id, {}).get(new_id, 0.0))
            current[index] = max(previous[index], current[index - 1],
                                 previous[index - 1] + reward)
        previous = current
    return previous[-1] - .05 * max(0, len(loop.resources) - len(old.resources))


def _solution(problem: PatchingProblem, proposed: Mapping[str, CombatLoop | None],
              config: PatchConfig, edges: Mapping[str, object],
              resources: Mapping[str, ResourceNode]) -> PatchSolution:
    plan = problem.repair(proposed)
    recovery, cost, delay = problem.patch_objectives(plan, config, edges)
    return PatchSolution(plan, recovery, cost, delay, problem.value(plan))


def prepare_patching(network: NetworkDefinition, initial: NetworkState,
                     damaged: NetworkState, affected: tuple[str, ...],
                     config: PatchConfig = PatchConfig(), *,
                     zone: PatchZone | None = None,
                     catalog: CandidateCatalog | None = None,
                     task_priorities: Mapping[str, float] | None = None,
                     target_deadlines: Mapping[str, float | None] | None = None
                     ) -> PatchPrepared:
    zone = zone or build_patch_zone(network, initial, damaged, affected, config)
    catalog = catalog or build_patch_catalog(network, damaged, affected, zone)
    problem = PatchingProblem(network, damaged, affected, catalog, task_priorities)
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    deadlines = ({tid: config.max_task_delay for tid in affected}
                 if target_deadlines is None else dict(target_deadlines))
    if set(deadlines) != set(affected) or any(
            limit is not None and (not isinstance(limit, (int, float))
                                   or not isfinite(limit) or limit <= 0)
            for limit in deadlines.values()):
        raise ValueError("target deadlines must cover affected targets")
    options = {}
    guided = {}
    directed = {}
    for tid in affected:
        choices = tuple(loop for loop in problem.options[tid]
                        if deadlines[tid] is None or
                        path_delay(loop, config, edges) <= deadlines[tid])
        options[tid] = choices
        old = initial.assigned_loop(tid)
        if old is None or not (config.guided_initialization or config.directed_mutation):
            guided[tid], directed[tid] = None, ()
            continue
        best = None
        best_key = None
        directed_candidates = []
        failed = [rid for rid in old.resources if rid not in damaged.available_nodes]
        for loop in choices:
            score = _guidance_score(old, loop, zone, damaged)
            key = (-score, loop.loop_id)
            if best_key is None or key < best_key:
                best, best_key = loop, key
            confidence = max((zone.transformation.get(rid, {}).get(new_id, 0.0)
                              for rid in failed for new_id in loop.resources), default=0.0)
            if confidence > 0:
                directed_candidates.append((-confidence, -score, loop.loop_id, loop))
        guided[tid] = best
        directed_candidates.sort(key=lambda item: item[:3])
        directed[tid] = tuple(item[3] for item in directed_candidates[:8])
    return PatchPrepared(zone, catalog, problem, options, guided, directed,
                         deadlines)


def search_patching(network: NetworkDefinition, initial: NetworkState,
                    damaged: NetworkState, affected: tuple[str, ...], *, seed: int,
                    config: PatchConfig = PatchConfig(),
                    catalog: CandidateCatalog | None = None,
                    zone: PatchZone | None = None,
                    task_priorities: Mapping[str, float] | None = None,
                    target_deadlines: Mapping[str, float | None] | None = None,
                    prepared: PatchPrepared | None = None,
                    preparation_cpu_seconds: float = 0.0) -> PatchSearchResult:
    """Return the approximate Pareto front for recovery, cost and path delay."""
    start = perf_counter()
    prepared = prepared or prepare_patching(network, initial, damaged, affected,
                                             config, zone=zone, catalog=catalog,
                                             task_priorities=task_priorities,
                                             target_deadlines=target_deadlines)
    zone, catalog, problem = prepared.zone, prepared.catalog, prepared.problem
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    resources = problem.resources
    options = prepared.options

    def guided(tid: str) -> CombatLoop | None:
        return prepared.guided[tid]

    def directed(tid: str, current: CombatLoop | None,
                 rng: Random) -> CombatLoop | None:
        for loop in prepared.directed[tid]:
            if loop != current:
                return loop
        choices = options[tid]
        for _ in range(8):
            if choices:
                candidate = choices[rng.randrange(len(choices))]
                if candidate != current:
                    return candidate
        return next((loop for loop in choices if loop != current), current)

    def evaluate(proposed: Mapping[str, CombatLoop | None]) -> PatchSolution:
        return _solution(problem, proposed, config, edges, resources)

    evolved = evolve(affected=affected, options=options, evaluate=evaluate,
                     guided=guided, directed=directed,
                     population_size=config.population_size,
                     generations=config.generations,
                     crossover_probability=config.crossover_probability,
                     mutation_probability=config.mutation_probability,
                     directed_mutation_probability=config.directed_mutation_probability,
                     guided_initialization=config.guided_initialization,
                     directed_mutation=config.directed_mutation,
                     reference_points=config.reference_points, seed=seed)
    front = evolved.front
    if any(not problem.check(item.plan) for item in front):
        raise AssertionError("patching returned an illegal configuration")
    return PatchSearchResult(zone, front, evolved.evaluations,
                             perf_counter() - start + preparation_cpu_seconds,
                             evolved.front_sizes, seed,
                             evolved.snapshots, catalog.counts, catalog.sampled)
