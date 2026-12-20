"""Shared loop catalog and explicit, reproducible candidate sampling."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappush, heapreplace
from math import prod
from random import Random
from typing import Mapping

from ssw.loops import iter_loops
from ssw.models import (INFO_RELATIONS, LOOP_TEMPLATES, CombatLoop,
                        NetworkDefinition, ResourceNode)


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
            full_buffer: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
            rng = Random(f"{seed}:{target}:{loop_type}")
            count = 0
            template = LOOP_TEMPLATES[loop_type]
            path = [target]
            edge_path: list[str] = []

            def record(score: float) -> None:
                nonlocal count
                count += 1
                if count <= per_type_limit:
                    full_buffer.append((tuple(path), tuple(edge_path)))
                elif count == per_type_limit + 1:
                    full_buffer.clear()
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
            selected = (full_buffer if count <= per_type_limit else
                        [item[2:] for item in heap] + reservoir)
            for node_ids, edge_ids in selected:
                loop_id = f"{loop_type}:{':'.join(node_ids)}"
                if loop_id not in seen:
                    kept.append(CombatLoop(loop_id, target, loop_type,
                                           node_ids, edge_ids))
                    seen.add(loop_id)
        all_loops[target] = tuple(kept)
    return CandidateCatalog(all_loops, counts, sampled, per_type_limit)


