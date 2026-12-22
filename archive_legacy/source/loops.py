"""按模板与有向邻接索引识别 CL1—CL7。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from .models import CombatLoop, LOOP_TEMPLATES, NetworkDefinition


@dataclass(frozen=True)
class LoopSearchResult:
    loops: tuple[CombatLoop, ...]
    truncated: bool


def iter_loops(network: NetworkDefinition, target_id: str,
               loop_types: Iterable[str] = tuple(LOOP_TEMPLATES),
               *, edge_ids: frozenset[str] | None = None) -> Iterator[CombatLoop]:
    nodes = {node.node_id: node for node in network.nodes}
    if target_id not in nodes or nodes[target_id].node_type != "T":
        raise ValueError("unknown target")
    allowed = edge_ids
    adjacency: dict[str, list] = {}
    for edge in network.allowed_edges:
        if allowed is None or edge.edge_id in allowed:
            adjacency.setdefault(edge.source, []).append(edge)
    for outgoing in adjacency.values():
        outgoing.sort(key=lambda edge: (edge.target, edge.edge_id))

    def walk(template: tuple[str, ...], loop_type: str, path: tuple[str, ...],
             used_edges: tuple[str, ...]) -> Iterator[CombatLoop]:
        index = len(path) - 1
        if index == len(template) - 1:
            if path[-1] == target_id:
                yield CombatLoop(f"{loop_type}:{':'.join(path)}", target_id,
                                 loop_type, path, used_edges)
            return
        expected = template[index + 1]
        for edge in adjacency.get(path[-1], ()):
            if nodes[edge.target].node_type != expected:
                continue
            if expected == "T":
                if edge.target != target_id:
                    continue
            elif edge.target in path:
                continue
            yield from walk(template, loop_type, path + (edge.target,),
                            used_edges + (edge.edge_id,))

    for loop_type in loop_types:
        if loop_type not in LOOP_TEMPLATES:
            raise ValueError("unknown loop type")
        yield from walk(LOOP_TEMPLATES[loop_type], loop_type, (target_id,), ())


def search_loops(network: NetworkDefinition, target_id: str,
                 loop_types: Iterable[str] = tuple(LOOP_TEMPLATES),
                 *, source: str = "candidate", max_results: int | None = None
                 ) -> LoopSearchResult:
    if max_results is not None and (type(max_results) is not int or max_results < 0):
        raise ValueError("max_results must be a nonnegative integer")
    if source not in ("candidate", "initial"):
        raise ValueError("source must be candidate or initial")
    selected = network.initial_edge_ids if source == "initial" else None
    loops = []
    for loop in iter_loops(network, target_id, loop_types, edge_ids=selected):
        if max_results is not None and len(loops) == max_results:
            return LoopSearchResult(tuple(loops), True)
        loops.append(loop)
    return LoopSearchResult(tuple(loops), False)


def loop_is_candidate(network: NetworkDefinition, loop: CombatLoop) -> bool:
    nodes = {node.node_id: node for node in network.nodes}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    template = LOOP_TEMPLATES.get(loop.loop_type)
    if template is None or len(loop.node_ids) != len(template):
        return False
    if tuple(nodes[nid].node_type if nid in nodes else "?" for nid in loop.node_ids) != template:
        return False
    if (loop.node_ids[0] != loop.target_id or loop.node_ids[-1] != loop.target_id
            or len(set(loop.resources)) != len(loop.resources)):
        return False
    return all((edge_id in edges and edges[edge_id].source == source
                and edges[edge_id].target == target)
               for edge_id, source, target in zip(loop.edge_ids, loop.node_ids, loop.node_ids[1:]))
