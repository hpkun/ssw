"""68 节点及其他规模的可复现随机 SDIT 网络生成。"""

from __future__ import annotations

from random import Random

from .loops import iter_loops
from .models import (INFO_RELATIONS, CombatLoop, GeneratedNetwork,
                     NetworkDefinition, NetworkState, ResourceNode, TargetNode)
from .parameters import ModelParameters
from .topology import candidate_edges, sample_initial_edges
from .validation import validate_configuration


def _nodes(params: ModelParameters, rng: Random) -> tuple[ResourceNode | TargetNode, ...]:
    result: list[ResourceNode | TargetNode] = []
    width, height = params.plane_size
    for kind, count in zip(("S", "D", "I", "T"), params.counts):
        for index in range(1, count + 1):
            position = (rng.uniform(0, width), rng.uniform(0, height))
            name = f"{kind}{index:03d}"
            if kind == "T":
                result.append(TargetNode(name, position))
                continue
            activation, bind, unbind = params.resource_costs(kind)
            effective_range = {"S": params.s_range, "D": params.d_range,
                               "I": params.i_range}[kind]
            control = params.d_range if kind == "D" else None
            result.append(ResourceNode(
                name, kind, position, rng.choice(params.capability_levels),
                effective_range, params.resource_capacity[("S", "D", "I").index(kind)],
                activation, bind, unbind, control))
    return tuple(result)


def _attempt_rng(seed: int, attempt: int) -> Random:
    """首次样本保留既有 seed 口径；重试样本使用带标签的独立种子。"""
    return Random(seed if attempt == 0 else f"ssw:{seed}:attempt:{attempt}")


def _initial_assignment(network: NetworkDefinition, params: ModelParameters
                        ) -> tuple[tuple[tuple[str, CombatLoop | None], ...] | None, str]:
    resources = {n.node_id: n for n in network.nodes if isinstance(n, ResourceNode)}
    target_ids = tuple(n.node_id for n in network.nodes if n.node_type == "T")
    candidates: dict[str, tuple[CombatLoop, ...]] = {}
    for tid in target_ids:
        found = tuple(iter_loops(network, tid, ("CL1",),
                                 edge_ids=network.initial_edge_ids))
        if not found:
            return None, f"target {tid} has no CL1 loop in E0"
        candidates[tid] = found
    order = sorted(target_ids, key=lambda tid: (len(candidates[tid]), tid))
    usage = {rid: 0 for rid in resources}
    chosen: dict[str, CombatLoop] = {}
    examined = 0
    backtracks = 0
    budget_exhausted = False
    last_target = ""

    def assign(index: int) -> bool:
        nonlocal examined, backtracks, budget_exhausted, last_target
        if budget_exhausted:
            return False
        if index == len(order):
            return True
        tid = order[index]
        for loop in candidates[tid]:
            if examined >= params.initial_search_budget:
                budget_exhausted = True
                last_target = tid
                return False
            examined += 1
            if any(usage[rid] >= resources[rid].capacity for rid in loop.resources):
                continue
            for rid in loop.resources:
                usage[rid] += 1
            chosen[tid] = loop
            if assign(index + 1):
                return True
            backtracks += 1
            del chosen[tid]
            for rid in loop.resources:
                usage[rid] -= 1
            if budget_exhausted:
                return False
        return False

    if not assign(0):
        if budget_exhausted:
            return None, (f"CL1 assignment search budget {params.initial_search_budget} exhausted "
                          f"at target={last_target}, examined={examined}, "
                          f"backtracks={backtracks}")
        return None, "no capacity-feasible CL1 assignment in E0"
    return tuple((tid, chosen[tid]) for tid in target_ids), "complete"


def generate_network(seed: int = 42, params: ModelParameters | None = None
                     ) -> GeneratedNetwork:
    params = params or ModelParameters()
    last_reason = "no attempts made"
    for attempt in range(params.max_attempts):
        rng = _attempt_rng(seed, attempt)
        nodes = _nodes(params, rng)
        allowed = candidate_edges(nodes, params)
        initial = sample_initial_edges(allowed, params, rng)
        network = NetworkDefinition(nodes, allowed, initial)
        assignments, last_reason = _initial_assignment(network, params)
        if assignments is None:
            if "search budget" in last_reason:
                raise RuntimeError(f"seed={seed}, attempt={attempt}: {last_reason}")
            continue
        prepared = frozenset(rid for _, loop in assignments if loop is not None
                             for rid in loop.resources)
        state = NetworkState(
            0.0, frozenset(node.node_id for node in nodes), prepared,
            frozenset(edge.edge_id for edge in allowed
                      if edge.edge_id in initial and edge.relation in INFO_RELATIONS),
            frozenset(edge.edge_id for edge in allowed), assignments,
        )
        check = validate_configuration(network, state, require_complete=True)
        if check.is_legal and check.all_targets_operational:
            return GeneratedNetwork(network, state, seed, attempt, params)
    raise RuntimeError(
        f"No complete initial CL1 configuration after {params.max_attempts} attempts "
        f"(seed={seed}, search budget={params.initial_search_budget}); "
        f"last failure: {last_reason}; "
        "no unselected edges were inserted")
