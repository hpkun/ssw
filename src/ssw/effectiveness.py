"""第三章 3.2：只读取第二章状态，计算实际配置的任务效能。"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import Mapping

from .loops import loop_is_candidate
from .models import (INFO_RELATIONS, CombatLoop, NetworkDefinition,
                     NetworkState, ResourceNode)
from .validation import chapter3_state_view, loop_is_operational


@dataclass(frozen=True)
class LoopEffectiveness:
    loop_id: str
    available: bool
    capability: float
    reliability: float
    effectiveness: float


@dataclass(frozen=True)
class TargetEffectiveness:
    target_id: str
    loop_id: str | None
    effectiveness: float


@dataclass(frozen=True)
class NetworkEffectiveness:
    time: float
    target_effectiveness: Mapping[str, float]
    network_effectiveness: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_effectiveness",
                           MappingProxyType(dict(self.target_effectiveness)))


def loop_availability(network: NetworkDefinition, state: NetworkState,
                      loop: CombatLoop) -> int:
    """F_l：复用第二章统一的指定循环运行判据。"""
    return int(loop_is_operational(network, state, loop))


def loop_capability(network: NetworkDefinition, loop: CombatLoop) -> float:
    """C_l：按循环中的每个实际资源节点能力相乘。"""
    if not loop_is_candidate(network, loop):
        raise ValueError("loop is not a candidate of this network")
    resources = {node.node_id: node for node in network.nodes
                 if isinstance(node, ResourceNode)}
    return prod(resources[rid].capability for rid in loop.resources)


def loop_reliability(network: NetworkDefinition, loop: CombatLoop) -> float:
    """R_l：只乘五类信息交互边已保存的可靠性。"""
    if not loop_is_candidate(network, loop):
        raise ValueError("loop is not a candidate of this network")
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    return prod(edges[eid].reliability for eid in loop.edge_ids
                if edges[eid].relation in INFO_RELATIONS)


def evaluate_loop(network: NetworkDefinition, state: NetworkState,
                  loop: CombatLoop) -> LoopEffectiveness:
    capability = loop_capability(network, loop)
    reliability = loop_reliability(network, loop)
    available = bool(loop_availability(network, state, loop))
    return LoopEffectiveness(loop.loop_id, available, capability, reliability,
                             capability * reliability if available else 0.0)


def evaluate_target(network: NetworkDefinition, state: NetworkState,
                    target_id: str) -> TargetEffectiveness:
    targets = {node.node_id for node in network.nodes if node.node_type == "T"}
    if target_id not in targets:
        raise ValueError("unknown target")
    loop = state.assignment_map().get(target_id)
    return TargetEffectiveness(target_id, loop.loop_id if loop else None,
                               evaluate_loop(network, state, loop).effectiveness
                               if loop else 0.0)


def evaluate_network(network: NetworkDefinition,
                     state: NetworkState) -> NetworkEffectiveness:
    """P(t)：仅汇总 X(t) 中实际指定循环，按目标权重求均值。"""
    view = chapter3_state_view(network, state)
    effects = {tid: evaluate_target(network, state, tid).effectiveness
               for tid in view.target_weights}
    total_weight = sum(view.target_weights.values())
    value = sum(view.target_weights[tid] * effects[tid] for tid in effects) / total_weight
    return NetworkEffectiveness(state.time, effects, value)
