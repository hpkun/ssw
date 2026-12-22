"""第三章 3.3–3.4：由第二章轨迹计算重构过程指标。"""

from __future__ import annotations


from dataclasses import dataclass, replace
from math import isfinite

from .effectiveness import NetworkEffectiveness, evaluate_network
from .models import INFO_RELATIONS, NetworkDefinition, ResourceNode
from .operations import summarize_costs
from .parameters import ModelParameters
from .simulation import SimulationTrace


class RecoveryEnvelopeError(ValueError):
    """恢复轨迹越出受损值与期末值的评价包络。"""


@dataclass(frozen=True)
class ReconstructionMetrics:
    P0: float
    Pd: float
    Pr: float
    Er: float
    Tr: float | None
    Teq: float | None
    Et: float
    C_activation: float
    C_assignment: float
    C_link: float
    Cr: float
    Rb: float
    Cref: float
    Uc: float
    Q: float


@dataclass(frozen=True)
class ReconstructionEvaluation:
    metrics: ReconstructionMetrics
    timeline: tuple[NetworkEffectiveness, ...]
    status: str = "VALID"


def _standard_adjustment_cost(network: NetworkDefinition,
                              params: ModelParameters) -> float:
    """一次平均资源启用、任务绑定与半程信息建链的参考成本。"""
    by_type = {kind: [node for node in network.nodes
                      if isinstance(node, ResourceNode) and node.node_type == kind]
               for kind in ("S", "D", "I")}
    if any(not nodes for nodes in by_type.values()):
        raise ValueError("reference cost requires S, D and I resources")
    mean_activation = sum(sum(node.activation_cost for node in by_type[kind])
                          / len(by_type[kind]) for kind in by_type) / 3
    mean_binding = sum(sum(node.bind_cost for node in by_type[kind])
                       / len(by_type[kind]) for kind in by_type) / 3
    mean_link_base = (sum(params.relation(kind).base_link_cost
                          for kind in sorted(INFO_RELATIONS)) / len(INFO_RELATIONS))
    return (mean_activation + mean_binding
            + mean_link_base * (1 + params.link_distance_beta / 2))


def _recovery_measures(timeline: tuple[NetworkEffectiveness, ...],
                       p0: float, pd: float, pr: float,
                       observation_window: float
                       ) -> tuple[float, float | None, float, float]:
    """返回 (Er, Teq, Et, Rb)；Rb 始终按事件区间直接积分。"""
    loss = p0 - pd
    if loss <= 0:
        raise ValueError("Chapter 3 baseline evaluation requires P0 > Pd")
    gained_area = sum((left.network_effectiveness - pd) * (right.time - left.time)
                      for left, right in zip(timeline, timeline[1:]))
    rb = gained_area / (loss * observation_window)
    restored = pr - pd
    if restored == 0:
        return 0.0, None, 0.0, rb
    waiting_area = sum((pr - left.network_effectiveness) * (right.time - left.time)
                       for left, right in zip(timeline, timeline[1:]))
    teq = waiting_area / restored
    return restored / loss, teq, 1 - teq / observation_window, rb


def evaluate_reconstruction(network: NetworkDefinition, trace: SimulationTrace,
                            params: ModelParameters, *, observation_window: float,
                            plan_completed: bool = True
                            ) -> ReconstructionEvaluation:
    """评价同刻扰动后的分段轨迹；未完成计划仅报告窗口内指标。"""
    if (network != trace.network or params != trace.parameters
            or not trace.snapshots or trace.snapshots[0].state != trace.initial_state):
        raise ValueError("network, parameters, and trace must describe the same run")
    if not isfinite(observation_window) or observation_window <= 0:
        raise ValueError("observation_window must be finite and positive")
    if not trace.faults:
        raise ValueError("Chapter 3 baseline evaluation requires a disturbance")
    fault_times = {fault.time for fault in trace.faults}
    if len(fault_times) != 1:
        raise ValueError("Chapter 3 baseline evaluation requires one disturbance time")
    t0 = next(iter(fault_times))
    damaged_snapshots = [snapshot for snapshot in trace.snapshots
                         if snapshot.cause == "FAULT" and snapshot.time == t0]
    if len(damaged_snapshots) != len(trace.faults):
        raise ValueError("fault events and damaged snapshots disagree")
    damaged = damaged_snapshots[-1]
    horizon = t0 + observation_window
    applied = tuple(event for event in trace.operations if event.status == "APPLIED")
    tf = applied[-1].effective_time if applied else t0
    if tf > horizon:
        raise ValueError("observation window must include the last applied operation")

    initial_effect = evaluate_network(network, trace.initial_state)
    damaged_effect = evaluate_network(network, damaged.state)
    final_effect = evaluate_network(network, trace.final_state)
    p0, pd, pr = (initial_effect.network_effectiveness,
                  damaged_effect.network_effectiveness,
                  final_effect.network_effectiveness)
    timeline = [damaged_effect]
    timeline.extend(evaluate_network(network, snapshot.state)
                    for snapshot in trace.snapshots
                    if snapshot.cause == "OPERATION" and t0 <= snapshot.time <= horizon)
    timeline.append(evaluate_network(network,
                    replace(trace.state_at(horizon), time=horizon)))
    # 更优的候选循环可使 Pr>P0；只要求过程留在受损值与期末值的包络内。
    tolerance = 1e-12
    if (pr < pd - tolerance
            or any(point.network_effectiveness < pd - tolerance
                   or point.network_effectiveness > pr + tolerance
                   for point in timeline)):
        raise RecoveryEnvelopeError("recovery curve lies outside the damaged-to-final envelope")
    er, teq, et, rb = _recovery_measures(tuple(timeline), p0, pd, pr,
                                        observation_window)

    costs = summarize_costs(trace.operations)
    affected = sum(damaged_effect.target_effectiveness[tid]
                   < initial_effect.target_effectiveness[tid]
                   for tid in initial_effect.target_effectiveness)
    cref = affected * _standard_adjustment_cost(network, params)
    uc = cref / (cref + costs.total)
    metrics = ReconstructionMetrics(
        p0, pd, pr, er, tf - t0 if plan_completed and pr > pd + tolerance else None,
        teq, et,
        costs.resource_activation, costs.task_assignment,
        costs.communication_links, costs.total, rb, cref, uc, rb * uc,
    )
    return ReconstructionEvaluation(metrics, tuple(timeline),
                                    "VALID" if plan_completed else "WINDOW_LIMITED")
