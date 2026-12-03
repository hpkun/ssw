"""第四阶段实验组 3：受控攻击梯度与参数化切换时延敏感性。"""

from dataclasses import dataclass
from math import hypot, isfinite
from random import Random
from statistics import fmean, pstdev
from typing import Iterable

from .indicators import _TimedPolicy, _activation_cost
from .metrics import (actual_reconfiguration_result, affected_recovery_ratio,
                      reconfiguration_time, resilience)
from .models import Assignment, Disturbance, Network
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, ReconfigurationPolicy)
from .scaling import generate_heterogeneous_network
from .simulation import EventKind, SimulationResult, TransitionDelayModel, run_simulation
from .validation import validate_configuration


ATTACK_MODES = ("random", "hub", "function_D", "area_jamming", "function_S")
_GRADIENT_NAMES = ("r_rec", "delta_r", "affected_recovery", "p_act", "p_eff",
                   "reconfig_time", "overtime_rate", "binding_churn", "policy_compute_ms")
_DELAY_NAMES = ("r_rec", "delta_r", "affected_recovery", "p_act", "reconfig_time",
                "overtime_rate", "binding_churn")


def _fraction(value: float, name: str) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or not 0 < value <= 1):
        raise ValueError(f"{name} must be in (0, 1]")


def _nonnegative(value: float, name: str, *, positive: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")


def _affected(network: Network, initial: tuple[Assignment, ...],
              disturbance: Disturbance) -> bool:
    checked = validate_configuration(network.apply_disturbance(disturbance), initial)
    return any(not valid for valid in checked.task_valid.values())


def generate_attack_disturbance(
    network: Network, initial: tuple[Assignment, ...], mode: str,
    intensity: float, rng: Random,
) -> Disturbance:
    """按节点/功能资源比例或圆形压制区生成可复现的有效受扰事件。"""
    if mode not in ATTACK_MODES:
        raise ValueError(f"unknown attack mode: {mode}")
    _fraction(intensity, "intensity")
    if not isinstance(rng, Random):
        raise TypeError("rng must be random.Random")
    initial = tuple(initial)
    if not validate_configuration(network, initial).valid:
        raise ValueError("initial configuration must be valid")
    resources = {resource.resource_id: resource for resource in network.resources}
    active_resources = {rid for assignment in initial for rid in assignment.resource_ids}
    active_nodes = {resources[rid].node_id for rid in active_resources}
    active_links = {
        (resources[left].node_id, resources[right].node_id)
        for assignment in initial
        for left, right in ((assignment.s, assignment.d), (assignment.d, assignment.a))
        if resources[left].node_id != resources[right].node_id
    }
    if mode in ("random", "hub"):
        count = max(1, round(len(network.nodes) * intensity))
        if mode == "random":
            chosen = set(rng.sample([node.node_id for node in network.nodes], count))
        else:
            degree = {node.node_id: 0 for node in network.nodes}
            capacity = {node.node_id: 0 for node in network.nodes}
            for link in network.links:
                if link.enabled:
                    degree[link.source] += 1
                    degree[link.target] += 1
            for resource in network.resources:
                if resource.available:
                    capacity[resource.node_id] += resource.capacity
            ranks = sorted(network.nodes,
                           key=lambda node: (-(degree[node.node_id] + capacity[node.node_id]
                                               + rng.random() * 1e-6), node.node_id))
            chosen = {node.node_id for node in ranks[:count]}
        disturbance = Disturbance(failed_nodes=tuple(chosen))
        if not _affected(network, initial, disturbance):
            chosen.add(sorted(active_nodes - chosen)[0])
        return Disturbance(failed_nodes=tuple(chosen))

    if mode in ("function_D", "function_S"):
        kind = mode[-1]
        pool = sorted(resource.resource_id for resource in network.resources
                      if resource.function_type == kind)
        if not pool:
            raise ValueError(f"network has no {kind} resources")
        count = max(1, round(len(pool) * intensity))
        chosen = set(rng.sample(pool, count))
        disturbance = Disturbance(failed_resources=tuple(chosen))
        if not _affected(network, initial, disturbance):
            chosen.add(sorted(active_resources.intersection(pool) - chosen)[0])
        return Disturbance(failed_resources=tuple(chosen))

    nodes = {node.node_id: node for node in network.nodes}
    if any(node.position is None for node in network.nodes):
        raise ValueError("area_jamming requires coordinates on all nodes")
    center_node = nodes[rng.choice(sorted(active_nodes))]
    cx, cy = center_node.position
    distances = sorted((hypot(node.position[0] - cx, node.position[1] - cy), node.node_id)
                       for node in network.nodes)
    count = max(1, round(len(network.nodes) * intensity))
    jam_radius = distances[count - 1][0]
    jammed = {node_id for distance, node_id in distances if distance <= jam_radius}
    failed_links = {(link.source, link.target) for link in network.links
                    if link.enabled and (link.source in jammed or link.target in jammed)}
    disturbance = Disturbance(failed_links=tuple(failed_links))
    if not _affected(network, initial, disturbance):
        if not active_links:
            raise ValueError("area_jamming cannot affect a network without active links")
        nearest = min(active_links, key=lambda link: (
            min(hypot(nodes[endpoint].position[0] - cx,
                      nodes[endpoint].position[1] - cy) for endpoint in link), link))
        failed_links.add(nearest)
    return Disturbance(failed_links=tuple(failed_links))


@dataclass(frozen=True)
class GradientCellStats:
    attack_mode: str
    intensity: float
    policy_name: str
    replicates: int
    num_nodes: int
    num_resources: int
    num_tasks: int
    r_rec_mean: float | None
    r_rec_std: float | None
    delta_r_mean: float | None
    delta_r_std: float | None
    affected_recovery_mean: float | None
    affected_recovery_std: float | None
    p_act_mean: float | None
    p_act_std: float | None
    p_eff_mean: float | None
    p_eff_std: float | None
    reconfig_time_mean: float | None
    reconfig_time_std: float | None
    overtime_rate_mean: float | None
    overtime_rate_std: float | None
    binding_churn_mean: float | None
    binding_churn_std: float | None
    policy_compute_ms_mean: float | None
    policy_compute_ms_std: float | None


@dataclass(frozen=True)
class AttackGradientResult:
    num_nodes: int
    num_resources: int
    num_tasks: int
    modes: tuple[str, ...]
    intensities: tuple[float, ...]
    replicates: int
    policy_names: tuple[str, ...]
    horizon: float
    max_reconfig_time: float
    seed: int
    cells: tuple[GradientCellStats, ...]


@dataclass(frozen=True)
class DelaySensitivityPoint:
    profile_label: str
    base_delay: float
    per_changed_slot: float
    per_distance_unit: float
    max_reconfig_time: float
    policy_name: str
    replicates: int
    r_rec_mean: float | None
    r_rec_std: float | None
    delta_r_mean: float | None
    delta_r_std: float | None
    affected_recovery_mean: float | None
    affected_recovery_std: float | None
    p_act_mean: float | None
    p_act_std: float | None
    reconfig_time_mean: float | None
    reconfig_time_std: float | None
    overtime_rate_mean: float | None
    overtime_rate_std: float | None
    binding_churn_mean: float | None
    binding_churn_std: float | None


@dataclass(frozen=True)
class DelaySensitivityResult:
    num_nodes: int
    num_resources: int
    num_tasks: int
    attack_mode: str
    intensity: float
    replicates: int
    policy_names: tuple[str, ...]
    slot_penalties: tuple[float, ...]
    distance_penalty: float
    base_delay: float
    decision_delay: float
    horizon: float
    max_reconfig_time: float
    seed: int
    points: tuple[DelaySensitivityPoint, ...]


def _policies(policies: Iterable[ReconfigurationPolicy] | None) -> tuple[ReconfigurationPolicy, ...]:
    values = (tuple(policies) if policies is not None else
              (NoReconfiguration(), FirstFitReconfiguration(), PrioritySwapReconfiguration()))
    names = [type(policy).__name__ for policy in values]
    if not values or any(policy is None for policy in values) or len(names) != len(set(names)):
        raise ValueError("policies must be nonempty with unique class names")
    return values


def _summary(values: Iterable[dict[str, float | None]], names: tuple[str, ...]) -> dict[str, float | None]:
    records = tuple(values)
    result = {}
    for name in names:
        observed = [row[name] for row in records if row[name] is not None]
        result[f"{name}_mean"] = fmean(observed) if observed else None
        result[f"{name}_std"] = pstdev(observed) if len(observed) > 1 else (0.0 if observed else None)
    return result


def _measure(
    network: Network, initial: tuple[Assignment, ...], disturbance: Disturbance,
    policy: ReconfigurationPolicy, baseline: SimulationResult, *,
    horizon: float, max_reconfig_time: float, decision_delay: float,
    delay_model: TransitionDelayModel | None,
) -> dict[str, float | None]:
    if type(policy) is NoReconfiguration:
        result = baseline
        compute_ms = None
    else:
        timed = _TimedPolicy(policy)
        result = run_simulation(
            network, initial, disturbance, timed, horizon=horizon,
            decision_delay=decision_delay, max_reconfig_time=max_reconfig_time,
            transition_delay_model=delay_model)
        compute_ms = fmean(timed.elapsed_ms) if timed.elapsed_ms else None
    rho = affected_recovery_ratio(result)
    late = affected_recovery_ratio(result, enforce_time_limit=False) > 0 and rho == 0
    disturbed = next(sample for sample in result.samples if sample.kind == EventKind.DISTURBANCE)
    healthy = tuple(task.task_id for task in network.tasks
                    if disturbed.task_satisfaction[task.task_id])
    churn, _ = _activation_cost(result, healthy)
    r_rec = resilience(result)
    return {
        "r_rec": r_rec, "delta_r": r_rec - resilience(baseline),
        "affected_recovery": rho, "p_act": float(actual_reconfiguration_result(result)),
        "p_eff": float(rho > 0), "reconfig_time": reconfiguration_time(result),
        "overtime_rate": float(late), "binding_churn": churn,
        "policy_compute_ms": compute_ms,
    }


def _validate_common(num_nodes: int, replicates: int, horizon: float,
                     max_reconfig_time: float, seed: int) -> None:
    if type(num_nodes) is not int or num_nodes < 10:
        raise ValueError("num_nodes must be an integer >= 10")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    _nonnegative(horizon, "horizon", positive=True)
    _nonnegative(max_reconfig_time, "max_reconfig_time")


def run_attack_gradient_experiment(
    *, num_nodes: int = 100,
    modes: tuple[str, ...] = ("random", "hub", "function_D", "area_jamming"),
    intensities: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40),
    replicates: int = 20, policies: Iterable[ReconfigurationPolicy] | None = None,
    horizon: float = 10.0, max_reconfig_time: float = 3.0,
    transition_delay_model: TransitionDelayModel | None = None, seed: int = 42,
) -> AttackGradientResult:
    """每个攻击单元共用扰动与无重构基线；不运行全局可行性回溯。"""
    _validate_common(num_nodes, replicates, horizon, max_reconfig_time, seed)
    modes, intensities = tuple(modes), tuple(intensities)
    if not modes or any(mode not in ATTACK_MODES for mode in modes):
        raise ValueError("modes must contain supported attack modes")
    if not intensities:
        raise ValueError("intensities must not be empty")
    for intensity in intensities:
        _fraction(intensity, "intensity")
    if transition_delay_model is not None and not isinstance(transition_delay_model, TransitionDelayModel):
        raise TypeError("transition_delay_model must be a TransitionDelayModel")
    selected = _policies(policies)
    network, initial = generate_heterogeneous_network(num_nodes, seed=seed)
    rng = Random(seed + 2000)
    cells = []
    for mode in modes:
        for intensity in intensities:
            rows = {type(policy).__name__: [] for policy in selected}
            for _ in range(replicates):
                disturbance = generate_attack_disturbance(network, initial, mode, intensity, rng)
                baseline = run_simulation(
                    network, initial, disturbance, NoReconfiguration(), horizon=horizon,
                    max_reconfig_time=max_reconfig_time,
                    transition_delay_model=transition_delay_model)
                for policy in selected:
                    rows[type(policy).__name__].append(_measure(
                        network, initial, disturbance, policy, baseline,
                        horizon=horizon, max_reconfig_time=max_reconfig_time,
                        decision_delay=1.0, delay_model=transition_delay_model))
            for policy in selected:
                name = type(policy).__name__
                cells.append(GradientCellStats(
                    mode, intensity, name, replicates, num_nodes, len(network.resources),
                    len(network.tasks), **_summary(rows[name], _GRADIENT_NAMES)))
    return AttackGradientResult(
        num_nodes, len(network.resources), len(network.tasks), modes, intensities,
        replicates, tuple(type(policy).__name__ for policy in selected), horizon,
        max_reconfig_time, seed, tuple(cells))


def run_delay_sensitivity_experiment(
    *, num_nodes: int = 100, attack_mode: str = "hub", intensity: float = 0.15,
    replicates: int = 20,
    slot_penalties: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50),
    distance_penalty: float = 0.02, base_delay: float = 1.0,
    decision_delay: float = 1.0, horizon: float = 15.0,
    max_reconfig_time: float = 4.0,
    policies: Iterable[ReconfigurationPolicy] | None = None, seed: int = 42,
) -> DelaySensitivityResult:
    """相同扰动重复用于所有时延档位；第 0 档为纯常数对照。"""
    _validate_common(num_nodes, replicates, horizon, max_reconfig_time, seed)
    if attack_mode not in ATTACK_MODES:
        raise ValueError("unknown attack mode")
    _fraction(intensity, "intensity")
    penalties = tuple(slot_penalties)
    if not penalties or penalties[0] != 0:
        raise ValueError("slot_penalties must start with 0.0")
    for penalty in penalties:
        _nonnegative(penalty, "slot penalty")
    _nonnegative(distance_penalty, "distance_penalty")
    _nonnegative(base_delay, "base_delay")
    _nonnegative(decision_delay, "decision_delay")
    selected = _policies(policies)
    network, initial = generate_heterogeneous_network(num_nodes, seed=seed)
    rng = Random(seed + 3000)
    disturbances = tuple(generate_attack_disturbance(network, initial, attack_mode,
                                                     intensity, rng)
                         for _ in range(replicates))
    baselines = tuple(run_simulation(
        network, initial, disturbance, NoReconfiguration(), horizon=horizon,
        decision_delay=decision_delay, max_reconfig_time=max_reconfig_time)
        for disturbance in disturbances)
    points = []
    for index, penalty in enumerate(penalties):
        spatial = 0.0 if index == 0 else distance_penalty
        model = TransitionDelayModel(base_delay, penalty, spatial)
        label = ("常数基线" if index == 0 else
                 f"槽位{penalty:g}+距离{spatial:g}")
        for policy in selected:
            values = tuple(_measure(
                network, initial, disturbance, policy, baseline,
                horizon=horizon, max_reconfig_time=max_reconfig_time,
                decision_delay=decision_delay, delay_model=model)
                for disturbance, baseline in zip(disturbances, baselines))
            points.append(DelaySensitivityPoint(
                label, base_delay, penalty, spatial, max_reconfig_time,
                type(policy).__name__, replicates, **_summary(values, _DELAY_NAMES)))
    return DelaySensitivityResult(
        num_nodes, len(network.resources), len(network.tasks), attack_mode,
        intensity, replicates, tuple(type(policy).__name__ for policy in selected),
        penalties, distance_penalty, base_delay, decision_delay, horizon,
        max_reconfig_time, seed, tuple(points))
