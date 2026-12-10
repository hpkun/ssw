"""四级递进动态重构能力评估；不改变既有仿真与指标口径。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from math import hypot, isclose, sqrt
from random import Random
from statistics import fmean, stdev
from time import perf_counter
from typing import Iterable, Mapping

from .metrics import resilience
from .models import Assignment, Network, Node, resource_covers_task
from .policies import NoReconfiguration, ReconfigurationPolicy
from .scenarios import MultiWaveScenario, Scenario
from .simulation import (EventKind, MultiWaveSimulationResult, SimulationResult,
                         TimeSample, run_multi_wave_simulation, run_simulation)
from .validation import validate_configuration

DEFAULT_WEIGHTS = (0.20, 0.30, 0.30, 0.20)
WEIGHT_PROFILES: Mapping[str, tuple[float, ...]] = {
    "均衡等权": (0.25, 0.25, 0.25, 0.25),
    "基准权重": DEFAULT_WEIGHTS,
    "恢复时效优先": (0.15, 0.45, 0.25, 0.15),
    "动态韧性优先": (0.15, 0.25, 0.45, 0.15),
    "效费代价优先": (0.15, 0.25, 0.25, 0.35),
}


@dataclass(frozen=True)
class IndicatorSpec:
    code: str
    name: str
    dimension: int
    symbol: str
    formula: str


INDICATOR_SPECS = (
    IndicatorSpec("X11", "功能容量冗余度", 1, "u_cap", "mean_f max(0,1-D_req/C_f)"),
    IndicatorSpec("X12", "功能承载分散度", 1, "d_eff", "mean_f 1/(|V_0| sum_i p_if^2)"),
    IndicatorSpec("X13", "单槽局部可替代率", 1, "a_slot", "替代槽数/(3|M|)"),
    IndicatorSpec("X14", "任务连接可绕行率", 1, "b_link", "可绕行跨平台段数/跨平台段数"),
    IndicatorSpec("X21", "受扰任务按时恢复率", 2, "p_timely", "按时恢复事件权重/失效事件权重"),
    IndicatorSpec("X22", "恢复响应迅捷度", 2, "v_rec", "加权 max(0,1-tau/T_max)"),
    IndicatorSpec("X23", "期末任务保持度", 2, "Q_H", "Q(H)"),
    IndicatorSpec("X31", "冲击谷底保持度", 3, "Q_min", "min_t Q(t)"),
    IndicatorSpec("X32", "全过程任务韧性", 3, "R", "H^-1 int_0^H Q(t) dt"),
    IndicatorSpec("X33", "韧性损失挽回度", 3, "Gamma", "max(0,R_pi-R_no)/(1-R_no)"),
    IndicatorSpec("X41", "配置稳定保持度", 4, "u_slot", "mean_a(1-changed_slots_a/(3|M|))"),
    IndicatorSpec("X42", "空间就近调配度", 4, "u_shift", "mean_a(1-mean_shift_a/D_max)"),
    IndicatorSpec("X43", "期末有效容量裕度", 4, "M_rem", "有效剩余容量/存活总容量"),
)
INDICATOR_CODES = tuple(spec.code for spec in INDICATOR_SPECS)


@dataclass(frozen=True)
class FailureEpisode:
    task_id: str
    failed_at: float
    recovered_at: float | None
    duration: float | None
    weight: float


@dataclass(frozen=True)
class StructuralIndicators:
    values: tuple[float, float, float, float]
    total_demand: int
    external_links: int
    bypass_links: int
    replaceable_slots: int


@dataclass(frozen=True)
class RunPerformance:
    planning_times_ms: tuple[float, ...]
    scenario_elapsed_ms: float
    peak_memory_mb: float | None = None


@dataclass(frozen=True)
class RunEvaluation:
    scenario_name: str
    policy_name: str
    indicators: Mapping[str, float]
    subindices: tuple[float, float, float, float]
    wp: float
    ws: float
    r_no: float
    delta_r: float
    episodes: tuple[FailureEpisode, ...]
    never_interrupted_tasks: int
    timely_count: int
    late_count: int
    unrecovered_count: int
    raw_mean_recovery_seconds: float | None
    raw_mean_changed_slots: float | None
    raw_mean_shift_km: float | None
    raw_terminal_margin: float
    activation_count: int
    performance: RunPerformance
    result: SimulationResult | MultiWaveSimulationResult
    baseline: SimulationResult | MultiWaveSimulationResult


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float
    ci95_half_width: float


@dataclass(frozen=True)
class BatchSummary:
    policy_name: str
    replicates: int
    secondary: Mapping[str, Estimate]
    per_replicate: Mapping[str, Estimate]
    batch_subindices: tuple[float, float, float, float]
    batch_wp: float
    batch_ws: float
    mean_delta_r: float
    planning_mean_ms: float | None
    planning_p95_ms: float | None
    planning_max_ms: float | None
    scenario_mean_ms: float


@dataclass(frozen=True)
class BatchEvaluation:
    runs: tuple[RunEvaluation, ...]
    summaries: tuple[BatchSummary, ...]
    wall_seconds: float
    peak_memory_mb: float | None


def _weights(weights: Iterable[float]) -> tuple[float, float, float, float]:
    result = tuple(float(value) for value in weights)
    if len(result) != 4 or any(not 0 < value <= 1 for value in result) or not isclose(sum(result), 1.0, abs_tol=1e-10):
        raise ValueError("four positive weights must sum to one")
    return result  # type: ignore[return-value]


def aggregate_indices(values: Mapping[str, float], weights: Iterable[float] = DEFAULT_WEIGHTS
                      ) -> tuple[tuple[float, float, float, float], float, float]:
    """同维等权，跨维同时给出几何 WP 与线性 WS。"""
    lam = _weights(weights)
    indices = (fmean(values[c] for c in INDICATOR_CODES[:4]),
               fmean(values[c] for c in INDICATOR_CODES[4:7]),
               fmean(values[c] for c in INDICATOR_CODES[7:10]),
               fmean(values[c] for c in INDICATOR_CODES[10:13]))
    wp = 0.0 if any(index == 0 for index in indices) else _product(
        index ** weight for index, weight in zip(indices, lam))
    ws = sum(index * weight for index, weight in zip(indices, lam))
    return indices, wp, ws


def _product(values: Iterable[float]) -> float:
    out = 1.0
    for value in values:
        out *= value
    return out


def _usable(network: Network):
    nodes = {node.node_id: node for node in network.nodes}
    return nodes, {r.resource_id: r for r in network.resources
                   if r.available and nodes[r.node_id].alive}


def compute_structural_indicators(network: Network, initial_assignments: Iterable[Assignment]
                                  ) -> StructuralIndicators:
    """在 t=0 计算 X11–X14；替代及绕行均扣除原配置实际占用。"""
    initial = tuple(initial_assignments)
    if not validate_configuration(network, initial).valid:
        raise ValueError("initial configuration must be valid")
    nodes, available = _usable(network)
    alive = tuple(node for node in network.nodes if node.alive)
    tasks = {task.task_id: task for task in network.tasks}
    demand = sum(task.demand for task in network.tasks)
    load = Counter()
    for binding in initial:
        for rid in binding.resource_ids:
            load[rid] += tasks[binding.task_id].demand
    totals = Counter()
    by_node = Counter()
    for resource in available.values():
        totals[resource.function_type] += resource.capacity
        by_node[resource.node_id, resource.function_type] += resource.capacity
    x11 = fmean(max(0.0, 1.0 - demand / totals[kind]) if totals[kind] else 0.0
                for kind in ("S", "D", "A"))
    x12 = fmean(1.0 / (len(alive) * sum((by_node[node.node_id, kind] / totals[kind]) ** 2
                                          for node in alive))
                if alive and totals[kind] else 0.0 for kind in ("S", "D", "A"))
    enabled = {(link.source, link.target) for link in network.links if link.enabled}

    def hop(source: str, target: str, banned: tuple[str, str] | None = None) -> bool:
        return source == target or ((source, target) in enabled and (source, target) != banned)

    def choice(kind: str, old: str, task_id: str):
        task = tasks[task_id]
        return (r for r in available.values()
                if r.function_type == kind and r.resource_id != old
                and r.capacity - load[r.resource_id] >= task.demand
                and resource_covers_task(nodes[r.node_id], r, task))

    replaceable = external = bypass = 0
    for binding in initial:
        sid, did, aid = binding.resource_ids
        ns, nd, na = (available[rid].node_id for rid in binding.resource_ids)
        for kind, old in (("S", sid), ("D", did), ("A", aid)):
            good = any((hop(r.node_id, nd) if kind == "S" else
                        hop(ns, r.node_id) and hop(r.node_id, na) if kind == "D" else
                        hop(nd, r.node_id)) for r in choice(kind, old, binding.task_id))
            replaceable += int(good)
        for segment, (source, target) in enumerate(((ns, nd), (nd, na))):
            if source == target:
                continue
            external += 1
            banned = (source, target)
            via_d = any(hop(ns, r.node_id, banned) and hop(r.node_id, na, banned)
                        for r in choice("D", did, binding.task_id))
            if segment == 0:
                via_end = any(hop(r.node_id, nd, banned)
                              for r in choice("S", sid, binding.task_id))
            else:
                via_end = any(hop(nd, r.node_id, banned)
                              for r in choice("A", aid, binding.task_id))
            bypass += int(via_d or via_end)
    x13 = replaceable / (3 * len(network.tasks)) if network.tasks else 0.0
    x14 = bypass / external if external else 1.0
    return StructuralIndicators((x11, x12, x13, x14), demand, external, bypass, replaceable)


def extract_failure_episodes(samples: Iterable[TimeSample], network: Network
                             ) -> tuple[FailureEpisode, ...]:
    """按采样因果序扫描 1→0 与 0→1；未恢复的新波不重置计时。"""
    stream = tuple(samples)
    if not stream:
        raise ValueError("samples cannot be empty")
    tasks = {task.task_id: task for task in network.tasks}
    previous = {tid: stream[0].task_satisfaction[tid] for tid in tasks}
    open_at: dict[str, float] = {}
    out: list[FailureEpisode] = []
    for sample in stream[1:]:
        for tid, task in tasks.items():
            now = sample.task_satisfaction[tid]
            if previous[tid] and not now:
                open_at[tid] = sample.time
            elif not previous[tid] and now and tid in open_at:
                start = open_at.pop(tid)
                out.append(FailureEpisode(tid, start, sample.time,
                                          sample.time - start, task.weight))
            previous[tid] = now
    out.extend(FailureEpisode(tid, start, None, None, tasks[tid].weight)
               for tid, start in open_at.items())
    return tuple(sorted(out, key=lambda e: (e.failed_at, e.task_id)))


@lru_cache(maxsize=64)
def _diameter(positions: tuple[tuple[float, float], ...]) -> float:
    maximum = max((hypot(a[0] - b[0], a[1] - b[1])
                   for i, a in enumerate(positions) for b in positions[i + 1:]),
                  default=0.0)
    return maximum if maximum > 0 else 1.0


def _terminal_margin(network: Network, sample: TimeSample) -> float:
    _, resources = _usable(network)
    total = sum(resource.capacity for resource in resources.values())
    if not total:
        return 0.0
    tasks = {task.task_id: task for task in network.tasks}
    load = Counter()
    for binding in sample.assignments:
        if sample.task_satisfaction[binding.task_id]:
            for rid in binding.resource_ids:
                load[rid] += tasks[binding.task_id].demand
    return sum(max(0, r.capacity - load[rid]) for rid, r in resources.items()) / total


def evaluate_run_comprehensive(
    result: SimulationResult | MultiWaveSimulationResult,
    baseline: SimulationResult | MultiWaveSimulationResult,
    *, weights: Iterable[float] = DEFAULT_WEIGHTS,
    structural: StructuralIndicators | None = None,
    scenario_name: str = "", policy_name: str = "",
    performance: RunPerformance | None = None,
) -> RunEvaluation:
    """由成对仿真计算 13 指标；不把软件性能混入作战指数。"""
    if (type(result) is not type(baseline) or result.network != baseline.network
            or result.initial_assignments != baseline.initial_assignments
            or result.horizon != baseline.horizon
            or result.max_reconfig_time != baseline.max_reconfig_time):
        raise ValueError("paired runs must share scenario and horizon")
    if isinstance(result, SimulationResult):
        same_disturbance = (result.disturbance == baseline.disturbance
                            and result.disturbance_time == baseline.disturbance_time
                            and result.post_disturbance_network == baseline.post_disturbance_network)
    else:
        same_disturbance = (result.waves == baseline.waves
                            and result.post_wave_networks == baseline.post_wave_networks
                            and result.final_network == baseline.final_network)
    if not same_disturbance:
        raise ValueError("paired runs must share scenario and horizon")
    last_wave = (result.waves[-1].time if isinstance(result, MultiWaveSimulationResult)
                 else result.disturbance_time)
    limit = result.max_reconfig_time
    if limit is None:
        limit = result.horizon - last_wave
    if result.horizon + 1e-12 < last_wave + limit:
        raise ValueError("observation horizon truncates the last recovery window")
    structure = structural or compute_structural_indicators(result.network,
                                                              result.initial_assignments)
    episodes = extract_failure_episodes(result.samples, result.network)
    timely = tuple(e for e in episodes if e.duration is not None
                   and e.duration <= limit + 1e-12)
    late = tuple(e for e in episodes if e.duration is not None
                 and e.duration > limit + 1e-12)
    total_weight = sum(e.weight for e in episodes)
    x21 = sum(e.weight for e in timely) / total_weight if episodes else 1.0
    x22 = (sum(e.weight * (max(0.0, 1.0 - e.duration / limit) if limit > 0 else 1.0)
               for e in timely) / total_weight if episodes else 1.0)
    r_pi, r_no = resilience(result), resilience(baseline)
    delta = r_pi - r_no
    x33 = min(1.0, max(0.0, delta) / (1.0 - r_no)) if r_no < 1 - 1e-12 else 1.0
    last = {a.task_id: a for a in result.initial_assignments}
    resources = {r.resource_id: r for r in result.network.resources}
    nodes = {n.node_id: n for n in result.network.nodes}
    diameter = _diameter(tuple(n.position for n in result.network.nodes
                               if n.position is not None))
    stable, nearby, changed_counts, all_shifts = [], [], [], []
    for sample in result.samples:
        if sample.kind != EventKind.ACTIVATION:
            continue
        changed, shifts = 0, []
        current = {binding.task_id: binding for binding in sample.assignments
                   if sample.task_satisfaction[binding.task_id]}
        for task_id in last.keys() | current.keys():
            previous, binding = last.get(task_id), current.get(task_id)
            if previous is None or binding is None:
                # 解除或重新建立完整任务绑定均改变三个功能槽位。
                changed += 3
                continue
            for old_id, new_id in zip(previous.resource_ids, binding.resource_ids):
                if old_id != new_id:
                    changed += 1
                    old_node = nodes[resources[old_id].node_id]
                    new_node = nodes[resources[new_id].node_id]
                    if old_node.position is not None and new_node.position is not None:
                        shifts.append(hypot(old_node.position[0] - new_node.position[0],
                                            old_node.position[1] - new_node.position[1]))
        last = current
        changed_counts.append(changed)
        all_shifts.extend(shifts)
        stable.append(1.0 - changed / (3 * len(result.network.tasks)))
        nearby.append(max(0.0, 1.0 - (fmean(shifts) if shifts else 0.0) / diameter))
    final_network = (result.final_network if isinstance(result, MultiWaveSimulationResult)
                     else result.post_disturbance_network)
    margin = _terminal_margin(final_network, result.samples[-1])
    if stable:
        x41, x42, x43 = fmean(stable), fmean(nearby), margin
    elif episodes:
        x41 = x42 = x43 = 0.0
    else:
        x41 = x42 = 1.0
        x43 = margin
    values = dict(zip(INDICATOR_CODES, (*structure.values, x21, x22,
                                        result.samples[-1].q,
                                        min(s.q for s in result.samples), r_pi, x33,
                                        x41, x42, x43)))
    if any(not -1e-12 <= value <= 1 + 1e-12 for value in values.values()):
        raise AssertionError("indicator outside [0,1]")
    subindices, wp, ws = aggregate_indices(values, weights)
    ever = {e.task_id for e in episodes}
    return RunEvaluation(
        scenario_name, policy_name, values, subindices, wp, ws, r_no, delta,
        episodes, len(result.network.tasks) - len(ever), len(timely), len(late),
        sum(e.recovered_at is None for e in episodes),
        sum(e.weight * e.duration for e in timely) / sum(e.weight for e in timely)
        if timely else None,
        fmean(changed_counts) if changed_counts else None,
        fmean(all_shifts) if all_shifts else None, margin, len(stable),
        performance or RunPerformance((), 0.0), result, baseline)


def _estimate(values: Iterable[float]) -> Estimate:
    xs = tuple(values)
    if not xs:
        raise ValueError("cannot aggregate empty samples")
    sd = stdev(xs) if len(xs) > 1 else 0.0
    return Estimate(fmean(xs), sd, 1.96 * sd / sqrt(len(xs)))


def _p95(values: tuple[float, ...]) -> float:
    ordered = sorted(values)
    return ordered[max(0, int(0.95 * len(ordered) + 0.999999) - 1)]


class _TimedPolicy:
    def __init__(self, policy: ReconfigurationPolicy):
        self.policy = policy
        self.times: list[float] = []

    def plan(self, network: Network, current: tuple[Assignment, ...]):
        start = perf_counter()
        try:
            return self.policy.plan(network, current)
        finally:
            self.times.append((perf_counter() - start) * 1000.0)


def _simulate(scenario: Scenario | MultiWaveScenario, policy: ReconfigurationPolicy):
    kwargs = dict(horizon=scenario.horizon, decision_delay=scenario.decision_delay,
                  transition_delay=scenario.transition_delay,
                  max_reconfig_time=scenario.max_reconfig_time,
                  transition_delay_model=scenario.transition_delay_model)
    if isinstance(scenario, MultiWaveScenario):
        return run_multi_wave_simulation(scenario.network, scenario.initial_assignments,
                                         scenario.waves, policy, **kwargs)
    return run_simulation(scenario.network, scenario.initial_assignments,
                          scenario.disturbance, policy,
                          disturbance_time=scenario.disturbance_time, **kwargs)


def evaluate_batch_comprehensive(
    scenarios: Iterable[Scenario | MultiWaveScenario],
    policies: Iterable[ReconfigurationPolicy], *,
    weights: Iterable[float] = DEFAULT_WEIGHTS,
    measure_memory: bool = False,
) -> BatchEvaluation:
    """每个场景仅运行一次无重构基线，并在策略间共享。"""
    cases, selected = tuple(scenarios), tuple(policies)
    if not cases or not selected:
        raise ValueError("scenarios and policies must be nonempty")
    lam = _weights(weights)
    names = [type(p).__name__ for p in selected]
    if len(set(names)) != len(names):
        raise ValueError("policy names must be unique")
    import tracemalloc
    if measure_memory:
        tracemalloc.start()
    start = perf_counter()
    runs = []
    structural_cache: dict[tuple[int, tuple[Assignment, ...]], StructuralIndicators] = {}
    try:
        for scenario in cases:
            key = (id(scenario.network), scenario.initial_assignments)
            if key not in structural_cache:
                structural_cache[key] = compute_structural_indicators(
                    scenario.network, scenario.initial_assignments)
            structure = structural_cache[key]
            baseline = _simulate(scenario, NoReconfiguration())
            for policy, name in zip(selected, names):
                timed = _TimedPolicy(policy)
                begin = perf_counter()
                # 基线策略直接复用同场景反事实结果，不重复跑第二次。
                result = baseline if isinstance(policy, NoReconfiguration) else _simulate(scenario, timed)
                evaluated = evaluate_run_comprehensive(
                    result, baseline, weights=lam, structural=structure,
                    scenario_name=scenario.name, policy_name=name,
                    performance=RunPerformance(tuple(timed.times), 0.0))
                elapsed = (perf_counter() - begin) * 1000.0
                runs.append(replace(
                    evaluated, performance=RunPerformance(tuple(timed.times), elapsed)))
        summaries = []
        for name in names:
            subset = [run for run in runs if run.policy_name == name]
            secondary = {code: _estimate(run.indicators[code] for run in subset)
                         for code in INDICATOR_CODES}
            per = {f"I{i + 1}": _estimate(run.subindices[i] for run in subset)
                   for i in range(4)}
            per.update(WP=_estimate(run.wp for run in subset),
                       WS=_estimate(run.ws for run in subset))
            batch_indices, batch_wp, batch_ws = aggregate_indices(
                {code: estimate.mean for code, estimate in secondary.items()}, lam)
            planning = tuple(t for run in subset for t in run.performance.planning_times_ms)
            summaries.append(BatchSummary(
                name, len(subset), secondary, per, batch_indices, batch_wp,
                batch_ws, fmean(run.delta_r for run in subset),
                fmean(planning) if planning else None,
                _p95(planning) if planning else None,
                max(planning) if planning else None,
                fmean(run.performance.scenario_elapsed_ms for run in subset)))
        peak = tracemalloc.get_traced_memory()[1] / 1_000_000 if measure_memory else None
        return BatchEvaluation(tuple(runs), tuple(summaries), perf_counter() - start, peak)
    finally:
        if measure_memory:
            tracemalloc.stop()


def random_weight_vectors(count: int = 500, *, seed: int = 42
                          ) -> tuple[tuple[float, float, float, float], ...]:
    if type(count) is not int or count < 1:
        raise ValueError("count must be positive")
    rng = Random(seed)
    out = []
    while len(out) < count:
        values = [rng.uniform(.10, .50) for _ in range(3)]
        fourth = 1.0 - sum(values)
        if .10 <= fourth <= .50:
            out.append((*values, fourth))
    return tuple(out)


@dataclass(frozen=True)
class WeightSensitivity:
    profiles: Mapping[str, Mapping[str, tuple[float, float]]]
    random_count: int
    top1_hit_rate: float
    pairwise_order_stability: float
    mean_kendall_tau: float
    random_top_gap: tuple[float, ...]
    random_kendall_tau: tuple[float, ...]
    random_top1_hit: tuple[bool, ...]


def analyze_weight_sensitivity(
    alternatives: Mapping[str, tuple[float, float, float, float]], *,
    random_count: int = 500, seed: int = 42,
) -> WeightSensitivity:
    """对同一批四维方案比较 WP/WS；平局按名称确定性破除。"""
    if len(alternatives) < 2:
        raise ValueError("at least two alternatives required")
    names = tuple(sorted(alternatives))
    def scores(lam):
        return {name: (0.0 if any(v == 0 for v in alternatives[name]) else
                       _product(v ** w for v, w in zip(alternatives[name], lam)),
                       sum(v * w for v, w in zip(alternatives[name], lam)))
                for name in names}
    profiles = {label: scores(lam) for label, lam in WEIGHT_PROFILES.items()}
    hits, orders, taus, gaps = [], [], [], []
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    for lam in random_weight_vectors(random_count, seed=seed):
        scored = scores(lam)
        hits.append(max(names, key=lambda n: (scored[n][0], n)) ==
                    max(names, key=lambda n: (scored[n][1], n)))
        sorted_wp = sorted((scored[n][0] for n in names), reverse=True)
        gaps.append(sorted_wp[0] - sorted_wp[1])
        signs = []
        for a, b in pairs:
            x = (scored[a][0] > scored[b][0]) - (scored[a][0] < scored[b][0])
            y = (scored[a][1] > scored[b][1]) - (scored[a][1] < scored[b][1])
            signs.append((x, y))
        orders.append(fmean(x == y for x, y in signs))
        taus.append(fmean(x * y for x, y in signs))
    return WeightSensitivity(profiles, random_count, fmean(hits), fmean(orders),
                             fmean(taus), tuple(gaps), tuple(taus), tuple(hits))
