"""四大套件、十项子实验的配对输入、结算及软件性能测量。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod, sqrt
from random import Random
from statistics import fmean
from time import perf_counter
from typing import Mapping

from .air_combat import (AirCombatNetworkBundle, generate_air_combat_mission_network,
                         generate_fixed_radius_jamming, make_coverage_off_twin)
from .comprehensive_eval import (INDICATOR_CODES, WEIGHT_PROFILES, BatchEvaluation,
                                  WeightSensitivity, compute_structural_indicators,
                                  evaluate_batch_comprehensive, random_weight_vectors)
from .design_loop import (DESIGN_VARIANTS, build_air_combat_design_variants,
                          generate_adaptive_capacity_strike,
                          verify_design_variants_equal_budget)
from .models import Disturbance, DisturbanceWave, Network, Resource
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, SpatialNearestReconfiguration)
from .scenarios import MultiWaveScenario, Scenario
from .simulation import MultiWaveSimulationResult, TransitionDelayModel
from .validation import validate_configuration


@dataclass(frozen=True)
class ThesisExperimentsResult:
    quick: bool
    structural_rows: tuple[dict, ...]
    condition_rows: tuple[dict, ...]
    replicate_rows: tuple[dict, ...]
    trajectories: tuple[dict, ...]
    correlation_rows: tuple[dict, ...]
    correlation_matrix: tuple[dict, ...]
    weight_rows: tuple[dict, ...]
    performance_rows: tuple[dict, ...]
    effect_rows: tuple[dict, ...]
    reproducible_500: bool
    maximum_replay_deviation: float
    wall_seconds: float


def _policies(n: int, quick: bool = False):
    coeff = .05 * 100.0 / n
    all_policies = (NoReconfiguration(), FirstFitReconfiguration(),
                    PrioritySwapReconfiguration(),
                    SpatialNearestReconfiguration(per_changed_slot=coeff,
                                                  per_distance_unit=.025,
                                                  max_candidate_checks=2000))
    return all_policies


def _delay(n: int):
    return TransitionDelayModel(1.0, .05 * 100.0 / n, .025)


@lru_cache(maxsize=12)
def _mission(n: int, seed: int = 42):
    return generate_air_combat_mission_network(n, seed=seed)


@lru_cache(maxsize=12)
def _variants(n: int, seed: int = 42):
    return build_air_combat_design_variants(n, seed_net=seed)


def _affected(bundle: AirCombatNetworkBundle, disturbance: Disturbance) -> bool:
    return not validate_configuration(bundle.network.apply_disturbance(disturbance),
                                      bundle.initial_assignments).valid


def _jam(bundle: AirCombatNetworkBundle, radius: float, seed: int,
         *, require_affected: bool = True) -> Disturbance:
    for attempt in range(1000):
        rng = Random(seed + 7919 * attempt)
        center = (rng.uniform(115.0, 155.0), rng.uniform(25.0, 175.0))
        disturbance = generate_fixed_radius_jamming(bundle.network, center, radius).disturbance
        if not require_affected or _affected(bundle, disturbance):
            return disturbance
    raise RuntimeError("could not sample an affected jamming disturbance")


def _paired_jam(bundles: Mapping[str, AirCombatNetworkBundle], radius: float,
                seed: int) -> dict[str, Disturbance]:
    """所有构型使用完全相同的圆心，整组接纳受扰样本。"""
    for attempt in range(1000):
        rng = Random(seed + 7919 * attempt)
        center = (rng.uniform(115.0, 155.0), rng.uniform(25.0, 175.0))
        out = {name: generate_fixed_radius_jamming(bundle.network, center,
                                                    radius).disturbance
               for name, bundle in bundles.items()}
        if all(_affected(bundles[name], disturbance)
               for name, disturbance in out.items()):
            return out
    raise RuntimeError("could not collect a paired affected jamming group")


def _radius_gradient_jam(bundle: AirCombatNetworkBundle,
                         radii: tuple[float, ...], seed: int) -> dict[float, Disturbance]:
    """半径梯度使用同一圆心；最小半径也须实际使任务受扰。"""
    for attempt in range(1000):
        rng = Random(seed + 7919 * attempt)
        center = (rng.uniform(115.0, 155.0), rng.uniform(25.0, 175.0))
        out = {radius: generate_fixed_radius_jamming(
            bundle.network, center, radius).disturbance for radius in radii}
        if _affected(bundle, out[min(radii)]):
            return out
    raise RuntimeError("could not sample an affected radius gradient")


def _single(bundle: AirCombatNetworkBundle, disturbance: Disturbance, name: str,
            deadline: float = 4.6, horizon: float = 12.0) -> Scenario:
    return Scenario(bundle.network, bundle.initial_assignments,
                    disturbance=disturbance, horizon=horizon,
                    max_reconfig_time=deadline,
                    transition_delay_model=_delay(len(bundle.network.nodes)), name=name)


def _multi(bundle: AirCombatNetworkBundle, cadence: float, seed: int,
           name: str, *, first: Disturbance | None = None,
           third_ids: tuple[str, ...] | None = None) -> MultiWaveScenario:
    n = len(bundle.network.nodes)
    first = first or _jam(bundle, 35.0, seed)
    second = generate_adaptive_capacity_strike(bundle.network,
                                               max(1, round(.08 * n)), tie_seed=seed + 100_000)
    used = set(second.failed_nodes)
    available = [node.node_id for node in bundle.network.nodes if node.node_id not in used]
    third = Disturbance(failed_nodes=third_ids or tuple(sorted(
        Random(seed + 200_000).sample(available, max(1, round(.06 * n))))))
    horizon = 12.0 if cadence == 2.0 else 14.0 if cadence == 3.5 else 17.0
    return MultiWaveScenario(
        bundle.network, bundle.initial_assignments,
        (DisturbanceWave(0.0, first), DisturbanceWave(cadence, second),
         DisturbanceWave(2 * cadence, third)), horizon=horizon,
        max_reconfig_time=5.0, transition_delay_model=_delay(n), name=name)


def _phase_rows(data: BatchEvaluation, suite: str, experiment: str, condition: str,
                variant: str, n: int, intensity: float | None, deadline: float,
                condition_rows: list[dict], replicate_rows: list[dict],
                trajectories: list[dict], *, preserve_trace: bool = False):
    for summary in data.summaries:
        row = dict(suite=suite, experiment=experiment, condition=condition,
                   variant=variant, nodes=n, resources=3*n,
                   tasks=n//5, intensity=intensity, deadline_s=deadline,
                   policy=summary.policy_name, replicates=summary.replicates,
                   **{f"I{i+1}": value for i, value in enumerate(summary.batch_subindices)},
                   # 正式主统计量与标准差、区间共用逐样本 WP 的统计单位。
                   wp=summary.per_replicate["WP"].mean,
                   ws=summary.per_replicate["WS"].mean,
                   wp_from_mean_indicators=summary.batch_wp,
                   per_replicate_wp=summary.per_replicate["WP"].mean,
                   wp_sd=summary.per_replicate["WP"].sd,
                   wp_ci95=summary.per_replicate["WP"].ci95_half_width,
                   wp_ci_low=summary.per_replicate["WP"].mean - summary.per_replicate["WP"].ci95_half_width,
                   wp_ci_high=summary.per_replicate["WP"].mean + summary.per_replicate["WP"].ci95_half_width,
                   per_replicate_ws=summary.per_replicate["WS"].mean,
                   ws_sd=summary.per_replicate["WS"].sd,
                   ws_ci95=summary.per_replicate["WS"].ci95_half_width,
                   mean_delta_r=summary.mean_delta_r,
                   planning_mean_ms=summary.planning_mean_ms,
                   planning_p95_ms=summary.planning_p95_ms,
                   planning_max_ms=summary.planning_max_ms,
                   scenario_mean_ms=summary.scenario_mean_ms)
        policy_runs = [run for run in data.runs if run.policy_name == summary.policy_name]
        row["mean_cancelled_plans"] = fmean(
            sum(sample.kind.value == "CANCELLED" for sample in run.result.samples)
            for run in policy_runs)
        for i in range(1, 5):
            row[f"I{i}_sd"] = summary.per_replicate[f"I{i}"].sd
            row[f"I{i}_ci95"] = summary.per_replicate[f"I{i}"].ci95_half_width
        row.update({code: summary.secondary[code].mean for code in INDICATOR_CODES})
        condition_rows.append(row)
    for run in data.runs:
        row = dict(suite=suite, experiment=experiment, condition=condition,
                   variant=variant, nodes=n, intensity=intensity,
                   deadline_s=deadline, scenario=run.scenario_name,
                   policy=run.policy_name,
                   **{f"I{i+1}": value for i, value in enumerate(run.subindices)},
                   wp=run.wp, ws=run.ws, r_no=run.r_no, delta_r=run.delta_r,
                   episodes=len(run.episodes), timely=run.timely_count,
                   late=run.late_count, unrecovered=run.unrecovered_count,
                   never_interrupted=run.never_interrupted_tasks,
                   raw_mean_recovery_s=run.raw_mean_recovery_seconds,
                   raw_mean_changed_slots=run.raw_mean_changed_slots,
                   raw_mean_shift_km=run.raw_mean_shift_km,
                   raw_terminal_margin=run.raw_terminal_margin,
                   activation_count=run.activation_count,
                   cancelled_plans=sum(s.kind.value == "CANCELLED"
                                       for s in run.result.samples),
                   scenario_elapsed_ms=run.performance.scenario_elapsed_ms,
                   planning_times_ms=list(run.performance.planning_times_ms))
        row.update(run.indicators)
        replicate_rows.append(row)
        if preserve_trace and run.scenario_name.endswith("_0"):
            trajectories.append(dict(experiment=experiment, condition=condition,
                                     variant=variant, policy=run.policy_name,
                                     horizon=run.result.horizon,
                                     deadline_s=deadline,
                                     disturbance_times=[w.time for w in run.result.waves]
                                     if isinstance(run.result, MultiWaveSimulationResult) else
                                     [run.result.disturbance_time],
                                     samples=[dict(time=s.time, kind=s.kind.value, q=s.q)
                                              for s in run.result.samples]))


def _structure_row(label: str, level: float, bundle: AirCombatNetworkBundle) -> dict:
    structure = compute_structural_indicators(bundle.network, bundle.initial_assignments)
    return dict(factor=label, level=level, nodes=len(bundle.network.nodes),
                X11=structure.values[0], X12=structure.values[1],
                X13=structure.values[2], X14=structure.values[3],
                I1=fmean(structure.values))


def _capacity_gradient(base: AirCombatNetworkBundle, extra: int) -> AirCombatNetworkBundle:
    if extra == 0:
        return base
    resources = tuple(replace(r, capacity=r.capacity + extra) for r in base.network.resources)
    return replace(base, network=replace(base.network, resources=resources))


def _dispersion_gradient(base: AirCombatNetworkBundle, steps: int) -> AirCombatNetworkBundle:
    """仅在同功能资源间转移闲置容量，守恒总容量且保留初始绑定。"""
    if steps == 0:
        return base
    resources = list(base.network.resources)
    occupied = {a.task_id: a for a in base.initial_assignments}
    load = {}
    tasks = {task.task_id: task for task in base.network.tasks}
    for a in occupied.values():
        for rid in a.resource_ids:
            load[rid] = load.get(rid, 0) + tasks[a.task_id].demand
    for _ in range(steps):
        for kind in ("S", "D", "A"):
            donors = [i for i, r in enumerate(resources) if r.function_type == kind
                      and (int(r.node_id[1:]) - 1) % 10 in (0, 1, 8)
                      and r.capacity > max(1, load.get(r.resource_id, 0))]
            receivers = [i for i, r in enumerate(resources) if r.function_type == kind
                         and (int(r.node_id[1:]) - 1) % 10 not in (0, 1, 8)]
            if donors and receivers:
                source = max(donors, key=lambda i: (resources[i].capacity, -i))
                target = min(receivers, key=lambda i: (resources[i].capacity, i))
                resources[source] = replace(resources[source], capacity=resources[source].capacity - 1)
                resources[target] = replace(resources[target], capacity=resources[target].capacity + 1)
    return replace(base, network=replace(base.network, resources=tuple(resources)))


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2 + 1
        for index in order[start:end]:
            out[index] = rank
        start = end
    return out


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = fmean(xs), fmean(ys)
    numerator = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    return numerator / sqrt(dx * dy) if dx > 1e-24 and dy > 1e-24 else None


def _correlations(samples: list[dict]) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    stats = []
    matrix = []
    for x in INDICATOR_CODES:
        values = [float(row[x]) for row in samples]
        mean = fmean(values)
        sd = sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
        stats.append(dict(indicator=x, samples=len(values), minimum=min(values),
                          maximum=max(values), range=max(values)-min(values),
                          cv=sd / abs(mean) if abs(mean) > 1e-12 else None))
        for y in INDICATOR_CODES:
            other = [float(row[y]) for row in samples]
            matrix.append(dict(x=x, y=y, pearson=_pearson(values, other),
                               spearman=_pearson(_ranks(values), _ranks(other))))
    return tuple(stats), tuple(matrix)


def _sample_weight_sensitivity(
    alternatives: Mapping[str, tuple[tuple[float, float, float, float], ...]],
    *, seed: int,
) -> WeightSensitivity:
    """正式敏感性分析：每个权重先逐样本算 WP，再按方案取均值。"""
    names = tuple(sorted(alternatives))
    if len(names) < 2 or any(not alternatives[name] for name in names):
        raise ValueError("at least two nonempty alternatives are required")

    def scores(weights):
        return {name: (
            fmean(prod(value**weight for value, weight in zip(vector, weights))
                  for vector in alternatives[name]),
            fmean(sum(value*weight for value, weight in zip(vector, weights))
                  for vector in alternatives[name]),
        ) for name in names}

    profiles = {label:scores(weights) for label,weights in WEIGHT_PROFILES.items()}
    pairs = [(a,b) for i,a in enumerate(names) for b in names[i+1:]]
    hits, orders, taus, gaps = [], [], [], []
    for weights in random_weight_vectors(500,seed=seed):
        scored=scores(weights)
        hits.append(max(names,key=lambda name:(scored[name][0],name)) ==
                    max(names,key=lambda name:(scored[name][1],name)))
        ranked=sorted((scored[name][0] for name in names),reverse=True)
        gaps.append(ranked[0]-ranked[1])
        signs=[]
        for a,b in pairs:
            x=(scored[a][0]>scored[b][0])-(scored[a][0]<scored[b][0])
            y=(scored[a][1]>scored[b][1])-(scored[a][1]<scored[b][1])
            signs.append((x,y))
        orders.append(fmean(x==y for x,y in signs))
        taus.append(fmean(x*y for x,y in signs))
    return WeightSensitivity(profiles,500,fmean(hits),fmean(orders),fmean(taus),
                             tuple(gaps),tuple(taus),tuple(hits))


def _digest(batch: BatchEvaluation) -> tuple:
    return tuple((r.policy_name,
                  tuple((s.time, s.kind.value, s.q,
                         tuple(sorted(s.task_satisfaction.items())), s.assignments)
                        for s in r.result.samples),
                  tuple(r.indicators[code] for code in INDICATOR_CODES),
                  r.subindices, r.wp, r.ws)
                 for r in batch.runs)


def _effects(rows: list[dict]) -> tuple[dict, ...]:
    index = {(r["experiment"], r["condition"], r["variant"], r["policy"]): r for r in rows}
    output = []
    for r in rows:
        if r["experiment"] != "3":
            continue
        key = (r["experiment"], r["condition"])
        ff = index.get((*key, r["variant"], "FirstFitReconfiguration"))
        base = index.get((*key, "G_base", r["policy"]))
        original = index.get((*key, "G_base", "FirstFitReconfiguration"))
        if ff and base and original:
            output.append(dict(condition=r["condition"], variant=r["variant"],
                               policy=r["policy"],
                               policy_gain_wp=r["wp"] - ff["wp"],
                               architecture_gain_wp=r["wp"] - base["wp"],
                               coupled_gain_wp=r["wp"] - original["wp"],
                               policy_gain_r=r["X32"] - ff["X32"],
                               architecture_gain_r=r["X32"] - base["X32"],
                               coupled_gain_r=r["X32"] - original["X32"]))
    return tuple(output)


def run_thesis_experiments(*, quick: bool = False, seed: int = 42) -> ThesisExperimentsResult:
    """固定种子、配对扰动；正式模式 2/3 套件各条件 20 样本，规模 10 样本。"""
    started = perf_counter()
    structural: list[dict] = []
    conditions: list[dict] = []
    samples: list[dict] = []
    trajectories: list[dict] = []
    performance: list[dict] = []
    main = _mission(100, seed)
    base = _variants(100, seed)["G_base"]
    rep = 1 if quick else 20
    scale_rep = 1 if quick else 10
    selected = _policies(100, quick)

    # 1A：三种单因素梯度；其余两个因素保持基准不变。
    structural_variants = []
    for extra in (0, 1, 2) if quick else range(5):
        structural_variants.append(("容量冗余", extra, _capacity_gradient(base, extra)))
    for step in (0, 2, 4) if quick else range(5):
        structural_variants.append(("容量分散", step, _dispersion_gradient(base, step)))
    for edges in (3, 5, 7) if quick else range(3, 8):
        structural_variants.append(("有向边配额", edges,
                                    generate_air_combat_mission_network(
                                        100, seed=seed, edges_per_node=edges)))
    fixed_structural_strike = generate_adaptive_capacity_strike(
        base.network, 10, tie_seed=seed + 5_000)
    for factor, level, bundle in structural_variants:
        structural.append(_structure_row(factor, level, bundle))
        scenario = _single(bundle, fixed_structural_strike,
                           f"E1A_{factor}_{level}_0")
        batch = evaluate_batch_comprehensive((scenario,), selected)
        _phase_rows(batch, "一", "1A", f"{factor}_{level}", factor, 100,
                    level, 4.6, conditions, samples, trajectories)

    # 1B：同一扇区节点损耗施加于 Coverage ON/OFF 两个严格配对网络。
    off = make_coverage_off_twin(main)
    for y_cut in (95.0, 125.0) if quick else (60.0, 95.0, 125.0):
        failed = tuple(node.node_id for node in main.network.nodes
                       if node.position[1] < y_cut and
                       main.node_roles[node.node_id] in ("UAV_STRIKE", "MANNED_MULTI"))
        disturbance = Disturbance(failed_nodes=failed)
        for coverage, bundle in (("ON", main), ("OFF", off)):
            scenarios = (_single(bundle, disturbance, f"1B_{coverage}_{y_cut}_0"),)
            batch = evaluate_batch_comprehensive(scenarios, selected)
            _phase_rows(batch, "一", "1B", f"y_cut_{y_cut}_{coverage}", coverage,
                        100, y_cut, 4.6, conditions, samples, trajectories)

    # 2A：区域压制标准、强度与时限扫描；同一 replicate 的空间中心固定。
    jam_seeds = [seed + 10_000 + i for i in range(rep)]
    radii = (40.0,) if quick else (25.0, 35.0, 40.0, 50.0, 60.0)
    radius_groups = tuple(_radius_gradient_jam(main, radii, s) for s in jam_seeds)
    for radius in radii:
        scenarios = tuple(_single(main, group[radius], f"S1_r{radius}_{i}")
                          for i, group in enumerate(radius_groups))
        batch = evaluate_batch_comprehensive(scenarios, selected)
        _phase_rows(batch, "二", "2A", f"r{radius:g}", "mission", 100,
                    radius, 4.6, conditions, samples, trajectories,
                    preserve_trace=radius == 40.0)
    for deadline in (4.6,) if quick else (3.6, 4.0, 4.4, 4.8, 5.4):
        scenarios = tuple(_single(main, group[40.0],
                                  f"S1_T{deadline}_{i}", deadline)
                          for i, group in enumerate(radius_groups))
        batch = evaluate_batch_comprehensive(scenarios, selected)
        _phase_rows(batch, "二", "2A", f"T{deadline:g}", "mission", 100,
                    40.0, deadline, conditions, samples, trajectories)

    # 2B：自适应高容量斩首强度；同数量角色斩首和随机对照。
    for k in (10,) if quick else (4, 8, 10, 14, 18):
        scenarios = tuple(_single(main, generate_adaptive_capacity_strike(
            main.network, k, tie_seed=seed + 20_000 + i), f"S2_k{k}_{i}")
                          for i in range(rep))
        batch = evaluate_batch_comprehensive(scenarios, selected)
        _phase_rows(batch, "二", "2B", f"k{k}", "mission", 100,
                    k, 4.6, conditions, samples, trajectories,
                    preserve_trace=k == 10)
    for role in ("AEW_C2", "MANNED_MULTI", "random"):
        scenarios = []
        for i in range(rep):
            ids = [nid for nid, value in main.node_roles.items() if value == role] if role != "random" else [n.node_id for n in main.network.nodes]
            failed = tuple(sorted(Random(seed + 30_000 + i).sample(ids, 4)))
            scenarios.append(_single(main, Disturbance(failed_nodes=failed),
                                     f"S2_role_{role}_{i}"))
        batch = evaluate_batch_comprehensive(tuple(scenarios), selected)
        _phase_rows(batch, "二", "2B", f"role_{role}", "mission", 100,
                    4, 4.6, conditions, samples, trajectories)

    # 2C：高/中/低三种频率的相同类型复合打击。
    for cadence in (2.0,) if quick else (2.0, 3.5, 5.0):
        scenarios = tuple(_multi(main, cadence, seed + 40_000 + i,
                                 f"S3_dt{cadence}_{i}") for i in range(rep))
        batch = evaluate_batch_comprehensive(scenarios, selected)
        _phase_rows(batch, "二", "2C", f"dt{cadence:g}", "mission", 100,
                    cadence, 5.0, conditions, samples, trajectories,
                    preserve_trace=cadence == 2.0)

    # 3：独立于 Exp2 的种子，五构型同预算；每个索引共享攻击位置/规则。
    variants = _variants(100, seed)
    verify_design_variants_equal_budget(variants)
    third_conditions = ("S1", "S2", "S3_fast", "S3_mid")
    if quick:
        third_conditions = ("S1", "S2", "S3_fast")
    for label in third_conditions:
        paired = (_paired_jam(variants, 40.0 if label == "S1" else 35.0,
                              seed + 50_000 + i)
                  for i in range(rep)) if label != "S2" else ()
        paired = tuple(paired)
        shared_third = tuple(tuple(sorted(Random(seed + 250_000 + i).sample(
            [node.node_id for node in base.network.nodes], 6)))
                             for i in range(rep))
        for name in ("G_base", "V1", "V2", "V12", "V3"):
            bundle = variants[name]
            cases = []
            for i in range(rep):
                scenario_seed = seed + 50_000 + i
                if label == "S1":
                    disturbance = paired[i][name]
                    cases.append(_single(bundle, disturbance, f"E3_S1_{name}_{i}"))
                elif label == "S2":
                    disturbance = generate_adaptive_capacity_strike(
                        bundle.network, 10, tie_seed=scenario_seed)
                    cases.append(_single(bundle, disturbance, f"E3_S2_{name}_{i}"))
                else:
                    cadence = 2.0 if label == "S3_fast" else 3.5
                    cases.append(_multi(bundle, cadence, scenario_seed,
                                        f"E3_{label}_{name}_{i}",
                                        first=paired[i][name],
                                        third_ids=shared_third[i]))
            batch = evaluate_batch_comprehensive(tuple(cases), selected)
            _phase_rows(batch, "三", "3", label, name, 100, None,
                        5.0 if label.startswith("S3") else 4.6,
                        conditions, samples, trajectories)

    # 1C/1D：使用真实评估样本和构型—策略结果，不另造评分数据。
    corr_rows, corr_matrix = _correlations(samples)
    weight_rows = []
    for label, alternatives in (
        ("构型", {name: tuple(tuple(r[f"I{i}"] for i in range(1, 5))
                              for r in samples if r["experiment"] == "3"
                              and r["condition"] == "S2" and r["variant"] == name
                              and r["policy"] == type(selected[-1]).__name__)
                  for name in DESIGN_VARIANTS}),
        ("策略", {name: tuple(tuple(r[f"I{i}"] for i in range(1, 5))
                               for r in samples if r["experiment"] == "2A"
                               and r["condition"] == "r40" and r["policy"] == name)
                  for name in (type(policy).__name__ for policy in selected)}),
    ):
        if len(alternatives) < 2:
            continue
        sensitivity = _sample_weight_sensitivity(alternatives, seed=seed)
        weight_rows.append(dict(dataset=label, profile="随机500组", alternative="ALL",
                                wp=None, ws=None, top1_hit_rate=sensitivity.top1_hit_rate,
                                pairwise_stability=sensitivity.pairwise_order_stability,
                                kendall_tau=sensitivity.mean_kendall_tau))
        for index, (gap, tau, hit) in enumerate(zip(sensitivity.random_top_gap,
                                                   sensitivity.random_kendall_tau,
                                                   sensitivity.random_top1_hit)):
            weight_rows.append(dict(dataset=label, profile="随机扰动", alternative="ALL",
                                    random_index=index, wp=None, ws=None,
                                    wp_top_gap=gap, kendall_tau=tau,
                                    top1_hit=int(hit)))
        for profile, scores in sensitivity.profiles.items():
            for alternative, (wp, ws) in scores.items():
                weight_rows.append(dict(dataset=label, profile=profile,
                                        alternative=alternative, wp=wp, ws=ws,
                                        top1_hit_rate=None, pairwise_stability=None,
                                        kendall_tau=None))

    # 4A：六档规模，五构型、两类扰动；500 节点追加多波。
    sizes = (30, 100, 500) if quick else (30, 60, 100, 200, 300, 500)
    for n in sizes:
        variants_n = _variants(n, seed)
        verify_design_variants_equal_budget(variants_n)
        names_n = ("G_base", "V12") if quick else DESIGN_VARIANTS
        paired_single = tuple(_paired_jam(
            {name: variants_n[name] for name in names_n}, 40.0,
            seed + 70_000 + n*100 + i) for i in range(scale_rep)) if not quick else ()
        paired_multi = tuple(_paired_jam(
            {name: variants_n[name] for name in names_n}, 35.0,
            seed + 70_000 + n*100 + i) for i in range(scale_rep)) if not quick else ()
        common_third = tuple(tuple(sorted(Random(seed + 270_000 + n*100 + i).sample(
            [node.node_id for node in variants_n["G_base"].network.nodes],
            max(1, round(.06*n))))) for i in range(scale_rep)) if not quick else ()
        for name in names_n:
            bundle = variants_n[name]
            for label in ("S2",) if quick else ("S1", "S2", "S3"):
                cases = []
                for i in range(scale_rep):
                    scenario_seed = seed + 70_000 + n*100 + i
                    if label == "S1":
                        cases.append(_single(bundle, paired_single[i][name],
                                             f"E4_{n}_{name}_S1_{i}"))
                    elif label == "S2":
                        k = max(1, round(.13 * n))
                        cases.append(_single(bundle, generate_adaptive_capacity_strike(
                            bundle.network, k, tie_seed=scenario_seed),
                            f"E4_{n}_{name}_S2_{i}"))
                    else:
                        cases.append(_multi(bundle, 3.5, scenario_seed,
                                            f"E4_{n}_{name}_S3_{i}",
                                            first=paired_multi[i][name],
                                            third_ids=common_third[i]))
                batch = evaluate_batch_comprehensive(tuple(cases), _policies(n, quick))
                _phase_rows(batch, "四", "4A", label, name, n,
                            .13*n if label == "S2" else 40.0 if label == "S1" else 3.5,
                            5.0 if label == "S3" else 4.6,
                            conditions, samples, trajectories)

        # 4B：独立同种子基准；tracemalloc 只包裹这一组，避免扭曲正式作战结果。
        benchmark = variants_n["V12"]
        k = max(1, round(.13 * n))
        benchmark_cases = tuple(_single(
            benchmark, generate_adaptive_capacity_strike(
                benchmark.network, k, tie_seed=seed + 900_000 + i),
            f"E4B_{n}_{i}") for i in range(2 if quick else 10))
        measured = evaluate_batch_comprehensive(benchmark_cases, _policies(n),
                                                 measure_memory=True)
        for summary in measured.summaries:
            performance.append(dict(nodes=n, resources=3*n, tasks=n//5,
                                    policy=summary.policy_name,
                                    planning_mean_ms=summary.planning_mean_ms,
                                    planning_p95_ms=summary.planning_p95_ms,
                                    planning_max_ms=summary.planning_max_ms,
                                    policy_sim_and_eval_ms=summary.scenario_mean_ms,
                                    full_scenario_elapsed_ms=measured.wall_seconds * 1000.0
                                    / len(benchmark_cases),
                                    peak_memory_mb=measured.peak_memory_mb,
                                    wall_seconds=measured.wall_seconds))
        if n == 500:
            replay = evaluate_batch_comprehensive(benchmark_cases, _policies(n))
            reproducible = _digest(measured) == _digest(replay)
            maximum_deviation = max((abs(a.wp-b.wp) for a, b in zip(measured.runs,
                                                                    replay.runs)), default=0.0)
            if not reproducible:
                raise AssertionError("500-node deterministic replay differs")
    return ThesisExperimentsResult(quick, tuple(structural), tuple(conditions),
                                   tuple(samples), tuple(trajectories), corr_rows,
                                   corr_matrix, tuple(weight_rows), tuple(performance),
                                   _effects(conditions), reproducible,
                                   maximum_deviation, perf_counter() - started)
