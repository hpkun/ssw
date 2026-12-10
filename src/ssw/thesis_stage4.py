"""第四阶段补充实验：独立网络样本、难度梯度和配对证据。

此模块只组织既有网络、扰动、仿真和 13 项指标，不改变核心判据。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import comb
from random import Random
from statistics import fmean, stdev
from time import perf_counter
from typing import Iterable, Mapping

from .air_combat import (generate_air_combat_mission_network,
                         generate_fixed_radius_jamming)
from .comprehensive_eval import INDICATOR_CODES, evaluate_batch_comprehensive
from .design_loop import (DESIGN_VARIANTS, build_air_combat_design_variants,
                          generate_adaptive_capacity_strike,
                          verify_design_variants_equal_budget)
from .feasibility import (FeasibilityResult, FeasibilityStatus,
                          check_necessary_conditions, find_feasible_configuration,
                          fuse_feasibility_evidence)
from .models import Assignment, Disturbance, Network, Resource
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, SpatialNearestReconfiguration)
from .scenarios import Scenario
from .simulation import TransitionDelayModel
from .validation import validate_configuration


POLICIES = ("NoReconfiguration", "FirstFitReconfiguration",
            "PrioritySwapReconfiguration", "SpatialNearestReconfiguration")


@dataclass(frozen=True)
class Stage4Result:
    quick: bool
    parameters: Mapping[str, object]
    audit_rows: tuple[dict, ...]
    ensemble_rows: tuple[dict, ...]
    scale_rows: tuple[dict, ...]
    stress_rows: tuple[dict, ...]
    evidence_rows: tuple[dict, ...]
    summary_rows: tuple[dict, ...]
    paired_rows: tuple[dict, ...]
    trajectory_rows: tuple[dict, ...]
    wall_seconds: float


def _policies(n: int):
    slot_coeff = .05 * (100.0 / n)
    return (NoReconfiguration(), FirstFitReconfiguration(),
            PrioritySwapReconfiguration(),
            SpatialNearestReconfiguration(per_changed_slot=slot_coeff,
                                          per_distance_unit=.025,
                                          max_candidate_checks=2000))


def _scenario(network: Network, initial: tuple[Assignment, ...],
              disturbance: Disturbance, name: str) -> Scenario:
    n = len(network.nodes)
    return Scenario(network, initial, disturbance=disturbance,
                    name=name, horizon=12.0, max_reconfig_time=4.6,
                    transition_delay_model=TransitionDelayModel(
                        1.0, .05 * (100.0 / n), .025))


def _post_damage(network: Network, initial: tuple[Assignment, ...],
                 disturbance: Disturbance) -> tuple[int, float]:
    checked = validate_configuration(network.apply_disturbance(disturbance), initial)
    weights = {task.task_id: task.weight for task in network.tasks}
    affected = sum(not valid for valid in checked.task_valid.values())
    q = sum(weights[tid] for tid, valid in checked.task_valid.items() if valid) / sum(weights.values())
    return affected, q


def _record_batch(scenario: Scenario, *, cohort: str, topology_seed: int,
                  variant: str, condition: str, edge_quota: int,
                  reserve_cut: float, intensity: int | float,
                  rows: list[dict], trajectories: list[dict],
                  preserve_trajectory: bool = False):
    evaluated = evaluate_batch_comprehensive((scenario,), _policies(len(scenario.network.nodes)))
    affected, q0 = _post_damage(scenario.network, scenario.initial_assignments,
                                scenario.disturbance)
    disturbance = scenario.disturbance
    assert disturbance is not None
    for run in evaluated.runs:
        row = dict(cohort=cohort, network_n=len(scenario.network.nodes),
                   topology_seed=topology_seed, condition=condition,
                   variant=variant, policy=run.policy_name,
                   edge_quota=edge_quota, reserve_cut=reserve_cut,
                   intensity=intensity, affected_tasks=affected,
                   q_after_damage=q0, failed_nodes=len(disturbance.failed_nodes),
                   failed_links=len(disturbance.failed_links),
                   attack_fingerprint="|".join(disturbance.failed_nodes) + ";" +
                   "|".join(f"{a}>{b}" for a, b in disturbance.failed_links),
                   wp=run.wp, ws=run.ws, delta_r=run.delta_r,
                   r_rec=run.indicators["X32"], r_no=run.r_no,
                   **{f"I{i+1}": value for i, value in enumerate(run.subindices)},
                   **run.indicators)
        rows.append(row)
        if preserve_trajectory:
            for sample in run.result.samples:
                trajectories.append(dict(cohort=cohort, condition=condition,
                                         network_n=len(scenario.network.nodes),
                                         topology_seed=topology_seed,
                                         variant=variant, policy=run.policy_name,
                                         time=sample.time, kind=sample.kind.value,
                                         q=sample.q, horizon=scenario.horizon))
    return evaluated


def _reserve_downgrade(network: Network, initial: tuple[Assignment, ...],
                       fraction: float, seed: int) -> Network:
    """仅下调初始未绑定的高容量资源，保持原始联合配置有效。"""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be within [0,1]")
    used = {rid for binding in initial for rid in binding.resource_ids}
    candidates = sorted(r.resource_id for r in network.resources
                        if r.resource_id not in used and r.capacity > 1)
    Random(seed).shuffle(candidates)
    selected = set(candidates[:round(fraction * len(candidates))])
    changed = Network(network.nodes,
                      tuple(replace(r, capacity=1) if r.resource_id in selected else r
                            for r in network.resources),
                      network.links, network.tasks)
    if not validate_configuration(changed, initial).valid:
        raise AssertionError("reserve stress invalidated the initial configuration")
    return changed


def _audit_fixed_topology(seed: int, repetitions: int) -> tuple[dict, ...]:
    bundle = generate_air_combat_mission_network(100, seed=seed)
    rows = []
    for k in (4, 8, 10, 14, 18):
        disturbances = tuple(generate_adaptive_capacity_strike(
            bundle.network, k, tie_seed=seed + 20_000 + i)
            for i in range(repetitions))
        affected = [_post_damage(bundle.network, bundle.initial_assignments,
                                 disturbance)[0] for disturbance in disturbances]
        rows.append(dict(nodes=100, k=k, nominal_replicates=repetitions,
                         unique_attack_sets=len({d.failed_nodes for d in disturbances}),
                         mean_affected_tasks=fmean(affected),
                         min_affected_tasks=min(affected),
                         max_affected_tasks=max(affected)))
    return tuple(rows)


def _bootstrap_interval(values: Iterable[float], seed: int,
                        draws: int = 2000) -> tuple[float, float]:
    data = tuple(values)
    if not data:
        raise ValueError("empty statistical sample")
    if len(data) == 1:
        return data[0], data[0]
    rng = Random(seed)
    estimates = sorted(fmean(data[rng.randrange(len(data))]
                             for _ in data) for _ in range(draws))
    return estimates[int(.025 * draws)], estimates[min(draws - 1, int(.975 * draws))]


def _sign_p(wins: int, losses: int) -> float | None:
    n = wins + losses
    if not n:
        return None
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def _summaries(rows: Iterable[dict], seed: int) -> tuple[dict, ...]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["cohort"], row["network_n"], row["condition"],
               row["variant"], row["policy"], row["edge_quota"],
               row["reserve_cut"], row["intensity"])
        grouped[key].append(row)
    output = []
    for index, (key, group) in enumerate(sorted(grouped.items())):
        scores = [r["wp"] for r in group]
        low, high = _bootstrap_interval(scores, seed + index)
        output.append(dict(zip(("cohort", "network_n", "condition", "variant",
                                "policy", "edge_quota", "reserve_cut", "intensity"), key),
                           samples=len(group),
                           unique_topologies=len({r["topology_seed"] for r in group}),
                           unique_attack_sets=len({r["attack_fingerprint"] for r in group}),
                           affected_samples=sum(r["affected_tasks"] > 0 for r in group),
                           wp_mean=fmean(scores), wp_sd=stdev(scores) if len(scores) > 1 else 0.0,
                           wp_ci_low=low, wp_ci_high=high,
                           ws_mean=fmean(r["ws"] for r in group),
                           **{f"I{i}": fmean(r[f"I{i}"] for r in group) for i in range(1, 5)},
                           **{code: fmean(r[code] for r in group) for code in INDICATOR_CODES},
                           timely_mean=fmean(r["X21"] for r in group),
                           delta_r_mean=fmean(r["delta_r"] for r in group),
                           r_rec_mean=fmean(r["r_rec"] for r in group),
                           damage_q_mean=fmean(r["q_after_damage"] for r in group),
                           affected_tasks_mean=fmean(r["affected_tasks"] for r in group)))
    return tuple(output)


def _paired_effects(rows: Iterable[dict], seed: int) -> tuple[dict, ...]:
    indexed = {(r["cohort"], r["network_n"], r["condition"],
                r["topology_seed"], r["variant"], r["policy"]): r for r in rows}
    groups = sorted({(r["cohort"], r["network_n"], r["condition"])
                     for r in rows})
    comparisons = (
        ("构型 V12−G_base", "V12", "SpatialNearestReconfiguration",
         "G_base", "SpatialNearestReconfiguration"),
        ("策略 SN−FF", "G_base", "SpatialNearestReconfiguration",
         "G_base", "FirstFitReconfiguration"),
        ("协同 V12+SN−G_base+FF", "V12", "SpatialNearestReconfiguration",
         "G_base", "FirstFitReconfiguration"),
        ("联合−增联 V12−V2", "V12", "SpatialNearestReconfiguration",
         "V2", "SpatialNearestReconfiguration"),
    )
    out = []
    for cohort, n, condition in groups:
        seeds = sorted({r["topology_seed"] for r in rows
                        if (r["cohort"], r["network_n"], r["condition"]) ==
                        (cohort, n, condition)})
        for label, va, pa, vb, pb in comparisons:
            matched = [(indexed[(cohort, n, condition, s, va, pa)],
                        indexed[(cohort, n, condition, s, vb, pb)])
                       for s in seeds
                       if (cohort, n, condition, s, va, pa) in indexed
                       and (cohort, n, condition, s, vb, pb) in indexed]
            if not matched:
                continue
            for metric in ("wp", "delta_r", "X21"):
                differences = tuple(a[metric] - b[metric] for a, b in matched)
                low, high = _bootstrap_interval(differences, seed + len(out))
                wins = sum(value > 1e-12 for value in differences)
                losses = sum(value < -1e-12 for value in differences)
                out.append(dict(cohort=cohort, network_n=n, condition=condition,
                                comparison=label, metric=metric, samples=len(differences),
                                mean_difference=fmean(differences), ci_low=low,
                                ci_high=high, wins=wins, losses=losses,
                                ties=len(differences)-wins-losses,
                                sign_test_p=_sign_p(wins, losses)))
    return tuple(out)


def _evidence_for(scenario: Scenario, evaluated, budget: int,
                  seed: int, variant: str, condition: str) -> dict:
    disturbed = scenario.network.apply_disturbance(scenario.disturbance)
    nc = check_necessary_conditions(disturbed)
    search = (find_feasible_configuration(disturbed, scenario.initial_assignments,
                                          budget=budget) if nc.feasible_possible
              else FeasibilityResult(FeasibilityStatus.UNKNOWN, None, 0))
    witnesses = tuple(tuple(run.result.samples[-1].assignments)
                      for run in evaluated.runs)
    fused = fuse_feasibility_evidence(disturbed, search, witnesses,
                                      nc_result=nc)
    return dict(network_n=len(scenario.network.nodes), topology_seed=seed,
                variant=variant, condition=condition, search_budget=budget,
                search_status=search.status.value, search_examined=search.examined,
                nc_possible=nc.feasible_possible, nc_reason=nc.reason,
                fused_status=fused.status.value, sources="|".join(fused.sources),
                verified_witness="VERIFIED_WITNESS" in fused.sources)


def run_stage4_expansion(*, quick: bool = False, seed: int = 42,
                         feasibility_budget: int = 500) -> Stage4Result:
    """执行独立网络配对、500 节点复核和备用容量×连接×强度梯度。"""
    if feasibility_budget < 0:
        raise ValueError("feasibility_budget must be nonnegative")
    started = perf_counter()
    topology_seeds = tuple(seed + 1_000 + i for i in range(2 if quick else 20))
    scale_seeds = tuple(seed + 3_000 + i for i in range(1 if quick else 8))
    stress_seeds = tuple(seed + 5_000 + i for i in range(2 if quick else 8))
    audit = _audit_fixed_topology(seed, 20)
    ensemble: list[dict] = []
    scale: list[dict] = []
    stress: list[dict] = []
    evidence: list[dict] = []
    trajectories: list[dict] = []

    for n, seeds, names, target in (
        (100, topology_seeds, DESIGN_VARIANTS, ensemble),
        (500, scale_seeds, ("G_base", "V12"), scale),
    ):
        for topology_seed in seeds:
            variants = build_air_combat_design_variants(n, seed_net=topology_seed)
            verify_design_variants_equal_budget(variants)
            reference = variants["G_base"]
            rng = Random(topology_seed + 90_000)
            center = (rng.uniform(115.0, 155.0), rng.uniform(25.0, 175.0))
            strike = generate_adaptive_capacity_strike(
                reference.network, max(1, round(.10 * n)),
                tie_seed=topology_seed + 100_000)
            for condition in ("S1_area_r40", "S2_targeted_k10pct"):
                for name in names:
                    bundle = variants[name]
                    disturbance = (generate_fixed_radius_jamming(
                        bundle.network, center, 40.0).disturbance
                        if condition == "S1_area_r40" else strike)
                    scenario = _scenario(bundle.network, bundle.initial_assignments,
                                         disturbance,
                                         f"Stage4_{n}_{topology_seed}_{condition}_{name}")
                    measured = _record_batch(
                        scenario, cohort="independent_topology" if n == 100 else "scale_500",
                        topology_seed=topology_seed, variant=name,
                        condition=condition, edge_quota=5, reserve_cut=0.0,
                        intensity=40 if condition == "S1_area_r40" else round(.10*n),
                        rows=target, trajectories=trajectories,
                        preserve_trajectory=topology_seed == seeds[0]
                        and name == "G_base")
                    if n == 100 and name in ("G_base", "V12"):
                        evidence.append(_evidence_for(
                            scenario, measured, feasibility_budget,
                            topology_seed, name, condition))

    # 难度网格的打击集合对同一种子各边配额与储备档保持相同。
    for topology_seed in stress_seeds:
        reference = generate_air_combat_mission_network(100,
                                                         seed=topology_seed,
                                                         edges_per_node=5)
        strikes = {k: generate_adaptive_capacity_strike(
            reference.network, k, tie_seed=topology_seed + 110_000)
                   for k in (4, 10, 18)}
        for edge_quota in (3, 5, 7):
            bundle = generate_air_combat_mission_network(
                100, seed=topology_seed, edges_per_node=edge_quota)
            for reserve_cut in (0.0, .5, 1.0):
                network = _reserve_downgrade(
                    bundle.network, bundle.initial_assignments,
                    reserve_cut, topology_seed + 120_000)
                for k in (4, 10, 18):
                    scenario = _scenario(
                        network, bundle.initial_assignments, strikes[k],
                        f"Stage4_stress_{topology_seed}_{edge_quota}_{reserve_cut}_{k}")
                    _record_batch(scenario, cohort="difficulty_grid",
                                  topology_seed=topology_seed, variant="mission",
                                  condition=f"k{k}", edge_quota=edge_quota,
                                  reserve_cut=reserve_cut, intensity=k,
                                  rows=stress, trajectories=trajectories)

    all_rows = (*ensemble, *scale, *stress)
    summary = _summaries(all_rows, seed + 130_000)
    paired = _paired_effects((*ensemble, *scale), seed + 140_000)
    params = dict(network_seeds_100=topology_seeds,
                  network_seeds_500=scale_seeds,
                  stress_network_seeds=stress_seeds,
                  area_km=(200.0, 200.0), edge_quotas=(3, 5, 7),
                  reserve_cuts=(0.0, .5, 1.0), strikes=(4, 10, 18),
                  deadline_s=4.6, horizon_s=12.0,
                  bootstrap_draws=2000, feasibility_budget=feasibility_budget,
                  area_sampling="unconditional within x=[115,155], y=[25,175]",
                  fixed_seed_legacy_attack_repeats=20)
    return Stage4Result(quick, params, audit, tuple(ensemble), tuple(scale),
                        tuple(stress), tuple(evidence), summary, paired,
                        tuple(trajectories), perf_counter() - started)
