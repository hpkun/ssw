"""路径 A-3：同预算构型、独立诊断与冻结验证的轻量研究闭环。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random
from statistics import fmean
from types import MappingProxyType
from typing import Mapping

from .air_combat import (AirCombatNetworkBundle, generate_air_combat_mission_network,
                         generate_fixed_radius_jamming, verify_air_combat_invariants)
from .baselines import compare_intervals, compare_multidim_dominance
from .feasibility import (FeasibilityStatus, check_necessary_conditions,
                          find_feasible_configuration, fuse_feasibility_evidence)
from .indicators import (_capacity_redundancy, _local_resource_replacement_coverage,
                         _node_dispersion, _task_link_bypass_coverage,
                         _evaluate_multi_wave_with_prepared, _prepare_multi_wave_scenario,
                         compare_shared_denominator_realization,
                         evaluate_policies_with_evidence)
from .models import (Assignment, Disturbance, DisturbanceWave, Link, Network,
                     Resource, node_distance)
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, SpatialNearestReconfiguration)
from .scenarios import MultiWaveScenario, Scenario
from .simulation import TransitionDelayModel
from .validation import validate_configuration

DESIGN_VARIANTS = ("G_base", "V1", "V2", "V12", "V3")

CONCENTRATED_SLOTS = (
    (("D", 5), ("D", 3), ("S", 2), ("S", 1)),
    (("S", 3), ("D", 4), ("A", 3), ("D", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
    (("S", 1), ("D", 1), ("A", 1)),
    (("S", 2), ("S", 1), ("S", 1)),
    (("S", 1), ("S", 1)),
    (("D", 1), ("D", 1), ("D", 1)),
    (("D", 1), ("D", 1)),
    (("A", 3), ("A", 1), ("A", 1)),
    (("A", 1), ("A", 1), ("A", 1)),
)
DISPERSED_SLOTS = (
    (("D", 3), ("D", 2), ("S", 2), ("S", 1)),
    (("S", 2), ("D", 2), ("A", 2), ("D", 1)),
    (("S", 2), ("D", 2), ("A", 1)),
    (("S", 1), ("D", 2), ("A", 2)),
    (("S", 2), ("S", 1), ("S", 1)),
    (("S", 1), ("S", 1)),
    (("D", 2), ("D", 2), ("D", 1)),
    (("D", 2), ("D", 1)),
    (("A", 2), ("A", 1), ("A", 1)),
    (("A", 2), ("A", 1), ("A", 1)),
)
_RANGES = {"AEW_C2": {"S": 190.0},
           "MANNED_MULTI": {"S": 125.0, "A": 120.0},
           "UAV_SENSOR": {"S": 60.0}, "UAV_EDGE_C2": {},
           "UAV_STRIKE": {"A": 60.0}}


@dataclass(frozen=True)
class DesignStaticStats:
    num_nodes: int
    num_resources: int
    active_edges: int
    capacity_s: int
    capacity_d: int
    capacity_a: int
    a2: float
    a3: float
    a4: float
    a5: float | None
    cross_group_link_ratio: float
    max_node_capacity_share: float
    lead_slot_cap_ge2_share: float


def _static(bundle: AirCombatNetworkBundle) -> DesignStaticStats:
    net = bundle.network
    cap = Counter()
    by_node = Counter()
    big = lead_big = 0
    for resource in net.resources:
        cap[resource.function_type] += resource.capacity
        by_node[resource.node_id] += resource.capacity
        if resource.capacity >= 2:
            big += 1
            lead_big += (int(resource.node_id[1:]) - 1) % 10 in (0, 1, 8)
    return DesignStaticStats(
        len(net.nodes), len(net.resources), sum(link.enabled for link in net.links),
        cap["S"], cap["D"], cap["A"], _capacity_redundancy(net),
        _node_dispersion(net), _local_resource_replacement_coverage(net, bundle.initial_assignments),
        _task_link_bypass_coverage(net, bundle.initial_assignments),
        bundle.stats.cross_group_link_ratio, max(by_node.values()) / sum(by_node.values()),
        lead_big / big)


def _resource_signature(bundle: AirCombatNetworkBundle) -> tuple:
    resources = bundle.network.resources
    counts = Counter(r.function_type for r in resources)
    caps = Counter()
    role_sa = Counter()
    for resource in resources:
        caps[resource.function_type] += resource.capacity
        if resource.function_type in ("S", "A"):
            role_sa[bundle.node_roles[resource.node_id], resource.function_type] += resource.capacity
    return (len(resources), tuple(sorted(counts.items())), tuple(sorted(caps.items())),
            tuple(sorted(Counter((r.function_type, r.effective_range) for r in resources).items())),
            tuple(sorted(role_sa.items())))


def verify_design_variants_equal_budget(
    variants: Mapping[str, AirCombatNetworkBundle],
) -> Mapping[str, DesignStaticStats]:
    """检查资源、物理底盘、任务、边配额及五构型正交关系。"""
    if not set(DESIGN_VARIANTS) <= set(variants):
        raise ValueError("missing design variant")
    reference = variants["G_base"]
    signature = _resource_signature(reference)
    out: dict[str, DesignStaticStats] = {}
    for name in DESIGN_VARIANTS:
        bundle = variants[name]
        net = bundle.network
        for attr in ("nodes", "tasks"):
            if getattr(net, attr) != getattr(reference.network, attr):
                raise ValueError(f"{name}: {attr} differs")
        for attr in ("node_roles", "node_groups", "physical_neighbors", "physical_edge_count",
                     "mandatory_links", "role_specs", "comm_radius_scale", "edges_per_node"):
            if getattr(bundle, attr) != getattr(reference, attr):
                raise ValueError(f"{name}: {attr} differs")
        if _resource_signature(bundle) != signature:
            raise ValueError(f"{name}: resource budget differs")
        active = {(link.source, link.target) for link in net.links if link.enabled}
        physical = {(sid, tid) for sid, ids in bundle.physical_neighbors.items() for tid in ids}
        degree = Counter(sid for sid, _ in active)
        if (len(net.links) != len(active) or len(active) != len(net.nodes) * bundle.edges_per_node
                or any(degree[node.node_id] != bundle.edges_per_node for node in net.nodes)
                or not active <= physical or not set(bundle.mandatory_links) <= active):
            raise ValueError(f"{name}: active link budget or geometry differs")
        if not validate_configuration(net, bundle.initial_assignments).valid:
            raise ValueError(f"{name}: initial configuration invalid")
        out[name] = _static(bundle)
    g, v1, v2, v12, v3 = (variants[name] for name in DESIGN_VARIANTS)
    if not (v1.network.links == g.network.links
            and v2.network.resources == g.network.resources
            and v2.initial_assignments == g.initial_assignments
            and v12.network.resources == v1.network.resources
            and v12.network.links == v2.network.links
            and v3.network.resources == g.network.resources):
        raise ValueError("design factors are not orthogonal")
    return MappingProxyType(out)


def _resources_and_assignments(ref: AirCombatNetworkBundle, dispersed: bool):
    template = DISPERSED_SLOTS if dispersed else CONCENTRATED_SLOTS
    resources: list[Resource] = []
    slots: list[dict[str, list[str]]] = []
    for index, node in enumerate(ref.network.nodes):
        role = ref.node_roles[node.node_id]
        kinds: dict[str, list[str]] = {kind: [] for kind in ("S", "D", "A")}
        for kind, cap in template[index % 10]:
            rid = f"R{len(resources) + 1:05d}"
            resources.append(Resource(rid, node.node_id, kind, cap,
                                      effective_range=_RANGES[role].get(kind)))
            kinds[kind].append(rid)
        slots.append(kinds)
    assignments = []
    for group in range(len(ref.network.nodes) // 10):
        base = group * 10
        assignments.append(Assignment(ref.network.tasks[group * 2].task_id,
                                      slots[base]["S"][0], slots[base + 1]["D"][0],
                                      slots[base + 8]["A"][0]))
        assignments.append(Assignment(ref.network.tasks[group * 2 + 1].task_id,
                                      slots[base + 4]["S"][1], slots[base + 6]["D"][0],
                                      slots[base + 9]["A"][-1]))
    return tuple(resources), tuple(assignments), slots


def _links(ref: AirCombatNetworkBundle, slots: list[dict[str, list[str]]], mode: str):
    by_id = {node.node_id: node for node in ref.network.nodes}
    functions = {node.node_id: {kind for kind, ids in slots[index].items() if ids}
                 for index, node in enumerate(ref.network.nodes)}
    groups = ref.node_groups
    links = []
    for source in ref.network.nodes:
        sid = source.node_id
        chosen = {tid for src, tid in ref.mandatory_links if src == sid}
        if len(chosen) > ref.edges_per_node:
            raise ValueError("mandatory edges exceed budget")
        def comp(tid: str) -> bool:
            left, right = functions[sid], functions[tid]
            return ("S" in left and "D" in right) or ("D" in left and "A" in right)
        def dist(tid: str) -> float:
            return node_distance(source, by_id[tid])
        physical = ref.physical_neighbors[sid]
        if mode == "chimney":
            first = sorted((tid for tid in physical if tid not in chosen and not comp(tid)),
                           key=lambda tid: (groups[sid] != groups[tid], dist(tid), tid))
            chosen.update(first[:max(0, ref.edges_per_node - len(chosen))])
            rest = sorted((tid for tid in physical if tid not in chosen),
                          key=lambda tid: (groups[sid] != groups[tid], dist(tid), tid))
        else:
            want_comp = mode == "bridge"
            first = sorted((tid for tid in physical if tid not in chosen
                            and groups[sid] != groups[tid] and comp(tid) == want_comp),
                           key=lambda tid: (dist(tid), tid))
            chosen.update(first[:min(2 if want_comp else 3,
                                     ref.edges_per_node - len(chosen))])
            rest = sorted((tid for tid in physical if tid not in chosen),
                          key=lambda tid: ((not comp(tid)) if want_comp else comp(tid),
                                           dist(tid), tid))
        chosen.update(rest[:ref.edges_per_node - len(chosen)])
        if len(chosen) != ref.edges_per_node:
            raise ValueError("insufficient physical neighbors")
        links.extend(Link(sid, tid) for tid in sorted(chosen))
    return tuple(links)


def build_air_combat_design_variants(
    num_nodes: int = 100, *, seed_net: int = 42, edges_per_node: int = 5,
) -> Mapping[str, AirCombatNetworkBundle]:
    ref = generate_air_combat_mission_network(
        num_nodes, seed=seed_net, edges_per_node=edges_per_node)
    variants: dict[str, AirCombatNetworkBundle] = {}
    for name in DESIGN_VARIANTS:
        dispersed = name in ("V1", "V12")
        mode = "bridge" if name in ("V2", "V12") else "negative" if name == "V3" else "chimney"
        resources, assignments, slots = _resources_and_assignments(ref, dispersed)
        links = _links(ref, slots, mode)
        bundle = AirCombatNetworkBundle(
            Network(ref.network.nodes, resources, links, ref.network.tasks), assignments,
            ref.node_roles, ref.node_groups, ref.role_specs, ref.comm_radius_scale,
            ref.edges_per_node, ref.physical_neighbors, ref.physical_edge_count,
            ref.mandatory_links)
        try:
            verify_air_combat_invariants(bundle)
        except ValueError as exc:
            # A-2a 校验器将分散模板的 cap>=2 个数写死；集中模板精确总预算相同，
            # 但个数不同。仅允许这一项冲突，余下检查在同预算校验中显式完成。
            if dispersed or str(exc) != "functional capacity template mismatch":
                raise
            if any(resource.function_type not in bundle.role_specs[
                    bundle.node_roles[resource.node_id]].allowed_functions
                   for resource in bundle.network.resources):
                raise ValueError("resource violates role") from exc
        variants[name] = bundle
    verify_design_variants_equal_budget(variants)
    return MappingProxyType(variants)


def _adaptive_rank(network: Network, tie_seed: int,
                   excluded: frozenset[str] = frozenset()) -> tuple[str, ...]:
    node_ids = [node.node_id for node in network.nodes if node.node_id not in excluded]
    shuffled = list(node_ids)
    Random(tie_seed).shuffle(shuffled)
    rank = {nid: index for index, nid in enumerate(shuffled)}
    total = Counter()
    maximum = Counter()
    for resource in network.resources:
        total[resource.node_id] += resource.capacity
        maximum[resource.node_id] = max(maximum[resource.node_id], resource.capacity)
    return tuple(sorted(node_ids, key=lambda nid: (-total[nid], -maximum[nid], rank[nid])))


def generate_adaptive_capacity_strike(
    network: Network, num_failed: int, *, tie_seed: int,
) -> Disturbance:
    if type(num_failed) is not int or not 0 < num_failed <= len(network.nodes):
        raise ValueError("num_failed must be between 1 and node count")
    if type(tie_seed) is not int:
        raise ValueError("tie_seed must be an integer")
    return Disturbance(failed_nodes=tuple(sorted(_adaptive_rank(network, tie_seed)[:num_failed])))


@dataclass(frozen=True)
class DiagnosticSubset:
    label: str
    samples: int
    nc_infeasible_count: int
    p_pot_low: float
    p_pot_upper: float
    p_unk: float
    spatial_p_act: float
    spatial_p_late: float
    spatial_r_rec: float
    spatial_post_max_utilization: float | None
    spatial_churn: float | None


@dataclass(frozen=True)
class BaselineDiagnosis:
    static: DesignStaticStats
    adaptive: DiagnosticSubset
    jamming: DiagnosticSubset
    capacity_concentration_bottleneck: bool
    link_bypass_bottleneck: bool
    disturbance_fingerprints: frozenset[tuple]
    used_seeds: frozenset[int]


def _fingerprint(disturbance: Disturbance) -> tuple:
    return (disturbance.failed_nodes, disturbance.failed_resources, disturbance.failed_links)


def _delay_model(num_nodes: int) -> TransitionDelayModel:
    """按编组规模归一化变更槽位耗时，空间位移系数保持不变。"""
    return TransitionDelayModel(1.0, 0.05 * (100.0 / num_nodes), 0.025)


def _policies_for_scale(num_nodes: int):
    slot_coeff = 0.05 * (100.0 / num_nodes)
    return (NoReconfiguration(), FirstFitReconfiguration(),
            PrioritySwapReconfiguration(),
            SpatialNearestReconfiguration(per_changed_slot=slot_coeff,
                                          per_distance_unit=0.025,
                                          max_candidate_checks=2000))


def _single_scenario(bundle: AirCombatNetworkBundle, disturbance: Disturbance,
                     name: str, deadline: float,
                     delay_model: TransitionDelayModel | None = None) -> Scenario:
    return Scenario(bundle.network, bundle.initial_assignments,
                    disturbance=disturbance, horizon=12.0, max_reconfig_time=deadline,
                    transition_delay_model=(delay_model or
                                            TransitionDelayModel(1.0, 0.05, 0.025)),
                    name=name)


def _diagnose_subset(label: str, scenarios: tuple[Scenario, ...],
                     budget: int) -> DiagnosticSubset:
    if not scenarios:
        raise ValueError(f"{label}: no affected diagnostic samples")
    evaluated = evaluate_policies_with_evidence(
        scenarios, (NoReconfiguration(), FirstFitReconfiguration(),
                    SpatialNearestReconfiguration()), feasibility_budget=budget)
    spatial = evaluated.reports[-1].base_report
    return DiagnosticSubset(
        label, len(scenarios),
        sum(not result.feasible_possible for result in evaluated.shared.necessary_conditions),
        evaluated.shared.p_pot_low, evaluated.shared.p_pot_upper,
        evaluated.shared.p_unk, spatial.p_act, spatial.overtime_recovery_rate,
        spatial.mean_r_rec, spatial.mean_post_max_utilization,
        spatial.mean_binding_churn)


def diagnose_baseline_bottlenecks(
    base_bundle: AirCombatNetworkBundle, *, seed_diag: int = 1042,
    feasibility_budget: int = 2000,
) -> BaselineDiagnosis:
    """只看基线与诊断种子；验证变体及验证种子不进入此接口。"""
    if type(seed_diag) is not int or type(feasibility_budget) is not int or feasibility_budget < 0:
        raise ValueError("invalid diagnostic seed or budget")
    net = base_bundle.network
    count = max(2, round(0.12 * len(net.nodes)))
    adaptive_dist = tuple(generate_adaptive_capacity_strike(
        net, count, tie_seed=seed_diag + i) for i in range(3))
    centers = tuple((Random(seed_diag + 100 + i).uniform(115.0, 155.0),
                     Random(seed_diag + 200 + i).uniform(25.0, 175.0)) for i in range(3))
    jam_dist = tuple(generate_fixed_radius_jamming(net, center, 40.0).disturbance
                     for center in centers)
    def affected(disturbance: Disturbance) -> bool:
        return not validate_configuration(
            net.apply_disturbance(disturbance), base_bundle.initial_assignments).valid
    adaptive = _diagnose_subset(
        "adaptive", tuple(_single_scenario(base_bundle, dist, f"D_A_{i}", 4.0)
                          for i, dist in enumerate(adaptive_dist) if affected(dist)),
        feasibility_budget)
    jam = _diagnose_subset(
        "jamming", tuple(_single_scenario(base_bundle, dist, f"D_J_{i}", 4.0)
                         for i, dist in enumerate(jam_dist) if affected(dist)),
        feasibility_budget)
    static = _static(base_bundle)
    return BaselineDiagnosis(
        static, adaptive, jam,
        static.lead_slot_cap_ge2_share >= 0.75 or adaptive.nc_infeasible_count > 0,
        (static.a5 is not None and static.a5 <= 0.60) or jam.spatial_p_late > 0,
        frozenset(_fingerprint(dist) for dist in adaptive_dist + jam_dist),
        frozenset({seed_diag + i for i in range(3)}
                  | {seed_diag + 100 + i for i in range(3)}
                  | {seed_diag + 200 + i for i in range(3)}))


@dataclass(frozen=True)
class ConditionSummary:
    condition: str
    num_nodes: int
    variant: str
    policy: str
    n: int
    p_pot_low: float
    p_pot_upper: float
    p_unk: float
    p_act: float
    p_eff: float
    mean_r_rec: float
    mean_delta_r: float
    mean_affected_recovery: float | None
    mean_churn: float | None
    mean_keep: float | None
    mean_final_q: float
    mean_min_q: float | None
    mean_policy_compute_ms: float | None
    b4_low: float | None
    b4_upper: float | None
    scenario_churn: tuple[float | None, ...]
    scenario_keep: tuple[float | None, ...]
    scenario_r_rec: tuple[float, ...]
    scenario_success: tuple[bool, ...]
    scenario_eff: tuple[bool, ...]


@dataclass(frozen=True)
class RuntimeGain:
    condition: str
    variant: str
    policy: str
    delta_r: float
    mean_affected_recovery: float | None
    delta_p_act: float
    delta_p_eff: float
    vs_first_fit_b4: str | None


@dataclass(frozen=True)
class SystemGain:
    condition: str
    variant: str
    policy: str
    potential_relation: str
    delta_p_pot_low: float
    delta_sys_p_act: float
    delta_sys_r_rec: float
    delta_sys_final_q: float | None
    delta_sys_min_q: float | None
    delta_sys_churn: float | None
    four_dim_dominance: str | None
    two_dim_dominance: str | None


@dataclass(frozen=True)
class DesignValidationResult:
    variants_100: Mapping[str, AirCombatNetworkBundle]
    variants_500: Mapping[str, AirCombatNetworkBundle]
    static_100: Mapping[str, DesignStaticStats]
    static_500: Mapping[str, DesignStaticStats]
    diagnosis: BaselineDiagnosis
    condition_summaries: tuple[ConditionSummary, ...]
    runtime_gains: tuple[RuntimeGain, ...]
    system_gains: tuple[SystemGain, ...]
    validation_fingerprints: frozenset[tuple]
    validation_seeds: frozenset[int]
    paired_jamming_accepted: int
    paired_jamming_attempts: int


def _mean_defined(values: tuple[float | None, ...]) -> float | None:
    defined = [value for value in values if value is not None]
    return fmean(defined) if defined else None


def _single_summaries(
    condition: str, variant: str, evaluated,
    num_nodes: int,
) -> tuple[ConditionSummary, ...]:
    rows = []
    for item in evaluated.reports:
        report = item.base_report
        entries = report.scenarios
        rows.append(ConditionSummary(
            condition, num_nodes, variant, item.policy_name, len(entries),
            item.p_pot_low, item.p_pot_upper, item.p_unk, report.p_act,
            report.p_eff, report.mean_r_rec, report.mean_delta_r,
            report.mean_affected_recovery, report.mean_binding_churn,
            report.mean_healthy_preservation, report.mean_final_quality, None,
            report.mean_policy_compute_ms, item.realization_rate_low,
            item.realization_rate_upper,
            tuple(entry.binding_churn for entry in entries),
            tuple(entry.healthy_preservation for entry in entries),
            tuple(entry.r_rec for entry in entries),
            tuple(entry.actual_success for entry in entries),
            tuple(entry.effective_recovery for entry in entries)))
    return tuple(rows)


def _multi_cost(metric, final_network: Network) -> tuple[float | None, float | None]:
    initial = {item.task_id: item for item in metric.reconfig_result.initial_assignments}
    final = {item.task_id: item for item in metric.reconfig_result.final_assignments}
    if not any(sample.kind.value == "ACTIVATION" for sample in metric.reconfig_result.samples):
        return None, None
    churn = sum(3 if tid not in final else
                sum(x != y for x, y in zip(initial[tid].resource_ids,
                                           final[tid].resource_ids))
                for tid in initial) / (3 * len(initial))
    healthy = tuple(tid for tid, valid in validate_configuration(
        final_network, metric.reconfig_result.initial_assignments).task_valid.items() if valid)
    keep = (sum(initial[tid] == final.get(tid) for tid in healthy) / len(healthy)
            if healthy else None)
    return churn, keep


def _multi_summaries(condition: str, variant: str,
                     batches: tuple[tuple, ...], evidence: tuple,
                     snapshots: tuple[Network, ...]) -> tuple[ConditionSummary, ...]:
    n = len(batches)
    f = sum(item.status == FeasibilityStatus.FEASIBLE for item in evidence)
    u = sum(item.status == FeasibilityStatus.UNKNOWN for item in evidence)
    rows = []
    policy_names = ("NoReconfiguration", "FirstFitReconfiguration",
                    "PrioritySwapReconfiguration", "SpatialNearestReconfiguration")
    for policy_index, name in enumerate(policy_names):
        metrics = tuple(batch[policy_index] for batch in batches)
        success = tuple(metric.final_quality == 1.0
                        and metric.waves[-1].wave_full_recovery is True for metric in metrics)
        effective = tuple(metric.final_quality > metric.baseline_result.samples[-1].q
                          for metric in metrics)
        costs = tuple(_multi_cost(metric, snapshot) for metric, snapshot in zip(metrics, snapshots))
        churn = tuple(item[0] for item in costs)
        keep = tuple(item[1] for item in costs)
        wave_recovery = _mean_defined(tuple(metric.mean_wave_recovery for metric in metrics))
        cpu = _mean_defined(tuple(metric.mean_wave_compute_ms for metric in metrics))
        successes = sum(success)
        rows.append(ConditionSummary(
            condition, len(metrics[0].reconfig_result.network.nodes), variant, name, n,
            f / n, (f + u) / n, u / n, successes / n, sum(effective) / n,
            fmean(metric.r_rec for metric in metrics),
            fmean(metric.delta_r for metric in metrics), wave_recovery,
            _mean_defined(churn), _mean_defined(keep),
            fmean(metric.final_quality for metric in metrics),
            fmean(metric.min_quality for metric in metrics), cpu,
            successes / (f + u) if f else None,
            successes / f if f else None,
            churn, keep, tuple(metric.r_rec for metric in metrics), success, effective))
    return tuple(rows)


def _dominance(a: ConditionSummary, b: ConditionSummary,
               four_dim: bool) -> str:
    all_indices = frozenset(range(a.n))
    values_a = {"p_act": a.p_act, "r_rec": a.mean_r_rec}
    values_b = {"p_act": b.p_act, "r_rec": b.mean_r_rec}
    directions = {"p_act": "higher", "r_rec": "higher"}
    indices_a = {key: all_indices for key in directions}
    indices_b = {key: all_indices for key in directions}
    if four_dim:
        values_a.update(churn=a.mean_churn, keep=a.mean_keep)
        values_b.update(churn=b.mean_churn, keep=b.mean_keep)
        directions.update(churn="lower", keep="higher")
        indices_a["churn"] = frozenset(i for i, value in enumerate(a.scenario_churn)
                                         if value is not None)
        indices_b["churn"] = frozenset(i for i, value in enumerate(b.scenario_churn)
                                         if value is not None)
        indices_a["keep"] = frozenset(i for i, value in enumerate(a.scenario_keep)
                                        if value is not None)
        indices_b["keep"] = frozenset(i for i, value in enumerate(b.scenario_keep)
                                        if value is not None)
    return compare_multidim_dominance(
        values_a, values_b, directions,
        sample_counts_a={key: len(value) for key, value in indices_a.items()},
        sample_counts_b={key: len(value) for key, value in indices_b.items()},
        sample_indices_a=indices_a, sample_indices_b=indices_b,
        require_equal_counts=True).relation


def _gain_rows(rows: tuple[ConditionSummary, ...], single_evaluations: Mapping[tuple, object]
               ) -> tuple[tuple[RuntimeGain, ...], tuple[SystemGain, ...]]:
    by_key = {(row.condition, row.variant, row.policy): row for row in rows}
    conditions = tuple(dict.fromkeys(row.condition for row in rows))
    policies = ("FirstFitReconfiguration", "PrioritySwapReconfiguration",
                "SpatialNearestReconfiguration")
    runtime = []
    system = []
    for condition in conditions:
        for variant in DESIGN_VARIANTS:
            no = by_key[condition, variant, "NoReconfiguration"]
            for policy in policies:
                current = by_key[condition, variant, policy]
                comparison = None
                if (condition, variant) in single_evaluations:
                    evaluated = single_evaluations[condition, variant]
                    by_name = {item.policy_name: item for item in evaluated.reports}
                    comparison = compare_shared_denominator_realization(
                        by_name[policy], by_name["FirstFitReconfiguration"])
                runtime.append(RuntimeGain(
                    condition, variant, policy, current.mean_r_rec - no.mean_r_rec,
                    current.mean_affected_recovery, current.p_act - no.p_act,
                    current.p_eff - no.p_eff, comparison))
                if variant == "G_base":
                    continue
                base = by_key[condition, "G_base", policy]
                is_single = (condition, variant) in single_evaluations
                system.append(SystemGain(
                    condition, variant, policy,
                    compare_intervals(current.p_pot_low, current.p_pot_upper,
                                      base.p_pot_low, base.p_pot_upper),
                    current.p_pot_low - base.p_pot_low,
                    current.p_act - base.p_act,
                    current.mean_r_rec - base.mean_r_rec,
                    (current.mean_final_q - base.mean_final_q) if not is_single else None,
                    (current.mean_min_q - base.mean_min_q)
                    if not is_single and current.mean_min_q is not None
                    and base.mean_min_q is not None else None,
                    (current.mean_churn - base.mean_churn)
                    if current.mean_churn is not None and base.mean_churn is not None else None,
                    _dominance(current, base, True) if is_single else None,
                    _dominance(current, base, False) if is_single else None))
    return tuple(runtime), tuple(system)


def _affected(bundle: AirCombatNetworkBundle, disturbance: Disturbance) -> bool:
    return not validate_configuration(
        bundle.network.apply_disturbance(disturbance), bundle.initial_assignments).valid


def run_design_optimization_validation(
    *, seed_net: int = 42, seed_diag: int = 1042, seed_val: int = 2042,
    replicates: int = 8, multi_wave_replicates: int = 8,
    scale_500_replicates: int = 5, feasibility_budget: int = 2000,
    scale_500_budget: int = 500,
) -> DesignValidationResult:
    """在诊断集之外冻结扰动，五构型配对运行四策略并汇总两类提升。"""
    for name, value in (("seed_net", seed_net), ("seed_diag", seed_diag),
                        ("seed_val", seed_val)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
    if seed_diag == seed_val:
        raise ValueError("diagnostic and validation seeds must differ")
    for name, value in (("replicates", replicates),
                        ("multi_wave_replicates", multi_wave_replicates),
                        ("scale_500_replicates", scale_500_replicates)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be positive")
    for name, value in (("feasibility_budget", feasibility_budget),
                        ("scale_500_budget", scale_500_budget)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be nonnegative")
    variants100 = build_air_combat_design_variants(100, seed_net=seed_net)
    variants500 = build_air_combat_design_variants(500, seed_net=seed_net)
    static100 = verify_design_variants_equal_budget(variants100)
    static500 = verify_design_variants_equal_budget(variants500)
    diagnosis = diagnose_baseline_bottlenecks(
        variants100["G_base"], seed_diag=seed_diag,
        feasibility_budget=feasibility_budget)
    used_seeds: set[int] = set()
    fingerprints: set[tuple] = set()
    def mark(seed: int, disturbance: Disturbance) -> None:
        if seed in diagnosis.used_seeds:
            raise ValueError("diagnostic and validation sub-seeds overlap")
        used_seeds.add(seed)
        fingerprints.add(_fingerprint(disturbance))
    policies100 = _policies_for_scale(100)
    policies500 = _policies_for_scale(500)
    all_rows: list[ConditionSummary] = []
    single_evaluations: dict[tuple, object] = {}

    for condition, variants, count, failed, deadline, budget, offset in (
        ("V_A1_adaptive_strike_k10", variants100, replicates, 10, 4.6,
         feasibility_budget, 10_000),
        ("V_A2_adaptive_strike_k14", variants100, replicates, 14, 5.2,
         feasibility_budget, 40_000),
        ("V_D_scale_500_adaptive_k65", variants500, scale_500_replicates, 65,
         5.2, scale_500_budget, 60_000),
    ):
        for name, bundle in variants.items():
            num_nodes = len(bundle.network.nodes)
            policies = policies500 if num_nodes == 500 else policies100
            scenarios = []
            for i in range(count):
                seed = seed_val + offset + i
                disturbance = generate_adaptive_capacity_strike(
                    bundle.network, failed, tie_seed=seed)
                mark(seed, disturbance)
                scenarios.append(_single_scenario(bundle, disturbance,
                                                  f"{condition}_{i}", deadline,
                                                  _delay_model(num_nodes)))
            evaluated = evaluate_policies_with_evidence(
                tuple(scenarios), policies, feasibility_budget=budget)
            single_evaluations[condition, name] = evaluated
            all_rows.extend(_single_summaries(condition, name, evaluated,
                                              len(bundle.network.nodes)))

    # 电磁压制按圆心整批接纳；同一个样本索引对五构型共享几何位置。
    jam_groups: list[tuple[Disturbance, ...]] = []
    attempts = 0
    while len(jam_groups) < replicates:
        if attempts >= 10_000:
            raise RuntimeError("could not collect paired affected jamming samples")
        x_seed, y_seed = seed_val + 20_000 + attempts, seed_val + 30_000 + attempts
        if x_seed in diagnosis.used_seeds or y_seed in diagnosis.used_seeds:
            raise ValueError("diagnostic and validation sub-seeds overlap")
        center = (Random(x_seed).uniform(115.0, 155.0),
                  Random(y_seed).uniform(25.0, 175.0))
        disturbances = tuple(generate_fixed_radius_jamming(
            variants100[name].network, center, 40.0).disturbance
            for name in DESIGN_VARIANTS)
        attempts += 1
        if all(_affected(variants100[name], dist)
               for name, dist in zip(DESIGN_VARIANTS, disturbances)):
            jam_groups.append(disturbances)
            for dist in disturbances:
                mark(x_seed, dist)
                mark(y_seed, dist)
    condition = "V_B_paired_ew_jamming"
    for index, name in enumerate(DESIGN_VARIANTS):
        bundle = variants100[name]
        scenarios = tuple(_single_scenario(bundle, group[index],
                                           f"{condition}_{i}", 3.8,
                                           _delay_model(100))
                          for i, group in enumerate(jam_groups))
        evaluated = evaluate_policies_with_evidence(
            scenarios, policies100, feasibility_budget=feasibility_budget)
        single_evaluations[condition, name] = evaluated
        all_rows.extend(_single_summaries(condition, name, evaluated, 100))

    condition = "V_C_multi_wave"
    multi_inputs: dict[str, list[MultiWaveScenario]] = {name: [] for name in DESIGN_VARIANTS}
    for i in range(multi_wave_replicates):
        attempt = 0
        while True:
            x_seed = seed_val + 70_000 + 1000 * i + attempt
            y_seed = seed_val + 80_000 + 1000 * i + attempt
            if x_seed in diagnosis.used_seeds or y_seed in diagnosis.used_seeds:
                raise ValueError("diagnostic and validation sub-seeds overlap")
            center = (Random(x_seed).uniform(115.0, 155.0),
                      Random(y_seed).uniform(25.0, 175.0))
            first = tuple(generate_fixed_radius_jamming(
                variants100[name].network, center, 35.0).disturbance
                for name in DESIGN_VARIANTS)
            if all(_affected(variants100[name], dist)
                   for name, dist in zip(DESIGN_VARIANTS, first)):
                break
            attempt += 1
            if attempt >= 10_000:
                raise RuntimeError("could not collect paired multi-wave jamming samples")
        random_seed = seed_val + 90_000 + i
        adaptive_seed = seed_val + 100_000 + i
        node_ids = tuple(node.node_id for node in variants100["G_base"].network.nodes)
        shared_third = tuple(sorted(Random(random_seed).sample(node_ids, 6)))
        for index, name in enumerate(DESIGN_VARIANTS):
            bundle = variants100[name]
            second = Disturbance(failed_nodes=tuple(sorted(_adaptive_rank(
                bundle.network, adaptive_seed, frozenset(shared_third))[:8])))
            third = Disturbance(failed_nodes=shared_third)
            waves = (DisturbanceWave(0.0, first[index]),
                     DisturbanceWave(2.5, second), DisturbanceWave(5.5, third))
            multi_inputs[name].append(MultiWaveScenario(
                bundle.network, bundle.initial_assignments, waves, horizon=12.0,
                max_reconfig_time=5.0,
                transition_delay_model=_delay_model(100),
                name=f"{condition}_{i}"))
            for seed, disturbance in ((x_seed, first[index]), (y_seed, first[index]),
                                      (adaptive_seed, second), (random_seed, third)):
                mark(seed, disturbance)
            fingerprints.add(tuple(_fingerprint(wave.disturbance) for wave in waves))
    for name, scenarios in multi_inputs.items():
        batches = []
        evidence = []
        snapshots = []
        for scenario in scenarios:
            prepared = _prepare_multi_wave_scenario(scenario, feasibility_budget=0)
            metrics = tuple(_evaluate_multi_wave_with_prepared(scenario, policy, prepared)
                            for policy in policies100)
            final_network = prepared.baseline.post_wave_networks[-1]
            nc = check_necessary_conditions(final_network)
            search = find_feasible_configuration(
                final_network, scenario.initial_assignments, feasibility_budget)
            fused = fuse_feasibility_evidence(
                final_network, search,
                (metric.reconfig_result.final_assignments for metric in metrics),
                nc_result=nc)
            batches.append(metrics)
            evidence.append(fused)
            snapshots.append(final_network)
        all_rows.extend(_multi_summaries(
            condition, name, tuple(batches), tuple(evidence), tuple(snapshots)))
    if diagnosis.disturbance_fingerprints & fingerprints:
        raise AssertionError("diagnostic and validation disturbances overlap")
    rows = tuple(all_rows)
    runtime, system = _gain_rows(rows, single_evaluations)
    return DesignValidationResult(
        variants100, variants500, static100, static500, diagnosis, rows,
        runtime, system, frozenset(fingerprints), frozenset(used_seeds),
        len(jam_groups), attempts)
