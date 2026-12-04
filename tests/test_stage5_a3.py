"""A-3 同预算正交设计、独立诊断与冻结配对验证。"""

from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from ssw.design_loop import (DESIGN_VARIANTS, build_air_combat_design_variants,
                             diagnose_baseline_bottlenecks,
                             generate_adaptive_capacity_strike,
                             run_design_optimization_validation,
                             verify_design_variants_equal_budget)
from ssw.feasibility import FeasibilityStatus, check_necessary_conditions
from ssw.indicators import evaluate_policies_with_evidence
from ssw.models import Network
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration,
                          SpatialNearestReconfiguration)
from ssw.scenarios import Scenario
from ssw.simulation import TransitionDelayModel
from ssw.validation import validate_configuration


@pytest.mark.parametrize("num_nodes", (100, 500))
def test_equal_budget_orthogonal_factors_and_static_controls(num_nodes):
    variants = build_air_combat_design_variants(num_nodes, seed_net=42)
    stats = verify_design_variants_equal_budget(variants)
    assert tuple(variants) == DESIGN_VARIANTS
    g, v1, v2, v12, v3 = (variants[name] for name in DESIGN_VARIANTS)
    assert v1.network.links == g.network.links
    assert v2.network.resources == g.network.resources
    assert v2.initial_assignments == g.initial_assignments
    assert v12.network.resources == v1.network.resources
    assert v12.network.links == v2.network.links
    assert v3.network.resources == g.network.resources
    signatures = [Counter((r.function_type, r.effective_range)
                          for r in bundle.network.resources)
                  for bundle in variants.values()]
    assert all(signature == signatures[0] for signature in signatures)
    assert all(stats[name].a5 == 0.5 for name in ("G_base", "V1", "V3"))
    assert all(stats[name].a5 > 0.95 for name in ("V2", "V12"))
    assert stats["V3"].cross_group_link_ratio > stats["V2"].cross_group_link_ratio
    assert stats["G_base"].num_resources == 3 * num_nodes
    assert stats["G_base"].active_edges == 5 * num_nodes
    with pytest.raises(TypeError):
        stats["G_base"] = stats["V1"]


def test_equal_budget_rejects_resource_link_and_task_tampering():
    variants = build_air_combat_design_variants()
    target = variants["V1"]
    resource = target.network.resources[0]
    edits = (
        Network(target.network.nodes,
                (replace(resource, capacity=resource.capacity + 1),
                 *target.network.resources[1:]), target.network.links, target.network.tasks),
        Network(target.network.nodes, target.network.resources,
                target.network.links[:-1], target.network.tasks),
        Network(target.network.nodes, target.network.resources,
                target.network.links, target.network.tasks[:-1]),
    )
    for edited in edits:
        changed = dict(variants)
        changed["V1"] = replace(target, network=edited)
        with pytest.raises((ValueError, AssertionError)):
            verify_design_variants_equal_budget(changed)


@pytest.mark.parametrize("num_nodes,k", ((100, 14), (500, 65)))
def test_adaptive_strike_uses_each_design_capacity_and_nc2_divides_factors(num_nodes, k):
    variants = build_air_combat_design_variants(num_nodes)
    for name in ("G_base", "V1"):
        network = variants[name].network
        cap = Counter()
        maximum = Counter()
        for resource in network.resources:
            cap[resource.node_id] += resource.capacity
            maximum[resource.node_id] = max(maximum[resource.node_id], resource.capacity)
        shuffled = [node.node_id for node in network.nodes]
        Random(2042).shuffle(shuffled)
        rank = {nid: index for index, nid in enumerate(shuffled)}
        expected = tuple(sorted(sorted(shuffled,
                                       key=lambda nid: (-cap[nid], -maximum[nid], rank[nid]))[:k]))
        assert generate_adaptive_capacity_strike(
            network, k, tie_seed=2042).failed_nodes == expected
    for name, bundle in variants.items():
        disturbed = bundle.network.apply_disturbance(
            generate_adaptive_capacity_strike(bundle.network, k, tie_seed=2042))
        nc = check_necessary_conditions(disturbed)
        assert nc.feasible_possible is (name in ("V1", "V12"))


def test_diagnosis_and_seed_isolation():
    base = build_air_combat_design_variants()["G_base"]
    diagnosis = diagnose_baseline_bottlenecks(base, feasibility_budget=50)
    assert diagnosis.capacity_concentration_bottleneck
    assert diagnosis.link_bypass_bottleneck
    assert diagnosis.static.a5 == 0.5
    with pytest.raises(ValueError, match="seeds must differ"):
        run_design_optimization_validation(seed_diag=2042, seed_val=2042,
                                           replicates=1, multi_wave_replicates=1,
                                           scale_500_replicates=1)


@pytest.mark.parametrize("num_nodes,k", ((100, 14), (500, 65)))
def test_dispersed_capacity_has_verified_witness_with_zero_search_budget(num_nodes, k):
    variants = build_air_combat_design_variants(num_nodes)
    for name in ("V1", "V12"):
        bundle = variants[name]
        scenario = Scenario(
            bundle.network, bundle.initial_assignments,
            disturbance=generate_adaptive_capacity_strike(
                bundle.network, k, tie_seed=2042), horizon=12.0,
            max_reconfig_time=4.0,
            transition_delay_model=TransitionDelayModel(1.0, 0.05, 0.025))
        result = evaluate_policies_with_evidence(
            (scenario,), (NoReconfiguration(), FirstFitReconfiguration(),
                          PrioritySwapReconfiguration(),
                          SpatialNearestReconfiguration()),
            feasibility_budget=0)
        assert result.shared.raw_search[0].status == FeasibilityStatus.UNKNOWN
        assert result.shared.evidence[0].status == FeasibilityStatus.FEASIBLE
        assert "VERIFIED_WITNESS" in result.shared.evidence[0].sources


def test_frozen_validation_potential_and_positive_negative_controls():
    result = run_design_optimization_validation(
        replicates=2, multi_wave_replicates=2, scale_500_replicates=2,
        feasibility_budget=2000, scale_500_budget=500)
    assert not result.diagnosis.disturbance_fingerprints & result.validation_fingerprints
    assert not result.diagnosis.used_seeds & result.validation_seeds
    assert result.paired_jamming_accepted == 2
    rows = {(row.condition, row.variant, row.policy): row
            for row in result.condition_summaries}
    for condition in ("V_A2_adaptive_strike_k14", "V_D_scale_500_adaptive_k65"):
        for name in ("G_base", "V2", "V3"):
            row = rows[condition, name, "SpatialNearestReconfiguration"]
            assert (row.p_pot_low, row.p_pot_upper, row.p_unk) == (0.0, 0.0, 0.0)
        for name in ("V1", "V12"):
            row = rows[condition, name, "SpatialNearestReconfiguration"]
            assert (row.p_pot_low, row.p_pot_upper, row.p_unk) == (1.0, 1.0, 0.0)
    gains = {(row.condition, row.variant, row.policy): row
             for row in result.system_gains}
    for condition in ("V_A1_adaptive_strike_k10", "V_A2_adaptive_strike_k14"):
        assert gains[condition, "V3", "SpatialNearestReconfiguration"].delta_sys_r_rec <= 0
        assert gains[condition, "V12", "SpatialNearestReconfiguration"].delta_sys_r_rec > 0
    for condition in ("V_A2_adaptive_strike_k14", "V_D_scale_500_adaptive_k65"):
        for variant in ("V1", "V12"):
            nearest = rows[condition, variant, "SpatialNearestReconfiguration"]
            assert nearest.p_act == 1.0
            assert nearest.mean_affected_recovery == 1.0
            nearest_gain = gains[condition, variant, "SpatialNearestReconfiguration"]
            assert nearest_gain.delta_sys_p_act == 1.0
            assert nearest_gain.delta_sys_r_rec > 0
            assert gains[condition, variant, "FirstFitReconfiguration"].delta_sys_r_rec > 0
    multi = "V_C_multi_wave"
    nearest = "SpatialNearestReconfiguration"
    assert rows[multi, "V12", nearest].p_act > rows[multi, "G_base", nearest].p_act
    assert rows[multi, "V12", nearest].mean_affected_recovery > 0
    assert gains[multi, "V12", nearest].delta_sys_r_rec > 0
    assert gains[multi, "V3", nearest].delta_sys_p_act == 0.0
    assert gains[multi, "V3", nearest].delta_sys_r_rec == 0.0


def test_spatial_nearest_skips_saturated_outer_resources_at_500_nodes():
    bundle = build_air_combat_design_variants(500)["V12"]
    disturbed = bundle.network.apply_disturbance(
        generate_adaptive_capacity_strike(bundle.network, 65, tie_seed=62042))
    policy = SpatialNearestReconfiguration(
        per_changed_slot=0.01, per_distance_unit=0.025,
        max_candidate_checks=2000)
    plan = policy.plan(disturbed, bundle.initial_assignments)
    assert plan is not None
    assert len(plan) == 100
    assert validate_configuration(disturbed, plan).valid
