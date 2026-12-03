"""A-2a 空间网络、固定半径断联和双层统计。"""

from collections import Counter
from dataclasses import FrozenInstanceError
from math import hypot

import pytest

from ssw.air_combat import (generate_air_combat_network,
                            generate_fixed_radius_jamming,
                            evaluate_spatial_disturbance_batch,
                            run_role_targeted_strike_comparison,
                            verify_air_combat_invariants)
from ssw.baselines import directed_reachability_ratio, lcc_ratio
from ssw.indicators import evaluate_policies_with_evidence
from ssw.models import Disturbance, node_distance
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import Scenario
from ssw.validation import validate_configuration


@pytest.mark.parametrize("size", (30, 100, 500))
def test_generator_hard_invariants_and_reproducibility(size):
    bundle = generate_air_combat_network(size)
    verify_air_combat_invariants(bundle)
    repeated = generate_air_combat_network(size)
    assert bundle.network == repeated.network
    assert bundle.initial_assignments == repeated.initial_assignments
    assert dict(bundle.physical_neighbors) == dict(repeated.physical_neighbors)
    assert len(bundle.network.resources) == 3 * size
    assert len(bundle.network.links) == 5 * size
    assert bundle.physical_edge_count >= 5 * size
    assert validate_configuration(bundle.network, bundle.initial_assignments).valid
    degree = Counter(link.source for link in bundle.network.links)
    assert set(degree.values()) == {5}
    for link in bundle.network.links:
        assert link.target in bundle.physical_neighbors[link.source]
        left = next(node for node in bundle.network.nodes if node.node_id == link.source)
        right = next(node for node in bundle.network.nodes if node.node_id == link.target)
        spec = bundle.role_specs[bundle.node_roles[left.node_id]]
        assert node_distance(left, right) <= spec.comm_radius_km
    for resource in bundle.network.resources:
        assert resource.function_type in bundle.role_specs[
            bundle.node_roles[resource.node_id]].allowed_functions
    groups = size // 10
    assert dict(bundle.stats.capacity_by_function) == {
        "S": 14 * groups, "D": 20 * groups, "A": 13 * groups}
    assert dict(bundle.stats.cap_ge2_count_by_function) == {
        "S": 4 * groups, "D": 8 * groups, "A": 4 * groups}


def test_bundle_mapping_and_sequence_immutability():
    bundle = generate_air_combat_network(30)
    with pytest.raises(TypeError):
        bundle.node_roles["N0001"] = "UAV_SENSOR"
    with pytest.raises(TypeError):
        bundle.physical_neighbors["N0001"] = ()
    with pytest.raises(TypeError):
        bundle.role_specs["AEW_C2"] = None
    with pytest.raises(TypeError):
        bundle.stats.capacity_by_function["S"] = 0
    with pytest.raises(FrozenInstanceError):
        bundle.edges_per_node = 10


def test_sender_radius_is_directed_and_not_a_relay_path():
    bundle = generate_air_combat_network(30)
    rear = bundle.network.nodes[0].node_id
    front = bundle.network.nodes[8].node_id
    assert front in bundle.physical_neighbors[rear]
    assert rear not in bundle.physical_neighbors[front]


@pytest.mark.parametrize("kwargs", (
    {"num_nodes": 25}, {"num_nodes": 30, "edges_per_node": 0},
    {"num_nodes": 30, "comm_radius_scale": 0.05},
    {"num_nodes": 30, "comm_radius_scale": float("inf")},
))
def test_generator_rejects_invalid_or_physically_impossible_inputs(kwargs):
    with pytest.raises(ValueError):
        generate_air_combat_network(**kwargs)


def test_fixed_radius_geometry_empty_region_and_two_statistical_layers():
    bundle = generate_air_combat_network(100)
    network, initial = bundle.network, bundle.initial_assignments
    center, radius = (30.0, 100.0), 45.0
    hit = generate_fixed_radius_jamming(
        network, center, radius, initial_assignments=initial)
    expected = {node.node_id for node in network.nodes
                if hypot(node.position[0] - center[0],
                         node.position[1] - center[1]) <= radius}
    assert set(hit.jammed_nodes) == expected
    assert set(hit.disturbance.failed_links) == {
        (link.source, link.target) for link in network.links
        if link.source in expected or link.target in expected}
    empty = generate_fixed_radius_jamming(
        network, (10000.0, 10000.0), 1.0, initial_assignments=initial)
    assert empty.jammed_nodes == ()
    assert empty.disturbance.failed_links == ()
    assert empty.affected_task_ids == ()
    all_clear = evaluate_spatial_disturbance_batch(
        network, initial, (empty, empty), feasibility_budget=20)
    assert all_clear.total_samples == 2 and all_clear.unaffected_samples == 2
    assert all_clear.p_impact == 0 and all_clear.mean_post_q == 1.0
    assert all(all(value is None for value in (
        row.p_pot_low, row.p_pot_upper, row.p_unk, row.p_act,
        row.b4_low, row.b4_upper, row.mean_affected_recovery,
        row.mean_r_rec, row.mean_delta_r, row.mean_churn, row.n_churn))
        for row in all_clear.conditional_recovery)
    # 节点自身中心的极小闭圆盘必然切断任务 1 的首段连接。
    task_node = next(resource.node_id for resource in network.resources
                     if resource.resource_id == initial[0].s)
    xy = next(node.position for node in network.nodes if node.node_id == task_node)
    affected = generate_fixed_radius_jamming(
        network, xy, .01, initial_assignments=initial)
    assert affected.affected_task_ids
    mixed = evaluate_spatial_disturbance_batch(
        network, initial, (empty, affected), feasibility_budget=20)
    assert mixed.total_samples == 2 and mixed.affected_samples == 1
    assert mixed.unaffected_samples == 1 and mixed.p_impact == .5
    assert mixed.mean_post_q == (1.0 + sum(
        task.weight for task in network.tasks
        if task.task_id not in affected.affected_task_ids) /
        sum(task.weight for task in network.tasks)) / 2
    assert all(row.p_pot_low is not None for row in mixed.conditional_recovery)


def test_jamming_closed_radius_boundary_and_invalid_geometry():
    bundle = generate_air_combat_network(30)
    source, target = bundle.network.nodes[:2]
    distance = node_distance(source, target)
    hit = generate_fixed_radius_jamming(bundle.network, source.position, distance)
    assert source.node_id in hit.jammed_nodes
    assert target.node_id in hit.jammed_nodes  # d == R 时命中
    with pytest.raises(ValueError):
        generate_fixed_radius_jamming(bundle.network, (float("nan"), 0), 1)
    with pytest.raises(ValueError):
        generate_fixed_radius_jamming(bundle.network, (0, 0), 0)


@pytest.mark.parametrize("size", (30, 100, 500))
def test_end_to_end_frozen_evidence_and_topology_metrics(size):
    bundle = generate_air_combat_network(size)
    damaged = bundle.network.nodes[0].node_id
    disturbance = Disturbance(failed_nodes=(damaged,))
    scenario = Scenario(bundle.network, bundle.initial_assignments,
                        disturbance=disturbance)
    evaluated = evaluate_policies_with_evidence(
        (scenario,), (NoReconfiguration(), FirstFitReconfiguration()),
        feasibility_budget=50)
    assert len(evaluated.shared.evidence) == 1
    assert 0 <= evaluated.shared.p_pot_low <= evaluated.shared.p_pot_upper <= 1
    disturbed = bundle.network.apply_disturbance(disturbance)
    assert lcc_ratio(disturbed, bundle.network) is not None
    assert directed_reachability_ratio(disturbed, bundle.network) is not None


def test_role_targeted_strikes_have_equal_node_counts_and_aew_single_sample():
    bundle = generate_air_combat_network(100)
    result = run_role_targeted_strike_comparison(
        bundle, replicates=3, feasibility_budget=50)
    assert tuple(row.label for row in result) == (
        "AEW_C2", "MANNED_MULTI", "UAV_SENSOR", "random")
    assert result[0].total_samples == result[0].unique_disturbances == 1
    assert all(row.mean_failed_nodes == 10 for row in result)
    assert all(row.total_samples == 3 for row in result[1:])
