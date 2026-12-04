"""A-2b 空间覆盖统一判据、选择性、配对消融与参考机制。"""

from dataclasses import replace
from itertools import product
from math import isfinite
from random import Random
from time import perf_counter

import pytest

from ssw.air_combat import (compute_spatial_candidate_selectivity,
                            evaluate_spatial_disturbance_batch,
                            generate_air_combat_mission_network,
                            generate_air_combat_network, generate_fixed_radius_jamming,
                            make_coverage_off_twin,
                            verify_air_combat_invariants)
from ssw.feasibility import (FeasibilityStatus, check_necessary_conditions,
                             find_feasible_configuration)
from ssw.indicators import (_local_resource_replacement_coverage,
                            _task_link_bypass_coverage)
from ssw.models import (Assignment, Disturbance, Link, Network, Node, Resource,
                        Task, coverage_violation_reason, resource_covers_task)
from ssw.policies import (FirstFitReconfiguration, PrioritySwapReconfiguration,
                          SpatialNearestReconfiguration)
import ssw.policies as policies_module
from ssw.simulation import TransitionDelayModel
from ssw.topology import build_available_topology
from ssw.validation import validate_configuration


def _one_task(target=(0.0, 0.0), *, node_position=(0.0, 0.0), s_range=1.0):
    network = Network((Node("N", position=node_position),),
                      (Resource("S", "N", "S", effective_range=s_range),
                       Resource("D", "N", "D"),
                       Resource("A", "N", "A", effective_range=1.0)),
                      (), (Task("T", target_position=target),))
    return network, (Assignment("T", "S", "D", "A"),)


def test_model_coverage_validation_and_legacy_behavior():
    network, initial = _one_task()
    assert validate_configuration(network, initial).valid
    assert resource_covers_task(network.nodes[0], network.resources[0], network.tasks[0])
    assert coverage_violation_reason(network.nodes[0], network.resources[1],
                                     network.tasks[0]) is None  # D 不需要射程
    edge = Network(network.nodes, network.resources, network.links,
                   (replace(network.tasks[0], target_position=(1, 0)),))
    assert validate_configuration(edge, initial).valid  # 闭边界
    missing_range = Network(network.nodes,
                            (replace(network.resources[0], effective_range=None),
                             *network.resources[1:]), network.links, network.tasks)
    assert not validate_configuration(missing_range, initial).valid
    assert "missing resource effective_range" in " ".join(
        validate_configuration(missing_range, initial).errors)
    missing_coord = Network((Node("N"),), network.resources, network.links, network.tasks)
    assert "missing host node coordinates" in " ".join(
        validate_configuration(missing_coord, initial).errors)
    legacy = Network(missing_coord.nodes,
                     tuple(replace(resource, effective_range=None)
                           for resource in missing_coord.resources), (), (Task("T"),))
    assert validate_configuration(legacy, initial).valid
    assert find_feasible_configuration(legacy, initial, budget=0).status == FeasibilityStatus.UNKNOWN
    for invalid in (True, 0, float("inf")):
        with pytest.raises(ValueError):
            Resource("X", "N", "S", effective_range=invalid)
    with pytest.raises(ValueError):
        Task("X", target_position=(True, 0))
    with pytest.raises(ValueError):
        Task("X", mission_type=" ")


def test_all_search_and_policy_paths_skip_first_out_of_range_candidate():
    nodes = (Node("N0", position=(0, 0)), Node("NF", position=(100, 0)),
             Node("NN", position=(1, 0)))
    resources = (Resource("S0", "N0", "S", effective_range=10),
                 Resource("S1", "NF", "S", effective_range=10),
                 Resource("S2", "NN", "S", effective_range=10),
                 Resource("D0", "N0", "D"),
                 Resource("A0", "N0", "A", effective_range=10))
    links = (Link("NF", "N0"), Link("NN", "N0"))
    network = Network(nodes, resources, links,
                      (Task("T", target_position=(0, 0)),))
    initial = (Assignment("T", "S0", "D0", "A0"),)
    assert validate_configuration(network, initial).valid
    disturbed = network.apply_disturbance(Disturbance(failed_resources=("S0",)))
    found = find_feasible_configuration(disturbed, initial, budget=100)
    assert found.status == FeasibilityStatus.FEASIBLE
    assert found.assignments[0].s == "S2"
    for policy in (FirstFitReconfiguration(), PrioritySwapReconfiguration(),
                   SpatialNearestReconfiguration()):
        plan = policy.plan(disturbed, initial)
        assert plan is not None and plan[0].s == "S2"
        assert validate_configuration(disturbed, plan).valid


def test_a4_a5_reject_out_of_range_backup_without_changing_legacy_definition():
    nodes = (Node("S0N", position=(0, 0)), Node("SFN", position=(100, 0)),
             Node("DN", position=(0, 1)), Node("AN", position=(0, 2)))
    resources = (Resource("S0", "S0N", "S", effective_range=10),
                 Resource("SF", "SFN", "S", effective_range=10),
                 Resource("D", "DN", "D"),
                 Resource("A", "AN", "A", effective_range=10))
    links = (Link("S0N", "DN"), Link("SFN", "DN"), Link("DN", "AN"))
    task = Task("T", target_position=(0, 0))
    on = Network(nodes, resources, links, (task,))
    off = Network(nodes, resources, links, (replace(task, target_position=None),))
    initial = (Assignment("T", "S0", "D", "A"),)
    assert validate_configuration(on, initial).valid
    assert _local_resource_replacement_coverage(off, initial) > (
        _local_resource_replacement_coverage(on, initial))
    assert _task_link_bypass_coverage(off, initial) > (
        _task_link_bypass_coverage(on, initial))


def test_spatial_nearest_minimizes_transition_delay_not_changed_slot_count():
    nodes = (Node("O", position=(0, 0)), Node("F", position=(100, 0)),
             Node("N", position=(1, 0)), Node("N2", position=(2, 0)))
    resources = (Resource("S0", "O", "S"), Resource("SF", "F", "S"),
                 Resource("SN", "N", "S"), Resource("D0", "O", "D"),
                 Resource("DN", "N2", "D"), Resource("A0", "O", "A"))
    links = (Link("F", "O"), Link("N", "N2"), Link("N2", "O"))
    network = Network(nodes, resources, links, (Task("T"),))
    initial = (Assignment("T", "S0", "D0", "A0"),)
    disturbed = network.apply_disturbance(Disturbance(failed_resources=("S0",)))
    policy = SpatialNearestReconfiguration(.05, .025, 100)
    chosen = policy.plan(disturbed, initial)
    assert chosen == (Assignment("T", "SN", "DN", "A0"),)
    one_slot = (Assignment("T", "SF", "D0", "A0"),)
    model = TransitionDelayModel(1, .05, .025)
    assert validate_configuration(disturbed, one_slot).valid
    assert model.compute(network, initial, chosen) < model.compute(network, initial, one_slot)
    for kwargs in ({"per_changed_slot": -1}, {"per_distance_unit": True},
                   {"max_candidate_checks": 0}):
        with pytest.raises(ValueError):
            SpatialNearestReconfiguration(**kwargs)


def test_spatial_nc2_can_pass_competing_near_resource_but_exact_search_fails():
    nodes = (Node("N", position=(0, 0)), Node("F", position=(100, 0)))
    resources = (Resource("SN", "N", "S", 1, effective_range=10),
                 Resource("SF", "F", "S", 2, effective_range=10),
                 Resource("D", "N", "D", 3),
                 Resource("A", "N", "A", 3, effective_range=200))
    network = Network(nodes, resources, (Link("F", "N"),),
                      (Task("T1", target_position=(0, 0)),
                       Task("T2", target_position=(0, 0)),
                       Task("T3", target_position=(100, 0))))
    assert check_necessary_conditions(network).feasible_possible
    assert find_feasible_configuration(network, budget=1000).status == FeasibilityStatus.INFEASIBLE


def test_spatial_nc2_has_no_false_negative_against_small_exhaustive_truth():
    rng = Random(42)
    for _ in range(30):
        nodes = (Node("N0", position=(0, 0)), Node("N1", position=(10, 0)))
        resources = (Resource("S0", "N0", "S", 1,
                              effective_range=rng.choice((5, 15))),
                     Resource("S1", "N1", "S", 2,
                              effective_range=rng.choice((5, 15))),
                     Resource("D", "N0", "D", 2),
                     Resource("A0", "N0", "A", 1,
                              effective_range=rng.choice((5, 15))),
                     Resource("A1", "N1", "A", 2,
                              effective_range=rng.choice((5, 15))))
        tasks = (Task("T0", target_position=(rng.choice((0, 10)), 0)),
                 Task("T1", target_position=(rng.choice((0, 10)), 0)))
        network = Network(nodes, resources,
                          (Link("N0", "N1"), Link("N1", "N0")), tasks)
        choices = tuple(Assignment("T0", s, "D", a)
                        for s, a in product(("S0", "S1"), ("A0", "A1")))
        choices2 = tuple(replace(item, task_id="T1") for item in choices)
        truth = any(validate_configuration(network, (left, right)).valid
                    for left, right in product(choices, choices2))
        necessary = check_necessary_conditions(network)
        exact = find_feasible_configuration(network, budget=1000).status
        assert not truth or necessary.feasible_possible
        assert (exact == FeasibilityStatus.FEASIBLE) == truth


def test_selectivity_matches_explicit_small_candidate_count():
    network = generate_air_combat_mission_network(30).network
    topology = build_available_topology(network)
    selection = compute_spatial_candidate_selectivity(network)
    for task, row in zip(network.tasks, selection.tasks):
        unrestricted = covered = 0
        for s, d, a in product(topology.by_type["S"], topology.by_type["D"],
                               topology.by_type["A"]):
            if (all(topology.resources[rid].capacity >= task.demand for rid in (s, d, a))
                    and topology.connected(s, d) and topology.connected(d, a)):
                unrestricted += 1
                covered += topology.covers(s, task) and topology.covers(a, task)
        assert row.unrestricted_candidates == unrestricted
        assert row.covered_candidates == covered
        assert row.phi == pytest.approx(1 - covered / unrestricted)


@pytest.mark.parametrize("size", (30, 100, 500))
def test_mission_network_and_coverage_off_twin_are_strictly_paired(size):
    start = perf_counter()
    on = generate_air_combat_mission_network(size)
    off = make_coverage_off_twin(on)
    assert isfinite(perf_counter() - start)
    verify_air_combat_invariants(on)
    verify_air_combat_invariants(off)
    assert validate_configuration(on.network, on.initial_assignments).valid
    assert on.network.nodes == off.network.nodes
    assert on.network.resources == off.network.resources
    assert on.network.links == off.network.links
    assert on.initial_assignments == off.initial_assignments
    assert all(replace(left, target_position=None) == right
               for left, right in zip(on.network.tasks, off.network.tasks))
    assert compute_spatial_candidate_selectivity(off.network).phi_mean == 0
    assert compute_spatial_candidate_selectivity(on.network).phi_mean > 0
    assert all(task.mission_type in ("SEAD_TST", "DCA_OCA", "ISR_STRIKE")
               for task in on.network.tasks)
    assert on.network.nodes == generate_air_combat_network(size).network.nodes
    assert on.network.links == generate_air_combat_network(size).network.links
    if size == 500:
        disturbed = on.network.apply_disturbance(
            Disturbance(failed_resources=(on.initial_assignments[0].s,)))
        started = perf_counter()
        plan = SpatialNearestReconfiguration().plan(disturbed, on.initial_assignments)
        elapsed_ms = (perf_counter() - started) * 1000
        assert isfinite(elapsed_ms) and elapsed_ms >= 0
        assert plan is not None and validate_configuration(disturbed, plan).valid


def test_priority_swap_high_weight_recovery_flips_with_weights_only():
    nodes = (Node("N", position=(0, 0)),)
    resources = (Resource("S1", "N", "S", 2, effective_range=10),
                 Resource("S2", "N", "S", 2, effective_range=10),
                 Resource("SB", "N", "S", 2, effective_range=10),
                 Resource("D", "N", "D", 4),
                 Resource("A", "N", "A", 4, effective_range=10))
    initial = (Assignment("T1", "S1", "D", "A"),
               Assignment("T2", "S2", "D", "A"))
    disturbance = Disturbance(failed_resources=("S1", "S2"))
    winners = []
    for weights in ((3.0, 1.0), (1.0, 3.0)):
        tasks = tuple(Task(f"T{index + 1}", demand=2, weight=weight,
                           target_position=(0, 0))
                      for index, weight in enumerate(weights))
        network = Network(nodes, resources, (), tasks)
        assert validate_configuration(network, initial).valid
        plan = PrioritySwapReconfiguration(max_relocations=0).plan(
            network.apply_disturbance(disturbance), initial)
        assert plan is not None and len(plan) == 1
        winners.append(plan[0].task_id)
    assert winners == ["T1", "T2"]


def test_spatial_nearest_fair_task_budget_avoids_starvation_and_respects_tiny_cap(
    monkeypatch,
):
    bundle = generate_air_combat_mission_network(100, seed=42)
    disturbance = generate_fixed_radius_jamming(
        bundle.network, (165, 100), 25).disturbance
    disturbed = bundle.network.apply_disturbance(disturbance)
    before = validate_configuration(disturbed, bundle.initial_assignments)
    affected = {task_id for task_id, valid in before.task_valid.items() if not valid}
    tasks = {task.task_id: task for task in disturbed.tasks}
    assert len(affected) >= 4
    assert any(tasks[task_id].mission_type == "ISR_STRIKE" for task_id in affected)

    plan = SpatialNearestReconfiguration(max_candidate_checks=2000).plan(
        disturbed, bundle.initial_assignments)
    assert plan is not None and len(plan) == 20
    assert validate_configuration(disturbed, plan).valid is True

    checks = 0
    original_fits = policies_module._fits

    def counted_fits(*args, **kwargs):
        nonlocal checks
        checks += 1
        return original_fits(*args, **kwargs)

    monkeypatch.setattr(policies_module, "_fits", counted_fits)
    tiny = SpatialNearestReconfiguration(max_candidate_checks=2).plan(
        disturbed, bundle.initial_assignments)
    assert checks <= 2
    if tiny is not None:
        checked = validate_configuration(disturbed, tiny)
        assert checked.consistent
        assert all(checked.task_valid[assignment.task_id] for assignment in tiny)
        repaired = sum(checked.task_valid[task_id] for task_id in affected)
        assert repaired <= 2


def test_coverage_off_on_separate_under_regional_strike_depletion():
    on = generate_air_combat_mission_network(100, seed=42)
    off = make_coverage_off_twin(on)
    failed = tuple(node.node_id for node in on.network.nodes
                   if node.position[1] < 125.0
                   and on.node_roles[node.node_id] in ("UAV_STRIKE", "MANNED_MULTI"))
    disturbance = Disturbance(failed_nodes=failed)
    assert on.network.nodes == off.network.nodes
    assert on.network.resources == off.network.resources
    assert on.network.links == off.network.links
    assert len(failed) > 0
    off_batch = evaluate_spatial_disturbance_batch(
        off.network, off.initial_assignments, (disturbance,),
        policies=(FirstFitReconfiguration(),), feasibility_budget=2000)
    on_batch = evaluate_spatial_disturbance_batch(
        on.network, on.initial_assignments, (disturbance,),
        policies=(FirstFitReconfiguration(),), feasibility_budget=2000)
    off_result, on_result = (off_batch.conditional_recovery[0],
                             on_batch.conditional_recovery[0])
    assert off_result.p_pot_low == 1.0
    assert off_result.p_unk == 0.0
    assert off_result.p_act == 1.0
    assert on_result.p_pot_low == on_result.p_pot_upper == 0.0
    assert on_result.p_unk == on_result.p_act == 0.0
    assert 0.0 < on_result.mean_affected_recovery < 1.0
    assert "NC2_single_task" in check_necessary_conditions(
        on.network.apply_disturbance(disturbance)).reason
