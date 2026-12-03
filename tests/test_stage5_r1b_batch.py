"""1B-II：条件配对、冻结证据批量对照与样本可比性。"""

from dataclasses import replace
from random import Random
from statistics import fmean

import pytest

from ssw.architectures import generate_architecture_network
from ssw.baselines import (compare_multidim_dominance,
                           directed_reachability_ratio,
                           generate_paired_area_jamming_disturbances,
                           generate_paired_random_disturbances,
                           lcc_ratio, run_stage5_baseline_batch_comparison)
from ssw.feasibility import (check_necessary_conditions,
                             find_feasible_configuration, fuse_feasibility_evidence)
from ssw.indicators import evaluate_multi_wave_scenario, evaluate_policies_with_evidence
from ssw.models import Assignment, DisturbanceWave, Network, Node, Resource, Task
from ssw.policies import FirstFitReconfiguration, NoReconfiguration, PrioritySwapReconfiguration
from ssw.scaling import generate_heterogeneous_network
from ssw.scenarios import MultiWaveScenario, Scenario
from ssw.validation import validate_configuration


def _three():
    return {name: generate_architecture_network(name, 100, seed=42)
            for name in ("concentrated", "dispersed", "cross_linked")}


def test_paired_random_identical_nodes_reproducible_and_whole_batch_filter():
    generated = _three()
    first = generate_paired_random_disturbances(generated, replicates=3, seed=17)
    assert first == generate_paired_random_disturbances(generated, replicates=3, seed=17)
    assert first.accepted == 3 and first.attempts >= first.accepted
    for disturbance in first.disturbances:
        assert len(disturbance.failed_nodes) == 20
        for network, initial in generated.values():
            checked = validate_configuration(network.apply_disturbance(disturbance), initial)
            assert not checked.valid
            assert any(not valid for valid in checked.task_valid.values())


def test_paired_area_same_region_exact_edges_and_reproducibility():
    generated = _three()
    first = generate_paired_area_jamming_disturbances(generated, replicates=3, seed=17)
    assert first == generate_paired_area_jamming_disturbances(generated, replicates=3, seed=17)
    assert first.accepted == 3 and first.attempts >= first.accepted
    for index, region in enumerate(first.jammed_nodes):
        assert len(region) == 20
        for name, (network, initial) in generated.items():
            disturbance = first.disturbances_by_architecture[name][index]
            expected = {(link.source, link.target) for link in network.links
                        if link.enabled and (link.source in region or link.target in region)}
            assert set(disturbance.failed_links) == expected
            assert disturbance.failed_nodes == () and disturbance.failed_resources == ()
            assert not validate_configuration(network.apply_disturbance(disturbance), initial).valid


def test_paired_inputs_reject_mismatch_and_impossible_all_affected_sample():
    def isolated(node_id):
        nodes = (Node("N1", position=(0., 0.)), Node("N2", position=(1., 0.)))
        resources = tuple(Resource(kind, node_id, kind) for kind in ("S", "D", "A"))
        network = Network(nodes, resources, (), (Task("T"),))
        return network, (Assignment("T", "S", "D", "A"),)

    impossible = {"left": isolated("N1"), "right": isolated("N2")}
    with pytest.raises(RuntimeError):
        generate_paired_random_disturbances(
            impossible, intensity=.5, replicates=1, max_attempts=4)
    with pytest.raises(RuntimeError):
        generate_paired_area_jamming_disturbances(
            impossible, intensity=.5, replicates=1, max_attempts=4)
    different_ids = {"left": isolated("N1"),
                     "right": (replace(isolated("N2")[0],
                                       nodes=(Node("N1", position=(0., 0.)),
                                              Node("N3", position=(1., 0.))),
                                       resources=tuple(Resource(kind, "N3", kind)
                                                       for kind in ("S", "D", "A"))),
                               isolated("N2")[1])}
    with pytest.raises(ValueError, match="node IDs"):
        generate_paired_random_disturbances(different_ids)
    shifted = {"left": isolated("N1"),
               "right": (replace(isolated("N2")[0],
                                 nodes=(Node("N1", position=(0., 0.)),
                                        Node("N2", position=(2., 0.)))),
                         isolated("N2")[1])}
    with pytest.raises(ValueError, match="coordinates"):
        generate_paired_area_jamming_disturbances(shifted)


@pytest.fixture(scope="module")
def quick_batch():
    return run_stage5_baseline_batch_comparison(
        replicates=2, feasibility_budget=200, seed=42)


def test_100_node_b1_b2_b3_quick_end_to_end_and_sample_counts(quick_batch):
    result = quick_batch
    assert (len(result.b1), len(result.b2), len(result.b3)) == (12, 16, 30)
    assert all(row.n == 1 for row in result.b1 if row.condition == "hub")
    assert all(row.n == 2 for row in result.b1 if row.condition != "hub")
    assert all(row.unique_disturbances is not None for row in result.b1
               if row.condition == "hub")
    assert all(row.n_churn == row.n_keep == 0 and row.churn is None and row.keep is None
               for row in result.b1 if row.policy == "NoReconfiguration")
    assert all(row.n_churn <= row.n and row.n_keep <= row.n for row in result.b1 + result.b2 + result.b3)
    for row in result.b1 + result.b2 + result.b3:
        if row.m2_low == 0 or row.condition == "multi_wave":
            assert row.b4_low is None and row.b4_upper is None
    assert all(row.p_unk == row.m2_upper - row.m2_low
               for row in result.b1 + result.b2 + result.b3)


def test_b1_consumes_fused_a1_b4_and_counts_actual_defined_samples():
    result = run_stage5_baseline_batch_comparison(
        replicates=2, feasibility_budget=0, seed=42)
    network, initial = generate_heterogeneous_network(100, seed=42)
    from ssw.baselines import _attack_scenarios
    scenarios = _attack_scenarios(network, initial, "function_D", .20, 2, 42 + 200_000)
    evaluated = evaluate_policies_with_evidence(
        scenarios, (NoReconfiguration(), FirstFitReconfiguration(),
                    PrioritySwapReconfiguration()), feasibility_budget=0)
    rows = [row for row in result.b1 if row.condition == "function_D"]
    assert evaluated.shared.raw_p_pot_low == 0.0
    assert evaluated.shared.p_pot_low > 0.0
    for row, report in zip(rows, evaluated.reports):
        assert (row.m2_low, row.m2_upper, row.p_unk) == (
            report.p_pot_low, report.p_pot_upper, report.p_unk)
        assert (row.b4_low, row.b4_upper) == (
            report.realization_rate_low, report.realization_rate_upper)
        assert row.n_churn == sum(item.binding_churn is not None
                                  for item in report.base_report.scenarios)
        assert row.n_keep == sum(item.healthy_preservation is not None
                                 for item in report.base_report.scenarios)


def test_b2_keeps_same_disturbances_and_structure_across_delay_profiles(quick_batch):
    for mode in ("function_D_0.20", "random_0.15"):
        for policy in ("FirstFitReconfiguration", "PrioritySwapReconfiguration"):
            rows = [row for row in quick_batch.b2
                    if row.condition.startswith(mode) and row.policy == policy]
            assert len(rows) == 4
            assert len({(row.m1a, row.m1b, row.m2_low, row.m2_upper, row.p_unk,
                         row.m3) for row in rows}) == 1
            assert all(a.m4 >= b.m4 - 1e-12 for a, b in zip(rows, rows[1:]))
            assert all(a.p_act >= b.p_act for a, b in zip(rows, rows[1:]))


def test_multidimensional_count_mismatch_and_trade_off():
    directions = {"p_act": "higher", "m4": "higher",
                  "churn": "lower", "keep": "higher"}
    a = {"p_act": .8, "m4": .9, "churn": .3, "keep": .8}
    b = {"p_act": .7, "m4": .8, "churn": .2, "keep": .9}
    counts_a = dict.fromkeys(directions, 10)
    counts_b = dict.fromkeys(directions, 10)
    counts_a["churn"] = 2
    assert compare_multidim_dominance(
        a, b, directions, sample_counts_a=counts_a,
        sample_counts_b=counts_b, require_equal_counts=True).relation == "INSUFFICIENT_DATA"
    counts_a["churn"] = 10
    trade = compare_multidim_dominance(
        a, b, directions, sample_counts_a=counts_a,
        sample_counts_b=counts_b, require_equal_counts=True)
    assert trade.relation == "TRADE_OFF_INCOMPARABLE"
    assert trade.a_better == ("p_act", "m4") and trade.b_better == ("churn", "keep")


def test_b3b_multi_uses_last_cumulative_snapshot_and_hub_is_one_pressure_case(quick_batch):
    multi = [row for row in quick_batch.b3 if row.condition == "multi_wave"]
    assert len(multi) == 6 and all(row.n == 2 for row in multi)
    assert all(row.p_act is None and row.churn is None and row.keep is None
               and row.n_churn == row.n_keep == 0 for row in multi)
    hub = [row for row in quick_batch.b3 if row.condition == "hub"]
    assert len(hub) == 6 and all(row.n == 1 for row in hub)
    assert all(1 <= row.unique_disturbances <= 10 for row in hub)

    from ssw.experiments import generate_attack_disturbance

    network, initial = generate_architecture_network("dispersed", 100, seed=42)
    m1a_values = []
    m1b_values = []
    feasible = 0
    unknown = 0
    for index in range(2):
        attacks = tuple(generate_attack_disturbance(
            network, initial, mode, .08,
            Random(42 + 300_000 + 10_000 * index + wave_index))
            for wave_index, mode in enumerate(("random", "hub", "area_jamming")))
        scenario = MultiWaveScenario(
            network, initial,
            tuple(DisturbanceWave(time, attack)
                  for time, attack in zip((0., 4., 8.), attacks)),
            horizon=12., max_reconfig_time=3.)
        measured = tuple(evaluate_multi_wave_scenario(
            scenario, policy, feasibility_budget=200)
            for policy in (FirstFitReconfiguration(), PrioritySwapReconfiguration()))
        snapshot = measured[0].reconfig_result.final_network
        evidence = fuse_feasibility_evidence(
            snapshot, find_feasible_configuration(snapshot, initial, 200),
            (item.reconfig_result.final_assignments for item in measured),
            nc_result=check_necessary_conditions(snapshot))
        m1a_values.append(lcc_ratio(snapshot, network))
        m1b_values.append(directed_reachability_ratio(snapshot, network))
        feasible += evidence.status.value == "FEASIBLE"
        unknown += evidence.status.value == "UNKNOWN"
    row = next(item for item in multi if item.architecture == "dispersed"
               and item.policy == "FirstFitReconfiguration")
    assert "最后一波累计" in row.snapshot_scope
    assert row.m1a == fmean(m1a_values)
    assert row.m1b == fmean(m1b_values)
    assert (row.m2_low, row.m2_upper, row.p_unk) == (
        feasible / 2, (feasible + unknown) / 2, unknown / 2)


def test_b3_rankings_and_interval_dominance_are_independent_by_policy(quick_batch):
    assert len(quick_batch.rankings) == 92
    assert len(quick_batch.interval_orders) == 30
    assert len(quick_batch.dominance_orders) == 30
    assert {item.policy for item in quick_batch.rankings} == {
        "FirstFitReconfiguration", "PrioritySwapReconfiguration"}
    assert all(item.result.relation == "INSUFFICIENT_DATA"
               for item in quick_batch.dominance_orders
               if item.condition == "multi_wave")
