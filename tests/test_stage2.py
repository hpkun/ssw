from dataclasses import replace
from math import inf

import pytest

from ssw.feasibility import FeasibilityStatus, find_feasible_configuration
from ssw.metrics import (actual_reconfiguration_result, affected_recovery_ratio,
                         compare_runs, evaluate_scenarios, quality,
                         reconfiguration_time, scenario_feasibility)
from ssw.models import Assignment, Disturbance, Link, Network, Node, Resource, Task
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import multi_disturbance_scenarios, small_scenario
from ssw.simulation import EventKind, run_simulation
from ssw.validation import validate_configuration


def run_case(scenario, policy=None, **overrides):
    kwargs = dict(horizon=scenario.horizon, disturbance_time=scenario.disturbance_time,
                  decision_delay=scenario.decision_delay,
                  transition_delay=scenario.transition_delay,
                  max_reconfig_time=scenario.max_reconfig_time)
    kwargs.update(overrides)
    return run_simulation(scenario.network, scenario.initial_assignments,
                          scenario.disturbance, policy or FirstFitReconfiguration(), **kwargs)


def test_disturbance_normalization_and_reference_validation():
    scenario = multi_disturbance_scenarios()[0]
    network = scenario.network
    disturbance = Disturbance(("D1", "D1"), ("N2", "N2"), (("N1", "N2"), ("N1", "N2")))
    assert disturbance.failed_resources == ("D1",)
    assert disturbance.failed_nodes == ("N2",)
    assert disturbance.failed_links == (("N1", "N2"),)
    changed = network.apply_disturbance(disturbance)
    assert network.nodes[1].alive and changed.nodes[1].alive is False
    assert network.resources[1].available and changed.resources[1].available is False
    assert network.links[0].enabled and changed.links[0].enabled is False
    assert network.with_failed_resource("D1") == network.apply_disturbance(Disturbance(("D1",)))
    for bad in (Disturbance(("missing",)), Disturbance(failed_nodes=("missing",)),
                Disturbance(failed_links=(("N2", "N1"),))):
        with pytest.raises(ValueError):
            network.apply_disturbance(bad)
    with pytest.raises(ValueError):
        Disturbance(failed_resources=("",))
    with pytest.raises(ValueError):
        Disturbance(failed_links=(("N1", ""),))


def test_three_independent_disturbance_types():
    resource_case, node_case, link_case, _ = multi_disturbance_scenarios()
    resource_net = resource_case.network.apply_disturbance(resource_case.disturbance)
    assert not validate_configuration(resource_net, resource_case.initial_assignments).task_valid["T1"]
    assert resource_net.nodes[1].alive
    node_net = node_case.network.apply_disturbance(node_case.disturbance)
    assert not node_net.nodes[1].alive
    assert all(not validate_configuration(node_net, (Assignment("T1", "S1", d, "A1"),)).task_valid["T1"]
               for d in ("D1", "D4"))
    link_net = link_case.network.apply_disturbance(link_case.disturbance)
    assert not next(link.enabled for link in link_net.links if (link.source, link.target) == ("N1", "N2"))
    assert not validate_configuration(link_net, link_case.initial_assignments).task_valid["T1"]
    assert validate_configuration(link_net, link_case.initial_assignments).task_valid["T2"]


def test_partial_recovery_releases_bound_capacity_without_circular_rule():
    scenario = multi_disturbance_scenarios()[3]
    disturbed = scenario.network.apply_disturbance(scenario.disturbance)
    before = validate_configuration(disturbed, scenario.initial_assignments)
    assert before.task_valid == {"T1": False, "T2": False, "T3": True}
    plan = FirstFitReconfiguration().plan(disturbed, scenario.initial_assignments)
    assert plan is not None
    assert {a.task_id for a in plan} == {"T1", "T3"}
    assert next(a for a in plan if a.task_id == "T1").d == "D2"
    checked = validate_configuration(disturbed, plan)
    assert checked.consistent and not checked.valid
    assert checked.task_valid == {"T1": True, "T2": False, "T3": True}
    assert quality(disturbed, plan).value == pytest.approx(2 / 3)
    assert validate_configuration(disturbed, ()).consistent
    assert not validate_configuration(disturbed, ()).valid
    assert quality(disturbed, ()).value == 0
    # 若保留 T2 的旧绑定，即使它自身因 S2 故障无效，D2 仍占 1 单位容量。
    retained = plan + (scenario.initial_assignments[1],)
    assert not validate_configuration(disturbed, retained).consistent
    assert any("capacity 3>2" in error for error in validate_configuration(disturbed, retained).errors)
    rec = run_case(scenario)
    no = run_case(scenario, NoReconfiguration())
    assert no.final_assignments == scenario.initial_assignments
    assert rec.samples[1].q == no.samples[1].q == pytest.approx(1 / 3)
    assert rec.samples[-1].q == pytest.approx(2 / 3)
    assert rec.final_assignments == plan
    assert affected_recovery_ratio(rec) == pytest.approx(0.5)
    assert not actual_reconfiguration_result(rec)
    assert reconfiguration_time(rec) == 2.0


def test_affected_recovery_ratio_uses_task_weights():
    scenario = multi_disturbance_scenarios()[3]
    tasks = tuple(replace(task, weight=2) if task.task_id == "T1" else task
                  for task in scenario.network.tasks)
    weighted = replace(scenario, network=replace(scenario.network, tasks=tasks))
    rec = run_case(weighted)
    assert affected_recovery_ratio(rec) == pytest.approx(2 / 3)
    assert rec.samples[1].q == pytest.approx(1 / 4)
    assert rec.samples[-1].q == pytest.approx(3 / 4)


def test_time_limit_does_not_erase_actual_late_recovery():
    scenario = small_scenario()
    rec = run_simulation(scenario.network, scenario.initial_assignments,
                         scenario.failed_resource_id, FirstFitReconfiguration(),
                         horizon=10, decision_delay=1, transition_delay=2,
                         max_reconfig_time=2)
    no = run_simulation(scenario.network, scenario.initial_assignments,
                        scenario.failed_resource_id, NoReconfiguration(), horizon=10,
                        max_reconfig_time=2)
    assert rec.disturbance == Disturbance(failed_resources=("R_S1",))
    assert rec.max_reconfig_time == 2
    assert [(s.time, s.q) for s in rec.samples if s.kind != EventKind.INITIAL] == [
        (0, 0.5), (1, 0.5), (3, 1.0)
    ]
    assert not actual_reconfiguration_result(rec)
    assert affected_recovery_ratio(rec) == 0
    assert affected_recovery_ratio(rec, enforce_time_limit=False) == 1
    assert reconfiguration_time(rec) is None
    assert compare_runs(rec, no).r_rec == pytest.approx(0.85)
    assert compare_runs(rec, no).r_no == pytest.approx(0.5)
    on_time = run_simulation(scenario.network, scenario.initial_assignments,
                             scenario.failed_resource_id, FirstFitReconfiguration(),
                             horizon=10, decision_delay=1, transition_delay=1,
                             max_reconfig_time=2)
    assert actual_reconfiguration_result(on_time)
    assert reconfiguration_time(on_time) == 2
    with pytest.raises(ValueError):
        run_simulation(scenario.network, scenario.initial_assignments,
                       scenario.failed_resource_id, FirstFitReconfiguration(),
                       max_reconfig_time=inf)


def test_feasibility_prunes_unreachable_directed_candidates():
    network = Network((Node("N1"), Node("N2"), Node("N3")),
                      (Resource("S", "N1", "S"), Resource("D", "N2", "D"),
                       Resource("A", "N3", "A")),
                      (Link("N2", "N1"), Link("N2", "N3")), (Task("T"),))
    result = find_feasible_configuration(network, budget=0)
    assert result.status == FeasibilityStatus.INFEASIBLE
    assert result.examined == 0


def test_multi_scenario_summary_matches_hand_calculation():
    scenarios = multi_disturbance_scenarios()
    summary = evaluate_scenarios(scenarios, FirstFitReconfiguration())
    assert (summary.total_scenarios, summary.feasible_count,
            summary.infeasible_count, summary.unknown_count) == (4, 2, 2, 0)
    assert summary.p_pot_lower == summary.p_pot_upper == pytest.approx(1 / 2)
    assert summary.p_pot_lower <= summary.p_pot_upper
    assert summary.p_unk == 0
    assert summary.p_act == pytest.approx(1 / 4)
    assert summary.mean_affected_recovery == pytest.approx(3 / 8)
    assert summary.mean_reconfig_time == pytest.approx(2)
    assert summary.mean_r_rec == pytest.approx(43 / 60)
    assert summary.mean_r_no == pytest.approx(7 / 12)
    assert summary.mean_delta_r == pytest.approx(2 / 15)
    unknown = evaluate_scenarios(scenarios, FirstFitReconfiguration(), feasibility_budget=0)
    assert (unknown.feasible_count, unknown.infeasible_count, unknown.unknown_count) == (0, 0, 4)
    assert (unknown.p_pot_lower, unknown.p_pot_upper, unknown.p_unk) == (0, 1, 1)
    assert unknown.mean_delta_r == summary.mean_delta_r


def test_tightening_only_deadline_changes_success_not_physical_resilience():
    scenarios = multi_disturbance_scenarios()
    base = evaluate_scenarios(scenarios, FirstFitReconfiguration())
    tight = evaluate_scenarios(tuple(replace(s, max_reconfig_time=1) for s in scenarios),
                               FirstFitReconfiguration())
    assert tight.p_act < base.p_act
    assert tight.mean_affected_recovery < base.mean_affected_recovery
    assert tight.mean_reconfig_time is None
    assert tight.mean_delta_r == base.mean_delta_r
    assert tight.mean_r_rec == base.mean_r_rec


def test_reducing_only_backup_capacity_decreases_actual_recovery():
    scenarios = multi_disturbance_scenarios()
    base = evaluate_scenarios(scenarios, FirstFitReconfiguration())
    reduced = tuple(replace(s, network=replace(s.network, resources=tuple(
        replace(resource, capacity=1) if resource.resource_id == "D4" else resource
        for resource in s.network.resources))) for s in scenarios)
    assert all(validate_configuration(s.network, s.initial_assignments).valid for s in reduced)
    low = evaluate_scenarios(reduced, FirstFitReconfiguration())
    assert low.p_act < base.p_act
    assert low.mean_affected_recovery == pytest.approx(1 / 8)
    assert low.mean_delta_r == pytest.approx(1 / 15)
    assert low.mean_r_no == base.mean_r_no
    assert scenario_feasibility(reduced[0].network.apply_disturbance(reduced[0].disturbance),
                                reduced[0].initial_assignments) == FeasibilityStatus.FEASIBLE


def test_summary_rejects_empty_or_unaffected_scenarios():
    with pytest.raises(ValueError):
        evaluate_scenarios((), FirstFitReconfiguration())
    scenario = multi_disturbance_scenarios()[0]
    unaffected = replace(scenario, disturbance=Disturbance(failed_resources=("D4",)))
    with pytest.raises(ValueError, match="no tasks were affected"):
        evaluate_scenarios((unaffected,), FirstFitReconfiguration())
