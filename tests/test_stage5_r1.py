"""第 1A 步：NC2 上界、冻结证据与 B4 区间。"""

from dataclasses import replace
from itertools import product
from random import Random

import pytest
import ssw.indicators as indicator_module

from ssw.feasibility import (FeasibilityResult, FeasibilityStatus,
                             NecessaryConditionResult, check_necessary_conditions,
                             find_feasible_configuration, fuse_feasibility_evidence)
from ssw.indicators import (compare_realization_intervals,
                            evaluate_policies_with_evidence)
from ssw.models import (Assignment, Disturbance, DisturbanceWave, Link, Network,
                        Node, Resource, Task)
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.scenarios import Scenario, small_scenario
from ssw.simulation import EventKind, run_multi_wave_simulation
from ssw.validation import validate_configuration


def _brute_feasible(network: Network) -> bool:
    by_type = {kind: [resource.resource_id for resource in network.resources
                      if resource.function_type == kind]
               for kind in ("S", "D", "A")}
    choices = [tuple(Assignment(task.task_id, s, d, a)
                     for s, d, a in product(*(by_type[k] for k in ("S", "D", "A"))))
               for task in network.tasks]
    return any(validate_configuration(network, configuration).valid
               for configuration in product(*choices))


def test_nc2_has_no_false_negative_against_exhaustive_small_networks():
    rng = Random(2026)
    for _ in range(45):
        nodes = tuple(Node(f"N{i}") for i in range(3))
        resources = tuple(Resource(f"{kind}{i}", f"N{rng.randrange(3)}", kind,
                                   rng.randrange(1, 5))
                          for kind in ("S", "D", "A") for i in range(2))
        links = tuple(Link(f"N{i}", f"N{j}", rng.choice((True, False)))
                      for i in range(3) for j in range(3) if i != j)
        tasks = tuple(Task(f"T{i}", demand=rng.randrange(1, 4))
                      for i in range(rng.randrange(1, 4)))
        initial = Network(nodes, resources, links, tasks)
        failure_kind = rng.randrange(4)
        failed_link = rng.choice(links)
        disturbance = (
            Disturbance(failed_resources=(rng.choice(resources).resource_id,))
            if failure_kind == 0 else
            Disturbance(failed_nodes=(rng.choice(nodes).node_id,))
            if failure_kind == 1 else
            Disturbance(failed_links=((failed_link.source, failed_link.target),))
            if failure_kind == 2 else Disturbance())
        disturbed = initial.apply_disturbance(disturbance)
        truth = _brute_feasible(disturbed)
        nc = check_necessary_conditions(disturbed)
        assert nc.feasible_possible or not truth
        if not nc.feasible_possible:
            assert all(part in nc.reason for part in
                       ("theta=", "function=", "available_capacity=", "demand="))


def test_nc2_is_not_sufficient_for_heterogeneous_bin_packing():
    network = Network((Node("N"),),
                      tuple(Resource(f"{kind}{i}", "N", kind, 4)
                            for kind in ("S", "D", "A") for i in range(2)),
                      (), tuple(Task(f"T{i}", demand=demand)
                                 for i, demand in enumerate((3, 3, 2))))
    assert check_necessary_conditions(network).feasible_possible
    assert not _brute_feasible(network)
    assert find_feasible_configuration(network, budget=1000).status == FeasibilityStatus.INFEASIBLE


def test_nc2_uses_directed_single_hops_and_same_node_collaboration():
    nodes = tuple(Node(f"N{i}") for i in range(5))
    resources = (Resource("S", "N0", "S"), Resource("D", "N2", "D"),
                 Resource("A", "N4", "A"))
    network = Network(nodes, resources,
                      tuple(Link(f"N{i}", f"N{i + 1}") for i in range(4)),
                      (Task("T"),))
    assert not check_necessary_conditions(network).feasible_possible
    co_located = Network((Node("N"),),
                         (Resource("S", "N", "S"), Resource("D", "N", "D"),
                          Resource("A", "N", "A")), (), (Task("T"),))
    assert check_necessary_conditions(co_located).feasible_possible


def test_conflicting_strict_proof_and_verified_witness_raise():
    scenario = small_scenario()
    disturbed = scenario.network.apply_disturbance(scenario.disturbance)
    solution = find_feasible_configuration(disturbed, budget=1000).assignments
    assert solution is not None
    impossible = FeasibilityResult(FeasibilityStatus.INFEASIBLE, None, 7)
    with pytest.raises(AssertionError):
        fuse_feasibility_evidence(disturbed, impossible, (solution,))
    with pytest.raises(AssertionError):
        fuse_feasibility_evidence(disturbed,
                                  FeasibilityResult(FeasibilityStatus.UNKNOWN, None, 0),
                                  (solution,), nc_result=NecessaryConditionResult(False, "proof"))
    fused = fuse_feasibility_evidence(
        disturbed, FeasibilityResult(FeasibilityStatus.UNKNOWN, None, 0),
        (None, (), scenario.initial_assignments, solution))
    assert fused.status == FeasibilityStatus.FEASIBLE
    assert fused.sources == ("VERIFIED_WITNESS",)
    found = find_feasible_configuration(disturbed, budget=1000)
    combined = fuse_feasibility_evidence(disturbed, found, (solution,))
    assert combined.sources == ("EXACT_SEARCH", "VERIFIED_WITNESS")
    unavailable = scenario.network.apply_disturbance(Disturbance(
        failed_resources=tuple(resource.resource_id for resource in scenario.network.resources
                               if resource.function_type == "S")))
    both_proofs = fuse_feasibility_evidence(
        unavailable, FeasibilityResult(FeasibilityStatus.INFEASIBLE, None, 3),
        nc_result=check_necessary_conditions(unavailable))
    assert both_proofs.sources == ("EXACT_SEARCH", "NECESSARY_CONDITION_CAPACITY")


def test_policy_plan_called_once_and_late_valid_plan_is_witness(monkeypatch):
    scenario = replace(small_scenario(), max_reconfig_time=1.0)
    calls = []
    original = FirstFitReconfiguration.plan

    def counted(self, network, current):
        calls.append(network)
        return original(self, network, current)

    monkeypatch.setattr(FirstFitReconfiguration, "plan", counted)
    policy = FirstFitReconfiguration()
    evaluated = evaluate_policies_with_evidence((scenario,), (policy,),
                                                feasibility_budget=0)
    assert len(calls) == 1
    assert evaluated.shared.raw_p_unk == 1.0
    assert evaluated.shared.p_pot_low == 1.0
    assert evaluated.shared.evidence[0].sources == ("VERIFIED_WITNESS",)
    assert evaluated.reports[0].base_report.scenarios[0].actual_success is False
    assert evaluated.reports[0].realization_rate_low == 0.0


def test_frozen_cross_policy_evidence_and_monotone_witness_pool():
    scenario = small_scenario()
    no_only = evaluate_policies_with_evidence((scenario,), (NoReconfiguration(),),
                                              feasibility_budget=0)
    combined = evaluate_policies_with_evidence(
        (scenario,), (NoReconfiguration(), FirstFitReconfiguration(),
                      PrioritySwapReconfiguration()), feasibility_budget=0)
    assert no_only.shared.p_pot_low == 0.0
    assert no_only.shared.p_unk == 1.0
    assert combined.shared.p_pot_low == 1.0
    assert combined.shared.p_unk == 0.0
    assert combined.shared.feasible_by_witness_only == 1
    assert len({(report.p_pot_low, report.p_pot_upper, report.p_unk)
                for report in combined.reports}) == 1
    assert all(report.shared is combined.shared for report in combined.reports)
    assert combined.shared.p_pot_low >= no_only.shared.p_pot_low
    assert combined.shared.p_unk <= no_only.shared.p_unk


def test_shared_evaluation_runs_one_search_nc_and_baseline_per_scenario(monkeypatch):
    counts = {"search": 0, "nc": 0, "sim": []}
    original_search = indicator_module.find_feasible_configuration
    original_nc = indicator_module.check_necessary_conditions
    original_sim = indicator_module.run_simulation

    def search(*args, **kwargs):
        counts["search"] += 1
        return original_search(*args, **kwargs)

    def nc(*args, **kwargs):
        counts["nc"] += 1
        return original_nc(*args, **kwargs)

    def simulate(*args, **kwargs):
        counts["sim"].append(type(args[3].policy).__name__)
        return original_sim(*args, **kwargs)

    monkeypatch.setattr(indicator_module, "find_feasible_configuration", search)
    monkeypatch.setattr(indicator_module, "check_necessary_conditions", nc)
    monkeypatch.setattr(indicator_module, "run_simulation", simulate)
    scenario = small_scenario()
    evaluate_policies_with_evidence(
        (scenario, replace(scenario, name="second")),
        (NoReconfiguration(), FirstFitReconfiguration(),
         PrioritySwapReconfiguration()), feasibility_budget=0)
    assert counts["search"] == 2
    assert counts["nc"] == 2
    assert counts["sim"].count("NoReconfiguration") == 2
    assert counts["sim"].count("FirstFitReconfiguration") == 2
    assert counts["sim"].count("PrioritySwapReconfiguration") == 2


def test_b4_interval_four_boundaries_and_comparison():
    scenario = small_scenario()
    impossible = replace(scenario, disturbance=Disturbance(
        failed_resources=tuple(resource.resource_id for resource in scenario.network.resources
                               if resource.function_type == "S")),
        failed_resource_id=None)
    no = NoReconfiguration()
    f0u0 = evaluate_policies_with_evidence((impossible,), (no,), feasibility_budget=0)
    f0u1 = evaluate_policies_with_evidence((scenario,), (no,), feasibility_budget=0)
    assert (f0u0.shared.p_pot_low, f0u0.shared.p_unk) == (0.0, 0.0)
    assert (f0u1.shared.p_pot_low, f0u1.shared.p_unk) == (0.0, 1.0)
    assert (f0u0.reports[0].realization_rate_low,
            f0u0.reports[0].realization_rate_upper) == (None, None)
    assert (f0u1.reports[0].realization_rate_low,
            f0u1.reports[0].realization_rate_upper) == (None, None)

    f1u0 = evaluate_policies_with_evidence(
        (scenario,), (FirstFitReconfiguration(),), feasibility_budget=0)
    assert (f1u0.reports[0].realization_rate_low,
            f1u0.reports[0].realization_rate_upper) == (1.0, 1.0)

    second_network = Network(scenario.network.nodes + (Node("EXTRA"),),
                             scenario.network.resources, scenario.network.links,
                             scenario.network.tasks)
    second = replace(scenario, network=second_network, name="unknown")

    class OneWitness:
        def plan(self, network, current):
            return ((replace(current[0], s="R_S3"), current[1])
                    if len(network.nodes) == 8 else None)

    f1u1 = evaluate_policies_with_evidence((scenario, second), (OneWitness(),),
                                           feasibility_budget=0)
    assert (f1u1.shared.p_pot_low, f1u1.shared.p_unk) == (0.5, 0.5)
    assert (f1u1.reports[0].realization_rate_low,
            f1u1.reports[0].realization_rate_upper) == (0.5, 1.0)
    assert compare_realization_intervals(None, None, 0.2, 0.3) == "UNDEFINED"
    assert compare_realization_intervals(0.6, 0.9, 0.1, 0.5) == "A_DOMINATES"
    assert compare_realization_intervals(0.1, 0.4, 0.5, 0.8) == "B_DOMINATES"
    assert compare_realization_intervals(0.4, 0.6, 0.6, 0.8) == "INCONCLUSIVE_OVERLAP"


def test_multiwave_witness_checked_against_its_own_post_wave_snapshot():
    scenario = small_scenario()
    waves = (DisturbanceWave(0.0, scenario.disturbance),
             DisturbanceWave(4.0, Disturbance(failed_resources=("R_S3",))))
    result = run_multi_wave_simulation(scenario.network, scenario.initial_assignments,
                                       waves, FirstFitReconfiguration(), horizon=10.0)
    first_plan = next(sample.assignments for sample in result.samples
                      if sample.kind == EventKind.ACTIVATION and sample.time < 4.0)
    assert validate_configuration(result.post_wave_networks[0], first_plan).valid
    assert not validate_configuration(result.post_wave_networks[1], first_plan).valid
    fused = fuse_feasibility_evidence(
        result.post_wave_networks[1],
        FeasibilityResult(FeasibilityStatus.UNKNOWN, None, 0), (first_plan,))
    assert "VERIFIED_WITNESS" not in fused.sources
    assert fused.status == FeasibilityStatus.UNKNOWN
