from itertools import product

import pytest

import ssw.feasibility as feasibility_module
from ssw.feasibility import FeasibilityStatus, find_feasible_configuration
from ssw.metrics import actual_reconfiguration_result, scenario_feasibility
from ssw.models import Assignment, Link, Network, Node, Resource, Task
from ssw.policies import FirstFitReconfiguration
from ssw.scenarios import small_scenario
from ssw.simulation import run_simulation
from ssw.validation import validate_configuration


def test_feasible_replacement_preserves_unaffected_task():
    scenario = small_scenario()
    failed = scenario.network.with_failed_resource(scenario.failed_resource_id)
    result = find_feasible_configuration(failed, scenario.initial_assignments)
    assert result.status == FeasibilityStatus.FEASIBLE
    assert validate_configuration(failed, result.assignments).valid
    assert next(a for a in result.assignments if a.task_id == "T2") == scenario.initial_assignments[1]


def test_insufficient_capacity_is_proven_infeasible_by_exhaustive_small_case(capacity_scenario):
    network, initial = capacity_scenario
    failed = network.with_failed_resource("S1")
    # 仅 2 个 S × 1 个 D × 1 个 A，共 2²=4 个联合绑定，逐一复核。
    all_configs = [
        (Assignment("T1", s1, "D", "A"), Assignment("T2", s2, "D", "A"))
        for s1, s2 in product(("S1", "S2"), repeat=2)
    ]
    assert len(all_configs) == 4
    assert all(not validate_configuration(failed, config).valid for config in all_configs)
    result = find_feasible_configuration(failed, initial)
    assert result.status == FeasibilityStatus.INFEASIBLE
    assert result.assignments is None
    assert find_feasible_configuration(failed, initial, budget=1).status == FeasibilityStatus.UNKNOWN
    assert find_feasible_configuration(failed, initial, budget=2).status == FeasibilityStatus.INFEASIBLE
    assert FirstFitReconfiguration().plan(failed, initial) is None


def test_budget_exhaustion_returns_unknown(capacity_scenario):
    network, initial = capacity_scenario
    result = find_feasible_configuration(network.with_failed_resource("S1"), initial, budget=0)
    assert result.status == FeasibilityStatus.UNKNOWN
    assert result.examined == 0


def test_policy_never_emits_illegal_configuration():
    scenario = small_scenario()
    failed = scenario.network.with_failed_resource("R_S1")
    plan = FirstFitReconfiguration().plan(failed, scenario.initial_assignments)
    assert plan is not None
    assert validate_configuration(failed, plan).valid
    assert plan[0].s == "R_S3"
    assert plan[1] == scenario.initial_assignments[1]


def test_feasible_network_can_exceed_first_fit_capability():
    network = Network(
        tuple(Node(f"N{i}") for i in range(1, 8)),
        (Resource("S1", "N1", "S"), Resource("D1", "N2", "D"),
         Resource("A1", "N3", "A"), Resource("S2", "N4", "S"),
         Resource("D2", "N5", "D"), Resource("A2", "N6", "A"),
         Resource("S3", "N7", "S")),
        (Link("N1", "N2"), Link("N2", "N3"),
         Link("N4", "N5"), Link("N5", "N6"),
         Link("N4", "N2"), Link("N7", "N5")),
        (Task("T1"), Task("T2")),
    )
    initial = (Assignment("T1", "S1", "D1", "A1"),
               Assignment("T2", "S2", "D2", "A2"))
    assert validate_configuration(network, initial).valid
    failed = network.with_failed_resource("S1")
    assert validate_configuration(failed, initial).task_valid == {"T1": False, "T2": True}
    # 穷举 3×2×2=12 种 T1 绑定：保留 T2 原配置时均不可行。
    t1_options = (Assignment("T1", s, d, a) for s, d, a in product(
        ("S1", "S2", "S3"), ("D1", "D2"), ("A1", "A2")
    ))
    assert all(not validate_configuration(failed, (candidate, initial[1])).valid
               for candidate in t1_options)
    moved = (Assignment("T1", "S2", "D1", "A1"),
             Assignment("T2", "S3", "D2", "A2"))
    assert validate_configuration(failed, moved).valid
    search = find_feasible_configuration(failed, initial)
    assert search.status == FeasibilityStatus.FEASIBLE
    assert search.assignments is not None
    assert search.assignments[1] != initial[1]
    assert scenario_feasibility(failed, initial) == FeasibilityStatus.FEASIBLE
    assert FirstFitReconfiguration().plan(failed, initial) is None
    run = run_simulation(network, initial, "S1", FirstFitReconfiguration())
    assert not actual_reconfiguration_result(run)
    assert run.final_assignments == initial


def test_lazy_candidates_respect_tiny_budget(monkeypatch: pytest.MonkeyPatch):
    # 20³=8000 种三元组；预算为零时不应构造任何候选 Assignment。
    resources = tuple(Resource(f"{kind}{i:02d}", "N", kind)
                      for kind in ("S", "D", "A") for i in range(20))
    network = Network((Node("N"),), resources, (), (Task("T"),))
    actual_assignment = Assignment
    created = 0

    def counting_assignment(*args):
        nonlocal created
        created += 1
        return actual_assignment(*args)

    monkeypatch.setattr(feasibility_module, "Assignment", counting_assignment)
    zero = find_feasible_configuration(network, budget=0)
    assert zero.status == FeasibilityStatus.UNKNOWN
    assert zero.examined == created == 0
    one = find_feasible_configuration(network, budget=1)
    assert one.status == FeasibilityStatus.FEASIBLE
    assert one.examined == created == 1
