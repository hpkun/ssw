from itertools import product

from ssw.feasibility import FeasibilityStatus, find_feasible_configuration
from ssw.models import Assignment
from ssw.policies import FirstFitReconfiguration
from ssw.scenarios import small_scenario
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
