import pytest

from ssw.feasibility import FeasibilityStatus
from ssw.metrics import (compare_runs, piecewise_constant_integral, quality,
                         reconfiguration_time, resilience, scenario_feasibility)
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import small_scenario
from ssw.simulation import EventKind, run_simulation


def test_piecewise_constant_integral_uses_event_intervals():
    assert piecewise_constant_integral([(0, 1), (0, 0.5), (2, 1)], 10) == 9.0
    assert piecewise_constant_integral([(0, 0.5)], 10) == 5.0
    with pytest.raises(ValueError):
        piecewise_constant_integral([(2, 1), (1, 0)], 10)


def test_two_second_reconfiguration_yields_delta_point_four():
    scenario = small_scenario()
    kwargs = dict(horizon=10, decision_delay=1, transition_delay=1)
    rec = run_simulation(scenario.network, scenario.initial_assignments, scenario.failed_resource_id,
                         FirstFitReconfiguration(), **kwargs)
    no = run_simulation(scenario.network, scenario.initial_assignments, scenario.failed_resource_id,
                        NoReconfiguration(), **kwargs)
    assert quality(scenario.network, scenario.initial_assignments).value == 1.0
    assert scenario_feasibility(rec.post_disturbance_network, scenario.initial_assignments) == FeasibilityStatus.FEASIBLE
    assert resilience(rec) == pytest.approx(0.9)
    assert resilience(no) == pytest.approx(0.5)
    comparison = compare_runs(rec, no)
    assert comparison.r_rec == pytest.approx(0.9)
    assert comparison.r_no == pytest.approx(0.5)
    assert comparison.delta_r == pytest.approx(0.4)


def test_same_final_recovery_but_different_reconfiguration_times():
    scenario = small_scenario()
    no = run_simulation(scenario.network, scenario.initial_assignments,
                        scenario.failed_resource_id, NoReconfiguration(), horizon=10)
    fast = run_simulation(scenario.network, scenario.initial_assignments,
                          scenario.failed_resource_id, FirstFitReconfiguration(),
                          horizon=10, decision_delay=1, transition_delay=1)
    slow = run_simulation(scenario.network, scenario.initial_assignments,
                          scenario.failed_resource_id, FirstFitReconfiguration(),
                          horizon=10, decision_delay=1, transition_delay=4)
    assert fast.final_assignments == slow.final_assignments
    assert fast.samples[-1].task_satisfaction == slow.samples[-1].task_satisfaction == {"T1": 1, "T2": 1}
    assert reconfiguration_time(fast) == 2
    assert reconfiguration_time(slow) == 5
    assert [(s.time, s.q) for s in fast.samples if s.kind != EventKind.INITIAL] == [
        (0, 0.5), (1, 0.5), (2, 1.0)
    ]
    assert [(s.time, s.q) for s in slow.samples if s.kind != EventKind.INITIAL] == [
        (0, 0.5), (1, 0.5), (5, 1.0)
    ]
    assert fast.samples[2].assignments == slow.samples[2].assignments == scenario.initial_assignments
    fast_comparison = compare_runs(fast, no)
    slow_comparison = compare_runs(slow, no)
    assert (fast_comparison.r_rec, fast_comparison.r_no, fast_comparison.delta_r) == pytest.approx((0.9, 0.5, 0.4))
    assert (slow_comparison.r_rec, slow_comparison.r_no, slow_comparison.delta_r) == pytest.approx((0.75, 0.5, 0.25))
    assert piecewise_constant_integral(((s.time, s.q) for s in slow.samples), 10) == pytest.approx(7.5)
