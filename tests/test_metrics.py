import pytest

from ssw.feasibility import FeasibilityStatus
from ssw.metrics import (compare_runs, piecewise_constant_integral, quality,
                         resilience, scenario_feasibility)
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import small_scenario
from ssw.simulation import run_simulation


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
