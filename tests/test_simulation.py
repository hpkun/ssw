import pytest

from ssw.metrics import actual_reconfiguration_result, quality, reconfiguration_time
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import small_scenario
from ssw.simulation import EventKind, run_simulation


def runs():
    scenario = small_scenario()
    kwargs = dict(horizon=scenario.horizon, disturbance_time=scenario.disturbance_time,
                  decision_delay=scenario.decision_delay, transition_delay=scenario.transition_delay)
    rec = run_simulation(scenario.network, scenario.initial_assignments, scenario.failed_resource_id,
                         FirstFitReconfiguration(), **kwargs)
    no = run_simulation(scenario.network, scenario.initial_assignments, scenario.failed_resource_id,
                        NoReconfiguration(), **kwargs)
    return scenario, rec, no


def test_disturbance_decision_activation_are_separate_and_recovery_waits():
    _, rec, no = runs()
    assert [(s.kind, s.time, s.q) for s in rec.samples] == [
        (EventKind.INITIAL, 0.0, 1.0),
        (EventKind.DISTURBANCE, 0.0, 0.5),
        (EventKind.DECISION, 1.0, 0.5),
        (EventKind.ACTIVATION, 2.0, 1.0),
    ]
    assert rec.samples[2].assignments == rec.initial_assignments
    assert [(s.kind, s.q) for s in no.samples] == [(EventKind.INITIAL, 1.0), (EventKind.DISTURBANCE, 0.5)]
    assert actual_reconfiguration_result(rec)
    assert not actual_reconfiguration_result(no)
    assert reconfiguration_time(rec) == 2.0
    assert reconfiguration_time(no) is None


def test_control_runs_are_independent_and_original_state_is_unchanged():
    scenario, rec, no = runs()
    assert rec.final_assignments != no.final_assignments
    assert no.final_assignments == scenario.initial_assignments
    assert scenario.network.resources[0].available
    assert not rec.post_disturbance_network.resources[0].available
    assert quality(scenario.network, scenario.initial_assignments).value == 1.0
    assert rec.samples[1].task_satisfaction is not no.samples[1].task_satisfaction
    with pytest.raises(TypeError):
        rec.samples[1].task_satisfaction["T1"] = 99
    assert rec.samples[1].task_satisfaction["T1"] == 0
    assert no.samples[1].task_satisfaction["T1"] == 0


def test_fixed_inputs_repeat_identically():
    _, first, _ = runs()
    _, second, _ = runs()
    assert first == second


def test_activation_outside_horizon_cannot_restore():
    scenario = small_scenario()
    result = run_simulation(scenario.network, scenario.initial_assignments, scenario.failed_resource_id,
                            FirstFitReconfiguration(), horizon=1.5, decision_delay=1, transition_delay=1)
    assert result.final_assignments == scenario.initial_assignments
    assert not actual_reconfiguration_result(result)
