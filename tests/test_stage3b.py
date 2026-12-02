"""连续多波次仿真、跨波指标及导出回归。"""

import csv
import json
from dataclasses import replace

import pytest

from ssw.feasibility import FeasibilityStatus
from ssw.indicators import _persistence, evaluate_multi_wave_scenario
from ssw.metrics import resilience
from ssw.models import Assignment, Disturbance, DisturbanceWave
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.reporting import run_and_save_multi_wave_comparison
from ssw.scenarios import (MultiWaveScenario, small_scenario,
                           stage3_benchmark_scenarios, stage3b_multi_wave_scenarios)
from ssw.simulation import (EventKind, MultiWaveSimulationResult, TimeSample,
                            run_multi_wave_simulation, run_simulation)
from ssw.validation import validate_configuration


@pytest.fixture(scope="module")
def fixed_cases():
    return stage3b_multi_wave_scenarios()


def _run(case, policy):
    return run_multi_wave_simulation(
        case.network, case.initial_assignments, case.waves, policy,
        horizon=case.horizon, decision_delay=case.decision_delay,
        transition_delay=case.transition_delay,
        max_reconfig_time=case.max_reconfig_time)


def test_single_wave_matches_existing_simulation_exactly():
    base = small_scenario()
    wave = DisturbanceWave(base.disturbance_time, base.disturbance)
    for policy in (NoReconfiguration(), FirstFitReconfiguration()):
        old = run_simulation(base.network, base.initial_assignments, base.disturbance,
                             policy, horizon=base.horizon,
                             disturbance_time=base.disturbance_time,
                             decision_delay=base.decision_delay,
                             transition_delay=base.transition_delay)
        new = run_multi_wave_simulation(
            base.network, base.initial_assignments, (wave,), policy,
            horizon=base.horizon, decision_delay=base.decision_delay,
            transition_delay=base.transition_delay)
        assert new.samples == old.samples
        assert new.final_assignments == old.final_assignments
        assert resilience(new) == resilience(old)
        assert new.post_wave_networks == (old.post_disturbance_network,)


@pytest.mark.parametrize("time", [True, -1, float("inf"), float("nan")])
def test_disturbance_wave_rejects_invalid_time(time):
    with pytest.raises(ValueError):
        DisturbanceWave(time, Disturbance(failed_resources=("D1",)))


def test_wave_and_sequence_validation(fixed_cases):
    with pytest.raises(ValueError):
        DisturbanceWave(0, Disturbance())
    with pytest.raises(TypeError):
        DisturbanceWave(0, "D1")
    case = fixed_cases[0]
    w1 = case.waves[0]
    for waves in ((), (w1, w1), (DisturbanceWave(13, w1.disturbance),)):
        with pytest.raises(ValueError):
            _run(replace(case, waves=waves), NoReconfiguration())
    with pytest.raises(TypeError):
        _run(replace(case, waves=("bad",)), NoReconfiguration())
    for parameter in ("horizon", "decision_delay", "transition_delay", "max_reconfig_time"):
        with pytest.raises(ValueError):
            _run(replace(case, **{parameter: True}), NoReconfiguration())


def test_m1_sequential_recovery_and_persistence(fixed_cases):
    for policy in (FirstFitReconfiguration(), PrioritySwapReconfiguration()):
        metric = evaluate_multi_wave_scenario(fixed_cases[0], policy)
        assert [wave.plan_status for wave in metric.waves] == ["ACTIVATED", "ACTIVATED"]
        assert [wave.wave_affected_recovery for wave in metric.waves] == [1, 1]
        assert [wave.wave_reconfig_time for wave in metric.waves] == [2, 2]
        assert metric.cancelled_plan_count == 0
        assert metric.reconfig_persistence_ratio == 1
        assert metric.persistence_sample_count == 1
        assert metric.final_quality == 1


def test_m2_cancels_inflight_and_replans_without_newly_affected(fixed_cases):
    case = fixed_cases[1]
    metric = evaluate_multi_wave_scenario(case, PrioritySwapReconfiguration())
    first, second = metric.waves
    assert metric.cancelled_plan_count == 1
    assert first.plan_status == "CANCELLED" and first.cancelled_time == 1.5
    assert second.preempted_previous_wave == 1
    assert second.newly_affected_task_ids == ()
    assert second.unsatisfied_task_ids == ("T1",)
    assert second.plan_status == "ACTIVATED"
    assert second.activation_time == 3.5
    assert second.wave_affected_recovery == 1
    assert second.wave_full_recovery is True
    assert second.wave_reconfig_time == 2
    assert not any(sample.kind == EventKind.ACTIVATION and sample.time == 2
                   for sample in metric.reconfig_result.samples)
    assert all("D5" not in assignment.resource_ids
               for sample in metric.reconfig_result.samples
               if sample.kind == EventKind.ACTIVATION
               for assignment in sample.assignments)
    first_fit = evaluate_multi_wave_scenario(case, FirstFitReconfiguration())
    assert first_fit.cancelled_plan_count == 1
    assert all(validate_configuration(first_fit.reconfig_result.post_wave_networks[-1],
                                      sample.assignments).consistent
               for sample in first_fit.reconfig_result.samples
               if sample.kind == EventKind.ACTIVATION)


class _MoveHealthyAhead:
    """测试专用固定方案：修 T4，同时提前迁走健康 T2。"""

    def plan(self, network, current):
        by_task = {assignment.task_id: assignment for assignment in current}
        by_task["T2"] = Assignment("T2", "S5", "D2", "A2")
        by_task["T4"] = Assignment("T4", "S4", "D3", "A4")
        return tuple(by_task[tid] for tid in sorted(by_task))


def _healthy_move_case(second_time=1.5):
    base = stage3_benchmark_scenarios()[0]
    return MultiWaveScenario(
        base.network, base.initial_assignments,
        (DisturbanceWave(0, Disturbance(failed_resources=("D4",))),
         DisturbanceWave(second_time, Disturbance(failed_resources=("S2",)))),
        name="test_保留在途方案")


def test_new_damage_to_old_healthy_binding_keeps_valid_pending_plan():
    result = _run(_healthy_move_case(), _MoveHealthyAhead())
    assert result.wave_records[1].newly_affected_task_ids == ("T2",)
    assert result.wave_records[0].plan_status == "ACTIVATED"
    assert not any(sample.kind == EventKind.CANCELLED for sample in result.samples)
    activation = next(sample for sample in result.samples
                      if sample.kind == EventKind.ACTIVATION)
    assert activation.time == 2
    assert validate_configuration(result.final_network, activation.assignments).valid


def test_equal_timestamp_damage_rechecks_before_old_activation(fixed_cases):
    broken = replace(fixed_cases[1], waves=(fixed_cases[1].waves[0],
                                            DisturbanceWave(2, Disturbance(failed_resources=("D5",)))))
    result = _run(broken, PrioritySwapReconfiguration())
    at_two = [sample.kind for sample in result.samples if sample.time == 2]
    assert at_two[:2] == [EventKind.DISTURBANCE, EventKind.CANCELLED]
    assert result.wave_records[0].plan_status == "CANCELLED"
    assert not any(sample.kind == EventKind.ACTIVATION and sample.time == 2
                   for sample in result.samples)

    retained = _run(_healthy_move_case(2), _MoveHealthyAhead())
    at_two = [sample.kind for sample in retained.samples if sample.time == 2]
    assert at_two == [EventKind.DISTURBANCE, EventKind.ACTIVATION]
    assert retained.wave_records[0].plan_status == "ACTIVATED"
    assert retained.wave_records[1].wave_affected_recovery == 1


def test_cancellation_before_decision_does_not_record_future_decision(fixed_cases):
    case = replace(fixed_cases[1], waves=(fixed_cases[1].waves[0],
                                           DisturbanceWave(0.5, Disturbance(failed_resources=("D5",)))))
    result = _run(case, PrioritySwapReconfiguration())
    assert result.wave_records[0].plan_status == "CANCELLED"
    assert result.wave_records[0].decision_time is None
    assert result.wave_records[0].cancelled_time == 0.5
    assert not any(sample.kind == EventKind.DECISION and sample.time == 1
                   for sample in result.samples)


def test_zero_delay_and_outside_horizon():
    base = small_scenario()
    case = MultiWaveScenario(base.network, base.initial_assignments,
                             (DisturbanceWave(0, base.disturbance),),
                             decision_delay=0, transition_delay=0)
    result = _run(case, FirstFitReconfiguration())
    assert [sample.kind for sample in result.samples] == [
        EventKind.INITIAL, EventKind.DISTURBANCE,
        EventKind.DECISION, EventKind.ACTIVATION]
    assert all(sample.time == 0 for sample in result.samples)
    late = _run(replace(case, horizon=1, decision_delay=1, transition_delay=1),
                FirstFitReconfiguration())
    assert late.wave_records[0].plan_status == "OUTSIDE_HORIZON"
    assert late.wave_records[0].wave_reconfig_time is None


def test_m3_partial_assignment_can_be_repaired_again(fixed_cases):
    metric = evaluate_multi_wave_scenario(fixed_cases[2], FirstFitReconfiguration())
    result = metric.reconfig_result
    first_activation, second_activation = [sample for sample in result.samples
                                           if sample.kind == EventKind.ACTIVATION]
    assert "T4" not in {assignment.task_id for assignment in first_activation.assignments}
    assert metric.waves[1].unsatisfied_task_ids == ("T1", "T4")
    assert second_activation.task_satisfaction["T1"] == 1
    assert second_activation.task_satisfaction["T2"] == 1
    assert {assignment.task_id for assignment in second_activation.assignments} == {"T1", "T2", "T3"}


def test_m4_feasibility_cliff_and_persistence(fixed_cases):
    no = evaluate_multi_wave_scenario(fixed_cases[3], NoReconfiguration())
    first = evaluate_multi_wave_scenario(fixed_cases[3], FirstFitReconfiguration())
    swap = evaluate_multi_wave_scenario(fixed_cases[3], PrioritySwapReconfiguration())
    expected = [FeasibilityStatus.FEASIBLE, FeasibilityStatus.FEASIBLE,
                FeasibilityStatus.INFEASIBLE]
    for metric in (no, first, swap):
        assert [wave.post_wave_feasibility for wave in metric.waves] == expected
    assert no.reconfig_persistence_ratio is None and no.persistence_sample_count == 0
    assert first.reconfig_persistence_ratio == 0 and first.persistence_sample_count == 1
    assert swap.reconfig_persistence_ratio == pytest.approx(1 / 6)
    assert swap.persistence_sample_count == 2


def test_persistence_skips_activation_superseded_before_next_wave():
    base = small_scenario()
    initial = base.initial_assignments
    first = (Assignment("T1", "R_S3", "R_D1", "R_A1"), initial[1])
    second = (Assignment("T1", "R_S3", "R_D3", "R_A3"), initial[1])
    samples = (
        TimeSample(0, EventKind.DISTURBANCE, 0.5, {"T1": 0, "T2": 1}, initial),
        TimeSample(1, EventKind.ACTIVATION, 1, {"T1": 1, "T2": 1}, first),
        TimeSample(2, EventKind.ACTIVATION, 1, {"T1": 1, "T2": 1}, second),
        TimeSample(3, EventKind.DISTURBANCE, 0.5, {"T1": 0, "T2": 1}, second),
    )
    result = MultiWaveSimulationResult(base.network, base.network, (), initial, (),
                                       4, samples, ())
    assert _persistence(result) == (0.0, 1)


def test_no_unsatisfied_wave_has_null_recovery():
    base = stage3_benchmark_scenarios()[0]
    case = MultiWaveScenario(
        base.network, base.initial_assignments,
        (DisturbanceWave(0, Disturbance(failed_resources=("D1",))),
         DisturbanceWave(5, Disturbance(failed_resources=("S5",)))))
    result = _run(case, FirstFitReconfiguration())
    second = result.wave_records[1]
    assert second.unsatisfied_task_ids == ()
    assert (second.wave_affected_recovery, second.wave_full_recovery,
            second.wave_reconfig_time) == (None, None, None)


def test_negative_delta_is_preserved():
    base = stage3_benchmark_scenarios()[0]
    case = MultiWaveScenario(
        base.network, base.initial_assignments,
        (DisturbanceWave(0, Disturbance(failed_resources=("S2",))),
         DisturbanceWave(3, Disturbance(failed_resources=("A5",)))))

    class FragilePlan:
        def plan(self, network, current):
            if any(assignment.a == "A5" for assignment in current):
                return None
            by_task = {assignment.task_id: assignment for assignment in current}
            by_task["T2"] = Assignment("T2", "S5", "D2", "A2")
            by_task["T4"] = Assignment("T4", "S4", "D4", "A5")
            return tuple(by_task[tid] for tid in sorted(by_task))

    metric = evaluate_multi_wave_scenario(case, FragilePlan())
    assert metric.delta_r < 0
    assert metric.r_rec < metric.r_no


def test_multi_wave_determinism_ignores_outer_timing(fixed_cases):
    case = fixed_cases[1]
    first = _run(case, PrioritySwapReconfiguration())
    evaluate_multi_wave_scenario(case, PrioritySwapReconfiguration())
    second = _run(case, PrioritySwapReconfiguration())
    assert first == second


def test_multi_wave_exports_plots_and_reuse(tmp_path, monkeypatch, fixed_cases):
    from ssw import indicators

    original_find = indicators.find_feasible_configuration
    original_run = indicators.run_multi_wave_simulation
    counts = {"feasibility": 0, "baseline": 0}

    def counted_find(*args, **kwargs):
        counts["feasibility"] += 1
        return original_find(*args, **kwargs)

    def counted_run(network, initial, waves, policy, **kwargs):
        if isinstance(policy, indicators._TimedPolicy) and type(policy.policy) is NoReconfiguration:
            counts["baseline"] += 1
        return original_run(network, initial, waves, policy, **kwargs)

    monkeypatch.setattr(indicators, "find_feasible_configuration", counted_find)
    monkeypatch.setattr(indicators, "run_multi_wave_simulation", counted_run)
    saved = run_and_save_multi_wave_comparison(
        fixed_cases, (NoReconfiguration(), FirstFitReconfiguration(),
                      PrioritySwapReconfiguration()), output_root=tmp_path)
    assert counts == {"feasibility": 9, "baseline": 4}
    assert len(saved.files) == 6
    assert all(path.is_file() and path.stat().st_size for path in saved.files.values())
    assert len(saved.figures) == 4
    assert all(path.stat().st_size for path in saved.figures)
    meta = json.loads(saved.files["run_meta.json"].read_text(encoding="utf-8"))
    assert meta["mode"] == "multi_wave" and len(meta["figures"]) == 4
    with saved.files["multi_wave_metrics.csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert rows[0]["reconfig_persistence_ratio"] == ""
    with saved.files["multi_wave_waves.csv"].open(encoding="utf-8-sig", newline="") as stream:
        waves = list(csv.DictReader(stream))
    assert len(waves) == 27
    assert {"newly_affected_task_ids", "unsatisfied_task_ids", "post_wave_feasibility",
            "plan_status"} <= set(waves[0])
    with saved.files["multi_wave_timelines.csv"].open(encoding="utf-8-sig", newline="") as stream:
        timeline = list(csv.DictReader(stream))
    assert any(row["event"] == "cancelled" for row in timeline)
    assert any(row["event"] == "horizon" for row in timeline)


def test_multi_wave_export_errors_and_plot_fallback(tmp_path, monkeypatch, fixed_cases):
    bad = replace(fixed_cases[0], waves=(DisturbanceWave(0, Disturbance(failed_resources=("X",))),))
    root = tmp_path / "failed"
    with pytest.raises(ValueError):
        run_and_save_multi_wave_comparison((bad,), (NoReconfiguration(),), output_root=root)
    assert not root.exists()
    no_plot = run_and_save_multi_wave_comparison(
        fixed_cases[:1], (NoReconfiguration(),), output_root=tmp_path / "no_plot", plot=False)
    assert not no_plot.figures and no_plot.warnings
    monkeypatch.setattr("ssw.reporting.importlib.util.find_spec", lambda name: None)
    missing = run_and_save_multi_wave_comparison(
        fixed_cases[:1], (NoReconfiguration(),), output_root=tmp_path / "missing", plot=True)
    assert not missing.figures and "matplotlib" in missing.warnings[0]
