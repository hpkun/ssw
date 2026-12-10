"""技术审查发现的配对输入错误及独立数值边界。"""

from dataclasses import replace

import pytest

from ssw.comprehensive_eval import (INDICATOR_CODES, aggregate_indices,
                                    evaluate_batch_comprehensive,
                                    evaluate_run_comprehensive)
from ssw.metrics import compare_runs, resilience
from ssw.models import Disturbance, DisturbanceWave
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import (multi_disturbance_scenarios, small_scenario,
                           stage3b_multi_wave_scenarios)
from ssw.simulation import EventKind, run_multi_wave_simulation, run_simulation


def test_comprehensive_pair_rejects_different_single_wave_damage():
    case = small_scenario()
    active = run_simulation(case.network, case.initial_assignments,
                            Disturbance(failed_resources=("R_S1",)),
                            NoReconfiguration())
    unrelated = run_simulation(case.network, case.initial_assignments,
                               Disturbance(failed_resources=("R_S2",)),
                               NoReconfiguration())
    with pytest.raises(ValueError, match="paired runs"):
        evaluate_run_comprehensive(active, unrelated)


def test_comprehensive_pair_rejects_different_recovery_deadlines():
    case = small_scenario()
    result = run_simulation(case.network, case.initial_assignments,
                            case.disturbance, NoReconfiguration(),
                            max_reconfig_time=3.0)
    with pytest.raises(ValueError, match="paired runs"):
        evaluate_run_comprehensive(result, replace(result, max_reconfig_time=5.0))


def test_comprehensive_pair_rejects_different_multiwave_sequences():
    case = stage3b_multi_wave_scenarios()[0]
    left = run_multi_wave_simulation(case.network, case.initial_assignments,
                                     case.waves, NoReconfiguration(),
                                     horizon=case.horizon)
    alternate_waves = (replace(case.waves[0], time=case.waves[0].time + .5),
                       *case.waves[1:])
    right = run_multi_wave_simulation(case.network, case.initial_assignments,
                                      alternate_waves, NoReconfiguration(),
                                      horizon=case.horizon)
    with pytest.raises(ValueError, match="paired runs"):
        evaluate_run_comprehensive(left, right)


def test_legacy_comparison_rejects_distinct_causes_with_same_terminal_state():
    case = small_scenario()
    disabled = replace(case.network, resources=tuple(
        replace(resource, available=False)
        if resource.resource_id in ("R_S4", "R_D4") else resource
        for resource in case.network.resources))
    a = run_simulation(disabled, case.initial_assignments,
                       Disturbance(failed_resources=("R_S4",)),
                       NoReconfiguration())
    b = run_simulation(disabled, case.initial_assignments,
                       Disturbance(failed_resources=("R_D4",)),
                       NoReconfiguration())
    assert a.post_disturbance_network == b.post_disturbance_network
    with pytest.raises(ValueError, match="share initial state"):
        compare_runs(a, b)


def test_x41_counts_three_removed_slots_in_partial_activation():
    case = multi_disturbance_scenarios()[3]
    run = evaluate_batch_comprehensive((case,),
                                       (FirstFitReconfiguration(),)).runs[0]
    # T1 从失效 D1 改绑 D2：1 槽；T2 未恢复并解除 S/D/A 旧绑定：3 槽。
    assert [a.task_id for a in run.result.final_assignments] == ["T1", "T3"]
    assert run.activation_count == 1
    assert run.raw_mean_changed_slots == 4
    assert run.indicators["X41"] == pytest.approx(1 - 4 / 9)


def test_weighted_quality_and_event_integral_match_manual_intervals():
    case = small_scenario()
    weighted = replace(case.network, tasks=(replace(case.network.tasks[0], weight=3),
                                            replace(case.network.tasks[1], weight=1)))
    kwargs = dict(disturbance_time=1, decision_delay=1, transition_delay=2,
                  horizon=10)
    recovered = run_simulation(weighted, case.initial_assignments,
                               case.disturbance, FirstFitReconfiguration(), **kwargs)
    baseline = run_simulation(weighted, case.initial_assignments,
                              case.disturbance, NoReconfiguration(), **kwargs)
    assert [(s.time, s.kind, s.q) for s in recovered.samples] == [
        (0, EventKind.INITIAL, 1),
        (1, EventKind.DISTURBANCE, .25),
        (2, EventKind.DECISION, .25),
        (4, EventKind.ACTIVATION, 1),
    ]
    for sample in (*recovered.samples, *baseline.samples):
        manual_q = (3*sample.task_satisfaction["T1"]
                    + sample.task_satisfaction["T2"])/4
        assert sample.q == manual_q
    assert resilience(recovered) == pytest.approx((1+.25*3+6)/10)
    assert resilience(baseline) == pytest.approx((1+.25*9)/10)
    assert compare_runs(recovered, baseline).delta_r == pytest.approx(.45)


def test_equal_time_second_wave_cancels_inflight_plan_before_activation():
    case = small_scenario()
    waves = (DisturbanceWave(0, case.disturbance),
             DisturbanceWave(2, Disturbance(failed_resources=("R_S3", "R_S4"))))
    run = run_multi_wave_simulation(case.network, case.initial_assignments,
                                    waves, FirstFitReconfiguration(), horizon=5)
    assert [s.kind for s in run.samples if s.time == 2] == [
        EventKind.DISTURBANCE, EventKind.CANCELLED]
    assert not any(s.kind == EventKind.ACTIVATION for s in run.samples)
    assert run.wave_records[0].plan_status == "CANCELLED"
    assert resilience(run) == pytest.approx(.5)


def test_composite_operator_monotonicity_zero_and_weight_validation():
    low = {name: .2 for name in INDICATOR_CODES}
    high = {name: .3 for name in INDICATOR_CODES}
    indices_low, wp_low, ws_low = aggregate_indices(low)
    indices_high, wp_high, ws_high = aggregate_indices(high)
    assert indices_low == pytest.approx((.2,)*4)
    assert indices_high == pytest.approx((.3,)*4)
    assert (wp_low, ws_low) == pytest.approx((.2,.2))
    assert (wp_high, ws_high) == pytest.approx((.3,.3))
    absent_fourth = dict(high, X41=0, X42=0, X43=0)
    _, wp_zero, ws_positive = aggregate_indices(absent_fourth)
    assert wp_zero == 0 and ws_positive > 0
    for illegal in ((.2,.3,.5), (.5,.5,0,0), (-.1,.4,.4,.3),
                    (.2,.3,.3,.3)):
        with pytest.raises(ValueError):
            aggregate_indices(low, weights=illegal)
