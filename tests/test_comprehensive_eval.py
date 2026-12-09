"""四级指标的数学边界、容量反例与事件因果测试。"""

from dataclasses import replace

import pytest

from ssw.comprehensive_eval import (INDICATOR_CODES, aggregate_indices,
                                    compute_structural_indicators,
                                    evaluate_batch_comprehensive,
                                    evaluate_run_comprehensive,
                                    extract_failure_episodes,
                                    random_weight_vectors)
from ssw.models import Assignment, Disturbance, Link, Network, Node, Resource, Task
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import Scenario, small_scenario, stage3b_multi_wave_scenarios
from ssw.simulation import EventKind, SimulationResult, TimeSample, run_simulation


def test_small_case_13_ranges_exact_area_wp_ws_and_zero_baseline():
    scenario = small_scenario()
    batch = evaluate_batch_comprehensive((scenario,),
                                         (NoReconfiguration(), FirstFitReconfiguration()))
    no, active = batch.runs
    assert set(active.indicators) == set(INDICATOR_CODES)
    assert all(0 <= value <= 1 for value in active.indicators.values())
    assert active.indicators["X21"] == 1
    assert active.indicators["X22"] == pytest.approx(.8)
    assert active.indicators["X31"] == .5
    assert active.indicators["X32"] == .9
    assert active.delta_r == pytest.approx(.4)
    assert active.wp <= active.ws + 1e-12
    assert no.wp == 0 and no.subindices[3] == 0
    assert no.delta_r == 0
    assert batch.summaries[1].per_replicate["WP"].sd == 0
    assert batch.summaries[1].per_replicate["WP"].ci95_half_width == 0


def test_no_reconfiguration_baseline_is_run_once_per_scenario(monkeypatch):
    import ssw.comprehensive_eval as evaluation

    original = evaluation.run_simulation
    calls = []

    def counted(*args, **kwargs):
        calls.append(type(args[3]).__name__)
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation, "run_simulation", counted)
    evaluate_batch_comprehensive((small_scenario(),),
                                 (NoReconfiguration(), FirstFitReconfiguration()))
    assert calls.count("NoReconfiguration") == 1
    assert len(calls) == 2


def test_no_interruption_and_no_baseline_loss_boundaries():
    base = small_scenario()
    scenario = replace(base, disturbance=Disturbance(failed_resources=("R_S4",)),
                       failed_resource_id=None)
    run = evaluate_batch_comprehensive((scenario,), (NoReconfiguration(),)).runs[0]
    assert run.episodes == ()
    assert run.never_interrupted_tasks == 2
    assert run.r_no == 1
    assert tuple(run.indicators[c] for c in ("X21", "X22", "X33", "X41", "X42")) == (1, 1, 1, 1, 1)
    assert run.raw_terminal_margin > 0


def test_zero_terminal_available_capacity_and_invalid_residual_bindings_ignored():
    base = small_scenario()
    no = evaluate_batch_comprehensive((base,), (NoReconfiguration(),)).runs[0]
    assert no.raw_terminal_margin == pytest.approx(8 / 11)
    assert no.indicators["X43"] == 0  # 有失效事件但无重构生效。
    all_failed = replace(base, disturbance=Disturbance(
        failed_resources=tuple(r.resource_id for r in base.network.resources)),
        failed_resource_id=None)
    result = evaluate_batch_comprehensive((all_failed,),
                                          (NoReconfiguration(),)).runs[0]
    assert result.raw_terminal_margin == 0
    assert result.indicators["X43"] == 0


def _occupied_backup_network(backup_capacity: int):
    nodes = tuple(Node(f"N{i}") for i in range(1, 7))
    resources = (Resource("S1", "N1", "S"), Resource("D1", "N2", "D"),
                 Resource("A1", "N3", "A"),
                 Resource("S2", "N4", "S", backup_capacity),
                 Resource("D2", "N5", "D", backup_capacity),
                 Resource("A2", "N6", "A", backup_capacity))
    links = tuple(Link(*pair) for pair in (
        ("N1", "N2"), ("N2", "N3"), ("N4", "N5"), ("N5", "N6"),
        ("N4", "N2"), ("N1", "N5"), ("N5", "N3"), ("N2", "N6")))
    net = Network(nodes, resources, links, (Task("T1"), Task("T2")))
    initial = (Assignment("T1", "S1", "D1", "A1"),
               Assignment("T2", "S2", "D2", "A2"))
    return net, initial


def test_local_replacement_and_bypass_subtract_other_tasks_occupied_capacity():
    occupied, initial = _occupied_backup_network(1)
    free, _ = _occupied_backup_network(2)
    low = compute_structural_indicators(occupied, initial)
    high = compute_structural_indicators(free, initial)
    assert low.values[2] == 0
    assert low.values[3] == 0
    assert high.values[2] > 0
    assert high.values[3] > 0


def test_zero_available_capacity_and_no_cross_platform_link_conventions():
    empty = Network((Node("N"),), (), (), ())
    structure = compute_structural_indicators(empty, ())
    assert structure.values == (0, 0, 0, 1)
    colocated = Network((Node("N"),),
                        (Resource("S", "N", "S"), Resource("D", "N", "D"),
                         Resource("A", "N", "A")), (), (Task("T"),))
    same = compute_structural_indicators(colocated,
                                         (Assignment("T", "S", "D", "A"),))
    assert same.external_links == 0 and same.values[3] == 1


def test_failure_episode_continuation_and_second_independent_loss():
    base = small_scenario()
    bindings = base.initial_assignments
    stream = (
        TimeSample(0, EventKind.INITIAL, 1, {"T1": 1, "T2": 1}, bindings),
        TimeSample(0, EventKind.DISTURBANCE, .5, {"T1": 0, "T2": 1}, bindings),
        TimeSample(2, EventKind.DISTURBANCE, .5, {"T1": 0, "T2": 1}, bindings),
        TimeSample(5, EventKind.ACTIVATION, 1, {"T1": 1, "T2": 1}, bindings),
        TimeSample(6, EventKind.DISTURBANCE, .5, {"T1": 0, "T2": 1}, bindings),
        TimeSample(8, EventKind.ACTIVATION, 1, {"T1": 1, "T2": 1}, bindings),
    )
    episodes = extract_failure_episodes(stream, base.network)
    assert [(e.failed_at, e.recovered_at, e.duration) for e in episodes] == [
        (0, 5, 5), (6, 8, 2)]


def test_late_recovery_and_negative_net_gain_remain_explicit():
    base = small_scenario()
    scenario = replace(base, max_reconfig_time=1.0)
    late = evaluate_batch_comprehensive((scenario,), (FirstFitReconfiguration(),)).runs[0]
    assert late.timely_count == 0 and late.late_count == 1
    assert late.indicators["X21"] == 0
    assert late.indicators["X22"] == 0
    initial = base.initial_assignments
    before = TimeSample(0, EventKind.INITIAL, 1, {"T1": 1, "T2": 1}, initial)
    disturbed = TimeSample(0, EventKind.DISTURBANCE, .5, {"T1": 0, "T2": 1}, initial)
    worse = TimeSample(2, EventKind.ACTIVATION, 0, {"T1": 0, "T2": 0}, initial)
    no = SimulationResult(base.network, base.network, initial, 0, 10,
                          (before, disturbed), max_reconfig_time=3)
    rec = replace(no, samples=(before, disturbed, worse))
    scored = evaluate_run_comprehensive(rec, no)
    assert scored.delta_r == pytest.approx(-.4)
    assert scored.indicators["X33"] == 0


def test_zero_deadline_accepts_only_same_time_recovery():
    scenario = replace(small_scenario(), decision_delay=0, transition_delay=0,
                       max_reconfig_time=0)
    run = evaluate_batch_comprehensive((scenario,),
                                       (FirstFitReconfiguration(),)).runs[0]
    assert run.timely_count == 1
    assert run.raw_mean_recovery_seconds == 0
    assert run.indicators["X21"] == run.indicators["X22"] == 1


def test_multiwave_events_and_weight_vectors():
    scenario = stage3b_multi_wave_scenarios()[0]
    batch = evaluate_batch_comprehensive((scenario,),
                                         (NoReconfiguration(), FirstFitReconfiguration()))
    assert len(batch.runs) == 2
    assert all(0 <= x <= 1 for run in batch.runs for x in run.indicators.values())
    vectors = random_weight_vectors(500, seed=17)
    assert vectors == random_weight_vectors(500, seed=17)
    assert all(abs(sum(v) - 1) < 1e-12 and all(.1 <= x <= .5 for x in v)
               for v in vectors)
    values = {code: 0.5 for code in INDICATOR_CODES}
    _, wp, ws = aggregate_indices(values)
    assert wp == pytest.approx(.5) and ws == pytest.approx(.5)
