"""静态基线、保守排序与 D1–D4c 确定性诊断。"""

from math import isclose

from ssw.baselines import (_multi_scenario, _two_task_scenario,
                           compare_intervals, compare_multidim_dominance,
                           directed_reachability_ratio, lcc_ratio,
                           rank_by_metric, run_diagnostic_counterexamples)
from ssw.feasibility import FeasibilityStatus
from ssw.models import Disturbance, Link, Network, Node, Resource
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.simulation import EventKind, run_multi_wave_simulation, run_simulation


def _rows():
    rows = run_diagnostic_counterexamples()
    return {row.case + "/" + row.policy: row for row in rows}


def test_m1a_m1b_hand_count_weak_vs_directed_and_undefined():
    initial = Network((Node("N1"), Node("N2"), Node("N3")),
                      (Resource("S", "N1", "S"),),
                      (Link("N1", "N2"), Link("N2", "N3")), ())
    broken = initial.apply_disturbance(Disturbance(failed_links=(("N2", "N3"),)))
    assert lcc_ratio(broken, initial) == 2 / 3
    assert directed_reachability_ratio(broken, initial) == 1 / 3
    resource_only = initial.apply_disturbance(Disturbance(failed_resources=("S",)))
    assert lcc_ratio(resource_only, initial) == 1.0
    assert directed_reachability_ratio(resource_only, initial) == 1.0
    none_alive = initial.apply_disturbance(Disturbance(failed_nodes=("N1", "N2", "N3")))
    assert lcc_ratio(none_alive, initial) == 0.0
    assert directed_reachability_ratio(none_alive, initial) == 0.0
    empty = Network((), (), (), ())
    assert lcc_ratio(empty, empty) is None
    assert directed_reachability_ratio(empty, empty) is None
    single = Network((Node("N"),), (), (), ())
    assert directed_reachability_ratio(single, single) is None


def test_interval_comparison_never_calls_overlap_a_tie():
    assert compare_intervals(.7, .8, .1, .6) == "A_HIGHER"
    assert compare_intervals(.1, .6, .7, .8) == "B_HIGHER"
    assert compare_intervals(.5, .5, .5, .5) == "TIE"
    assert compare_intervals(.5, .5, .5 + 1e-10, .5 + 1e-10) == "TIE"
    assert compare_intervals(.4, .6, .4, .6) == "INCONCLUSIVE_OVERLAP"
    assert compare_intervals(.4, .5, .5, .6) == "INCONCLUSIVE_OVERLAP"
    assert compare_intervals(None, None, 0., 1.) == "UNDEFINED"


def test_metric_ranking_and_multidimensional_dominance():
    ranking = rank_by_metric({"A": .8, "B": .8 + 1e-10, "C": .3, "D": None})
    assert ranking.groups == (("A", "B"), ("C",))
    assert ranking.undefined == ("D",)
    assert rank_by_metric({"A": 2., "B": 1.}, higher_is_better=False).groups == (("B",), ("A",))
    directions = {"benefit": "higher", "cost": "lower"}
    cmp = compare_multidim_dominance(
        {"benefit": .8, "cost": .2}, {"benefit": .6, "cost": .3}, directions)
    assert (cmp.relation, cmp.a_better, cmp.b_better) == (
        "A_DOMINATES_B", ("benefit", "cost"), ())
    assert compare_multidim_dominance(
        {"benefit": .6, "cost": .3}, {"benefit": .8, "cost": .2}, directions).relation == "B_DOMINATES_A"
    assert compare_multidim_dominance(
        {"benefit": .7, "cost": .2}, {"benefit": .7, "cost": .2}, directions).relation == "TIE"
    trade = compare_multidim_dominance(
        {"benefit": .8, "cost": .4}, {"benefit": .6, "cost": .2}, directions)
    assert (trade.relation, trade.a_better, trade.b_better) == (
        "TRADE_OFF_INCOMPARABLE", ("benefit",), ("cost",))
    assert compare_multidim_dominance(
        {"benefit": None, "cost": .2}, {"benefit": .6, "cost": .3}, directions).relation == "INSUFFICIENT_DATA"
    assert compare_multidim_dominance(
        {"benefit": .8}, {"benefit": .6}, {"benefit": "higher"},
        sample_counts_a={"benefit": 0}, sample_counts_b={"benefit": 3}).relation == "INSUFFICIENT_DATA"
    assert compare_multidim_dominance(
        {"benefit": .8}, {"benefit": .6}, {"benefit": "higher"},
        sample_counts_a={"benefit": 2}, sample_counts_b={"benefit": 3},
        require_equal_counts=True).relation == "INSUFFICIENT_DATA"


def test_d1_resource_failure_keeps_topology_but_loses_function():
    row = _rows()["D1/NoReconfiguration"]
    assert (row.m1a, row.m1b, row.m2) == (1., 1., FeasibilityStatus.INFEASIBLE)
    assert row.m3 == 3 / 7
    assert row.b4_low is None and row.b4_upper is None


def test_d2_static_and_potential_tie_while_policy_outcomes_diverge():
    rows = [row for row in run_diagnostic_counterexamples() if row.case == "D2"]
    assert len({(row.m1a, row.m1b, row.m2) for row in rows}) == 1
    assert rows[0].m2 == FeasibilityStatus.FEASIBLE
    assert (rows[0].m3, rows[1].m3, rows[2].m3) == (5 / 7, 5 / 7, 1.0)
    assert (rows[0].p_act, rows[1].p_act, rows[2].p_act) == (0., 0., 1.)
    assert (rows[0].b4_low, rows[1].b4_low, rows[2].b4_low) == (0., 0., 1.)
    assert rows[2].m4 > rows[1].m4


def test_d3_equal_final_quality_but_deadline_and_area_differ():
    rows = _rows()
    fast = rows["D3_fast/FirstFitReconfiguration"]
    late = rows["D3_late/FirstFitReconfiguration"]
    assert (fast.m3, late.m3) == (1., 1.)
    assert isclose(fast.m4, .9) and isclose(late.m4, .75)
    assert (fast.p_act, late.p_act) == (1., 0.)
    assert (fast.p_late, late.p_late) == (0., 1.)
    assert (fast.t_rec, late.t_rec) == (2., None)


def test_d4a_same_exact_resilience_area_but_passive_vs_active():
    rows = _rows()
    passive = rows["D4a_passive/NoReconfiguration"]
    active = rows["D4a_active/FirstFitReconfiguration"]
    assert isclose(passive.m4, .85) and isclose(active.m4, .85)
    assert (passive.m3, active.m3) == (.85, 1.)
    assert isclose(passive.delta_r, 0.) and isclose(active.delta_r, .6)
    assert (passive.p_act, active.p_act) == (0., 1.)


def test_d4a_and_d4c_piecewise_quality_events_match_hand_calculation():
    passive = _two_task_scenario("passive", (3., 17.), backup_first=False)
    active = _two_task_scenario("active", (3., 1.), backup_first=True)
    no = run_simulation(passive.network, passive.initial_assignments,
                        passive.disturbance, NoReconfiguration())
    rec = run_simulation(active.network, active.initial_assignments,
                         active.disturbance, FirstFitReconfiguration())
    assert [(sample.time, sample.q) for sample in no.samples] == [(0., 1.), (0., .85)]
    assert [(sample.time, sample.q) for sample in rec.samples] == [
        (0., 1.), (0., .25), (1., .25), (2., 1.)]

    sequential = _multi_scenario(
        "sequential", (2., 2., 2., 4.), ("S1B", "S2B", "S3B"),
        ((0., ("S1",)), (3., ("S2",)), (6., ("S3",))))
    cancelled = _multi_scenario(
        "cancelled", (2., 3., 5.), ("S1B", "S1C", "S2B"),
        ((0., ("S1",)), (1., ("S1B", "S2"))))
    sequential_run = run_multi_wave_simulation(
        sequential.network, sequential.initial_assignments, sequential.waves,
        FirstFitReconfiguration(), horizon=10.)
    cancelled_run = run_multi_wave_simulation(
        cancelled.network, cancelled.initial_assignments, cancelled.waves,
        FirstFitReconfiguration(), horizon=10.)
    assert [(sample.time, sample.q) for sample in sequential_run.samples
            if sample.kind in (EventKind.DISTURBANCE, EventKind.ACTIVATION)] == [
            (0., .8), (2., 1.), (3., .8), (5., 1.), (6., .8), (8., 1.)]
    assert [(sample.time, sample.q) for sample in cancelled_run.samples
            if sample.kind in (EventKind.DISTURBANCE, EventKind.CANCELLED,
                               EventKind.ACTIVATION)] == [
            (0., .8), (1., .5), (1., .5), (3., 1.)]


def test_d4b_m1_to_m4_tie_while_binding_costs_differ():
    rows = [row for row in run_diagnostic_counterexamples() if row.case == "D4b"]
    assert len(rows) == 2
    assert (rows[0].m1a, rows[0].m1b, rows[0].m2,
            rows[0].m3, rows[0].m4, rows[0].p_act,
            rows[0].delta_r, rows[0].t_rec) == (
            rows[1].m1a, rows[1].m1b, rows[1].m2,
            rows[1].m3, rows[1].m4, rows[1].p_act,
            rows[1].delta_r, rows[1].t_rec)
    assert isclose(rows[0].churn, 1 / 6)
    assert isclose(rows[1].churn, 2 / 6)
    assert (rows[0].keep, rows[1].keep) == (1., 0.)


def test_d4c1_equal_final_and_area_but_cancellation_and_depth_differ():
    rows = _rows()
    sequential = rows["D4c-1_sequential/FirstFitReconfiguration"]
    cancelled = rows["D4c-1_cancelled/FirstFitReconfiguration"]
    assert (sequential.m3, cancelled.m3) == (1., 1.)
    assert isclose(sequential.m4, .88) and isclose(cancelled.m4, .88)
    assert (sequential.min_q, cancelled.min_q) == (.8, .5)
    assert (sequential.cancelled, cancelled.cancelled) == (0, 1)


def test_d4c2_final_snapshot_is_not_full_window_history():
    rows = _rows()
    m2 = rows["D4c-2_M2_在途方案失效被抢占/FirstFitReconfiguration"]
    m3 = rows["D4c-2_M3_部分恢复后再遭打击/FirstFitReconfiguration"]
    assert (m2.m1a, m2.m1b, m2.m2) == (1., 1., FeasibilityStatus.FEASIBLE)
    assert (m3.m1a, m3.m1b, m3.m2) == (1., 1., FeasibilityStatus.INFEASIBLE)
    assert m2.cancelled == 1 and isclose(m2.m4, 5 / 7)
    assert isclose(m3.m4, .5) and m3.min_q == 2 / 7
    assert all("最后一波累计结构快照" in row.snapshot_scope for row in (m2, m3))
