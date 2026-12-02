"""阶段 3A：手算口径、策略差异及独立导出。"""

import csv
import json
from dataclasses import asdict, replace

import pytest

from ssw.feasibility import FeasibilityStatus
from ssw.indicators import INDICATOR_SPECS, evaluate_indicators
from ssw.models import Disturbance
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.reporting import run_and_save_policy_comparison
from ssw.scenarios import (controlled_variation_scenarios, small_scenario,
                           stage3_benchmark_scenarios)
from ssw.simulation import run_simulation


@pytest.fixture(scope="module")
def benchmark_reports():
    cases = stage3_benchmark_scenarios()
    return {type(policy).__name__: evaluate_indicators(cases, policy)
            for policy in (NoReconfiguration(), FirstFitReconfiguration(),
                           PrioritySwapReconfiguration())}


def test_metadata_and_fixed_network():
    assert [spec.code for spec in INDICATOR_SPECS] == [
        f"{letter}{number}" for letter in "ABCD" for number in range(1, 6)]
    cases = stage3_benchmark_scenarios()
    assert len(cases) == 6
    assert all((len(s.network.nodes), len(s.network.resources), len(s.network.tasks),
                len(s.network.links)) == (12, 15, 4, 16) for s in cases)
    assert all(s.network == cases[0].network for s in cases)


def test_small_case_all_indicator_families_by_hand():
    report = evaluate_indicators((small_scenario(),), FirstFitReconfiguration())
    # 初始 S/D/A 容量均为 4，总任务需求为 2；各类资源分布在 4 个节点。
    assert report.p_pot_low == report.p_pot_upper == 1
    assert report.p_unk == 0
    assert report.capacity_redundancy == pytest.approx(1 / 2)
    assert report.node_dispersion == pytest.approx(3 / 4)
    assert report.local_resource_replacement_coverage == pytest.approx(1 / 6)
    assert report.task_link_bypass_coverage == pytest.approx(1 / 4)
    assert (report.p_act, report.p_eff, report.mean_affected_recovery,
            report.proven_feasible_realization_rate, report.mean_final_quality) == (1, 1, 1, 1, 1)
    assert report.mean_r_rec == pytest.approx(0.9)
    assert report.mean_delta_r == pytest.approx(0.4)
    assert report.resilience_loss_recovery_ratio == pytest.approx(0.8)
    assert report.mean_reconfig_time == 2
    assert report.overtime_recovery_rate == 0
    assert report.mean_binding_churn == pytest.approx(1 / 6)
    assert report.mean_healthy_preservation == 1
    assert report.mean_post_max_utilization == 1
    assert report.mean_post_capacity_margin == pytest.approx(5 / 11)
    assert report.mean_policy_compute_ms is not None and report.mean_policy_compute_ms >= 0


def test_benchmark_exact_aggregate_fractions(benchmark_reports):
    no, first, swap = (benchmark_reports[name] for name in
                       ("NoReconfiguration", "FirstFitReconfiguration",
                        "PrioritySwapReconfiguration"))
    for report in (no, first, swap):
        assert (report.feasible_count, report.infeasible_count, report.unknown_count) == (5, 1, 0)
        assert report.p_pot_low == report.p_pot_upper == pytest.approx(5 / 6)
        assert report.local_resource_replacement_coverage == pytest.approx(9 / 12)
        assert report.task_link_bypass_coverage == 1
        assert report.capacity_redundancy == pytest.approx(7 / 27)
        assert report.node_dispersion == pytest.approx(17 / 27)
        assert all(record.capacity_redundancy == pytest.approx(7 / 27)
                   and record.node_dispersion == pytest.approx(17 / 27)
                   for record in report.scenarios)
    assert (no.p_act, first.p_act, swap.p_act) == pytest.approx((0, 1 / 3, 2 / 3))
    assert (no.p_eff, first.p_eff, swap.p_eff) == pytest.approx((0, 1 / 2, 5 / 6))
    assert (no.mean_affected_recovery, first.mean_affected_recovery,
            swap.mean_affected_recovery) == pytest.approx((0, 3 / 8, 19 / 24))
    assert (no.proven_feasible_realization_rate, first.proven_feasible_realization_rate,
            swap.proven_feasible_realization_rate) == pytest.approx((0, 2 / 5, 4 / 5))
    assert (no.overtime_recovery_rate, first.overtime_recovery_rate,
            swap.overtime_recovery_rate) == pytest.approx((0, 1 / 6, 1 / 6))
    assert first.mean_binding_churn == pytest.approx(1 / 6)
    assert swap.mean_binding_churn == pytest.approx(7 / 36)
    assert first.mean_healthy_preservation == 1
    assert swap.mean_healthy_preservation == pytest.approx(8 / 9)
    assert first.mean_post_max_utilization == swap.mean_post_max_utilization == 1
    assert first.mean_post_capacity_margin == pytest.approx(
        sum(r.post_capacity_margin for r in first.scenarios) / 6)
    for report in (first, swap):
        assert report.resilience_loss_recovery_ratio == pytest.approx(
            sum(r.delta_r for r in report.scenarios) /
            sum(1 - r.r_no for r in report.scenarios))
        assert report.mean_policy_compute_ms is not None and report.mean_policy_compute_ms >= 0


def test_null_semantics_and_unknown_feasibility(benchmark_reports):
    no = benchmark_reports["NoReconfiguration"]
    assert (no.mean_reconfig_time, no.mean_binding_churn,
            no.mean_healthy_preservation) == (None, None, None)
    unknown = evaluate_indicators(stage3_benchmark_scenarios(), NoReconfiguration(),
                                  feasibility_budget=0)
    assert unknown.unknown_count == 6
    assert unknown.proven_feasible_realization_rate is None
    assert unknown.p_pot_low == 0 and unknown.p_pot_upper == 1


def test_priority_swap_b3_joint_repair_and_b4_weight_order(benchmark_reports):
    first = benchmark_reports["FirstFitReconfiguration"]
    swap = benchmark_reports["PrioritySwapReconfiguration"]
    b3_first, b3_swap = first.scenarios[2], swap.scenarios[2]
    assert b3_first.feasibility == b3_swap.feasibility == FeasibilityStatus.FEASIBLE
    assert not b3_first.actual_success and b3_swap.actual_success
    assert b3_swap.healthy_preservation == pytest.approx(2 / 3)
    assert first.scenarios[3].affected_recovery == pytest.approx(1 / 4)
    assert swap.scenarios[3].affected_recovery == pytest.approx(3 / 4)


def test_late_recovery_final_quality_and_timing(benchmark_reports):
    for name in ("FirstFitReconfiguration", "PrioritySwapReconfiguration"):
        record = benchmark_reports[name].scenarios[4]
        assert not record.actual_success
        assert record.affected_recovery == 0
        assert record.final_quality == 1
        assert record.late_recovery
        assert record.reconfig_time is None


def test_controlled_variation_repeatability_and_structural_response():
    baseline = controlled_variation_scenarios(seed=42)
    assert baseline == controlled_variation_scenarios(seed=42)
    capacity = controlled_variation_scenarios(seed=42, extra_backup_capacity=1)
    links = controlled_variation_scenarios(seed=42, extra_cross_links=True)
    no = NoReconfiguration()
    a, b, c = (evaluate_indicators(cases, no) for cases in (baseline, capacity, links))
    assert b.capacity_redundancy > a.capacity_redundancy
    assert c.local_resource_replacement_coverage > a.local_resource_replacement_coverage
    assert c.task_link_bypass_coverage > a.task_link_bypass_coverage


def test_policy_parameters_and_simulation_determinism():
    for kwargs in ({"max_relocations": True}, {"max_relocations": -1},
                   {"max_candidate_checks": False}, {"max_candidate_checks": 0}):
        with pytest.raises(ValueError):
            PrioritySwapReconfiguration(**kwargs)
    case = stage3_benchmark_scenarios()[2]
    kwargs = dict(horizon=case.horizon, disturbance_time=case.disturbance_time,
                  decision_delay=case.decision_delay,
                  transition_delay=case.transition_delay,
                  max_reconfig_time=case.max_reconfig_time)
    first = run_simulation(case.network, case.initial_assignments, case.disturbance,
                           PrioritySwapReconfiguration(), **kwargs)
    evaluate_indicators((case,), PrioritySwapReconfiguration())
    second = run_simulation(case.network, case.initial_assignments, case.disturbance,
                            PrioritySwapReconfiguration(), **kwargs)
    assert first == second


def test_comparison_exports_and_figures(tmp_path):
    saved = run_and_save_policy_comparison(
        stage3_benchmark_scenarios(),
        (NoReconfiguration(), FirstFitReconfiguration(), PrioritySwapReconfiguration()),
        output_root=tmp_path, plot=True)
    assert saved.output_dir.parent == tmp_path
    assert all(path.is_file() and path.stat().st_size for path in saved.files.values())
    assert len(saved.figures) == 4
    assert {path.suffix for path in saved.figures} == {".png", ".svg"}
    assert all(path.stat().st_size for path in saved.figures)
    meta = json.loads(saved.files["run_meta.json"].read_text(encoding="utf-8"))
    assert meta["mode"] == "comparison" and len(meta["figures"]) == 4
    data = json.loads(saved.files["indicators_20.json"].read_text(encoding="utf-8"))
    assert data["reports"]["NoReconfiguration"]["mean_binding_churn"] is None
    with saved.files["indicators_20.csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["code"] for row in rows] == [spec.code for spec in INDICATOR_SPECS]
    for code in ("C4", "D1", "D2"):
        assert next(row for row in rows if row["code"] == code)["NoReconfiguration"] == ""
    with saved.files["policy_scenario_metrics.csv"].open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 18


def test_fig5_right_legend_includes_all_policies(tmp_path, monkeypatch, benchmark_reports):
    from ssw import plotting

    captured = {}

    def capture(figure, directory, stem, formats):
        captured[stem] = figure
        return ()

    monkeypatch.setattr(plotting, "_save_figure", capture)
    plotting.render_policy_comparison_figures(benchmark_reports, tmp_path, ("png",))
    labels = captured["fig5_gain_vs_cost"].axes[1].get_legend_handles_labels()[1]
    assert set(labels) == set(benchmark_reports)


def test_comparison_reuses_feasibility_and_baseline(tmp_path, monkeypatch):
    from ssw import indicators

    cases = stage3_benchmark_scenarios()[:2]
    policies = (NoReconfiguration(), FirstFitReconfiguration(),
                PrioritySwapReconfiguration())
    direct = {type(policy).__name__: evaluate_indicators(cases, policy)
              for policy in policies}
    original_find = indicators.find_feasible_configuration
    original_run = indicators.run_simulation
    counts = {"feasibility": 0, "baseline": 0}

    def counted_find(*args, **kwargs):
        counts["feasibility"] += 1
        return original_find(*args, **kwargs)

    def counted_run(network, initial, disturbance, policy, **kwargs):
        if isinstance(policy, indicators._TimedPolicy) and type(policy.policy) is NoReconfiguration:
            counts["baseline"] += 1
        return original_run(network, initial, disturbance, policy, **kwargs)

    monkeypatch.setattr(indicators, "find_feasible_configuration", counted_find)
    monkeypatch.setattr(indicators, "run_simulation", counted_run)
    saved = run_and_save_policy_comparison(cases, policies, output_root=tmp_path, plot=False)
    assert counts == {"feasibility": len(cases), "baseline": len(cases)}
    for name, report in saved.reports.items():
        expected = asdict(direct[name])
        observed = asdict(report)
        # D5 使用真实耗时，独立重复运行不会逐位相同。
        expected.pop("mean_policy_compute_ms")
        observed.pop("mean_policy_compute_ms")
        for record in expected["scenarios"]:
            record.pop("policy_compute_ms")
        for record in observed["scenarios"]:
            record.pop("policy_compute_ms")
        assert observed == expected


def test_comparison_no_plot_missing_dependency_and_failed_input(tmp_path, monkeypatch):
    cases = stage3_benchmark_scenarios()[:1]
    root = tmp_path / "failed"
    bad = replace(cases[0], disturbance=Disturbance(failed_resources=("D5",)))
    with pytest.raises(ValueError):
        run_and_save_policy_comparison((bad,), (NoReconfiguration(),), output_root=root)
    assert not root.exists()
    saved = run_and_save_policy_comparison(cases, (NoReconfiguration(),),
                                           output_root=tmp_path / "no_plot", plot=False)
    assert not saved.figures and saved.warnings
    monkeypatch.setattr("ssw.reporting.importlib.util.find_spec", lambda name: None)
    missing = run_and_save_policy_comparison(cases, (NoReconfiguration(),),
                                             output_root=tmp_path / "missing", plot=True)
    assert not missing.figures and "matplotlib" in missing.warnings[0]
