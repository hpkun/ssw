"""路径 A-1：共享证据、样本一致性与规范版统计口径。"""

import pytest

from ssw.analysis import (run_normative_indicator_correlation_analysis,
                          run_normative_indicator_sensitivity_analysis)
from ssw.baselines import (compare_multidim_dominance,
                           run_hub_tie_breaking_repeat_check,
                           run_nonzero_unknown_validation_slice,
                           _packing_scenarios)
from ssw.indicators import (compare_realization_intervals,
                            compare_shared_denominator_realization,
                            evaluate_policies_with_evidence)
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)


def test_shared_denominator_orders_overlap_and_rejects_other_pool():
    scenarios = _packing_scenarios()
    result = evaluate_policies_with_evidence(
        scenarios, (FirstFitReconfiguration(), PrioritySwapReconfiguration()),
        feasibility_budget=50)
    ff, ps = result.reports
    assert result.shared.p_pot_low > 0 and result.shared.p_unk > 0
    assert compare_realization_intervals(
        ff.realization_rate_low, ff.realization_rate_upper,
        ps.realization_rate_low, ps.realization_rate_upper) == "INCONCLUSIVE_OVERLAP"
    assert compare_shared_denominator_realization(ff, ps) == "B_HIGHER"
    other = evaluate_policies_with_evidence(
        scenarios, (FirstFitReconfiguration(),), feasibility_budget=50)
    with pytest.raises(ValueError):
        compare_shared_denominator_realization(ff, other.reports[0])


def test_shared_denominator_undefined_with_no_proven_feasible():
    result = evaluate_policies_with_evidence(
        _packing_scenarios()[:1],
        (NoReconfiguration(), FirstFitReconfiguration()),
        feasibility_budget=0)
    assert result.shared.p_pot_low == 0
    assert compare_shared_denominator_realization(*result.reports) == "UNDEFINED"


def test_dominance_requires_identical_sample_indices():
    metrics_a = {"x": .8}
    metrics_b = {"x": .6}
    counts = {"x": 4}
    wrong = compare_multidim_dominance(
        metrics_a, metrics_b, {"x": "higher"},
        sample_counts_a=counts, sample_counts_b=counts,
        sample_indices_a={"x": {0, 1, 2, 3}},
        sample_indices_b={"x": {2, 3, 4, 5}},
        require_equal_counts=True)
    right = compare_multidim_dominance(
        metrics_a, metrics_b, {"x": "higher"},
        sample_counts_a=counts, sample_counts_b=counts,
        sample_indices_a={"x": {0, 1, 2, 3}},
        sample_indices_b={"x": frozenset({0, 1, 2, 3})},
        require_equal_counts=True)
    assert wrong.relation == "INSUFFICIENT_DATA"
    assert right.relation == "A_DOMINATES_B"


def test_nonzero_unknown_slice_and_nc2_insufficiency_control():
    result = run_nonzero_unknown_validation_slice()
    assert result.control_nc_pass
    assert result.control_exhaustive_status.value == "INFEASIBLE"
    assert 8 <= len(result.scenario_names) <= 12
    for row in result.rows:
        assert row.budget > 0
        assert row.nc_pass_count == row.total
        assert row.feasible_count > 0 and row.unknown_count > 0
        assert row.w_pot > 0 and row.p_unk > 0
        assert row.shared_ff_vs_ps == "B_HIGHER"
        assert row.conservative_ff_vs_ps == "INCONCLUSIVE_OVERLAP"


def test_hub_tie_breaking_repeat_statistics():
    result = run_hub_tie_breaking_repeat_check(
        replicates=3, feasibility_budget=100)
    assert len(result.rows) == 3
    assert result.rows[0].unique_disturbances == 1
    for row in result.rows:
        for field in ("m1a", "m1b", "m2_low", "m2_upper",
                      "m4_first_fit", "m4_priority_swap"):
            stats = getattr(row, field)
            assert stats.minimum <= stats.mean <= stats.maximum
            assert stats.std >= 0
    assert 0 <= result.reversal_first_fit_count <= result.replicates
    assert 0 <= result.reversal_priority_swap_count <= result.replicates
    assert "非独立网络实例" in result.sample_scope


def test_normative_correlation_uses_fused_a1_and_undefined_b4():
    result = run_normative_indicator_correlation_analysis(
        replicates=2, feasibility_budget=0)
    assert len(result.conditions) >= 50
    assert len(result.architecture_groups) == 3
    assert len(result.policy_groups) == 2
    assert "非独立网络样本" in result.scope
    for condition in result.conditions:
        if condition.p_unk > 0:
            assert condition.values[8] is None  # B4
    assert len(result.structure_conditions) >= 12
    assert len(set(result.structure_signatures)) == len(result.structure_signatures)
    assert min(result.cross_cluster_link_counts) < max(result.cross_cluster_link_counts)
    assert {item.code for item in result.structural_ranges} == {
        "A2", "A3", "A4", "A5"}
    assert all(item.maximum > item.minimum for item in result.structural_ranges)
    assert {(a, b) for a, b, _, _ in result.core_pairs} == {
        ("A3", "A5"), ("B1", "B3"), ("B1", "B5")}


def test_normative_sensitivity_factor_isolation_units_and_thresholds():
    result = run_normative_indicator_sensitivity_analysis(
        replicates=2, feasibility_budget=50)
    factors = {factor.name: factor for factor in result.factors}
    assert len(factors) == 6 and len(result.entries) == 120
    assert factors["attack_intensity"].low_failed_nodes_mean == 3
    assert factors["attack_intensity"].high_failed_nodes_mean == 9
    assert len(factors["cross_link_topology_contrast"].paired_regions) == 2
    for name in ("deadline_only", "transition_delay_only"):
        factor = factors[name]
        assert factor.control_type == "strict_single_factor"
        for low, high in zip(factor.low_scenarios, factor.high_scenarios):
            assert low.network == high.network
            assert low.disturbance == high.disturbance
            if name == "deadline_only":
                assert low.max_reconfig_time == 4 and high.max_reconfig_time == 1.5
                assert low.transition_delay_model == high.transition_delay_model
            else:
                assert low.max_reconfig_time == high.max_reconfig_time == 4
                assert low.transition_delay_model is None
                assert high.transition_delay_model is not None
    for entry in result.entries:
        assert entry.unit == ("s" if entry.indicator_code == "C4" else
                              "ms" if entry.indicator_code == "D5" else "ratio")
        assert entry.response == ("N/A" if entry.delta is None else
                                  "unchanged" if abs(entry.delta) <= 1e-12
                                  else "changed")
        if entry.indicator_code == "D5":
            assert "墙钟计时" in entry.note
    by_key = {(item.factor, item.indicator_code): item for item in result.entries}
    assert by_key["deadline_only", "A1"].response == "unchanged"
    assert by_key["deadline_only", "B1"].delta < 0
    assert by_key["deadline_only", "C1"].response == "unchanged"
    assert by_key["transition_delay_only", "A1"].response == "unchanged"
    assert by_key["transition_delay_only", "B1"].response == "unchanged"
    assert by_key["transition_delay_only", "C4"].delta > 0
    assert by_key["transition_delay_only", "C1"].delta < 0
    assert "concentrated_hub_C1" in result.attribution_cases[0].key_metrics
    assert "concentrated_random_C1" in result.attribution_cases[0].key_metrics
