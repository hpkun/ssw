"""第四阶段第 1 轮：异构生成、语义等价与规模结果导出。"""

import csv
import json
import tracemalloc
from collections import Counter

import pytest

from ssw.feasibility import FeasibilityStatus, find_feasible_configuration
from ssw.indicators import evaluate_indicators
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.reporting import run_and_save_scale_benchmark
from ssw.scaling import (generate_heterogeneous_network,
                         generate_scale_scenarios, run_scale_benchmark)
from ssw.scenarios import stage3_benchmark_scenarios
from ssw.simulation import run_simulation
from ssw.validation import validate_configuration


def test_500_node_heterogeneous_network_is_reproducible_and_valid():
    network, initial = generate_heterogeneous_network(500, seed=42)
    assert len(network.nodes) == 500
    assert len(network.resources) == 1500
    assert len(network.tasks) == 100
    assert 4 <= len(network.links) / 500 <= 7
    assert validate_configuration(network, initial).valid
    assert (network, initial) == generate_heterogeneous_network(500, seed=42)
    assert len({r.resource_id for r in network.resources}) == 1500
    by_node: dict[str, Counter[str]] = {node.node_id: Counter() for node in network.nodes}
    for resource in network.resources:
        by_node[resource.node_id][resource.function_type] += 1
    assert len({tuple(sorted(counts.items())) for counts in by_node.values()}) >= 4
    assert len({r.capacity for r in network.resources}) >= 3


@pytest.mark.parametrize("kwargs", [
    {"num_nodes": True}, {"num_nodes": 9}, {"num_nodes": 20, "seed": True},
    {"num_nodes": 20, "avg_resources_per_node": 2},
])
def test_generator_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_heterogeneous_network(**kwargs)


def test_scale_disturbances_are_mixed_reproducible_and_affected():
    scenarios = generate_scale_scenarios(50, replicates=6, seed=42)
    assert scenarios == generate_scale_scenarios(50, replicates=6, seed=42)
    assert {"resource", "node", "link"} == {case.name.split("_")[-1] for case in scenarios}
    for case in scenarios:
        checked = validate_configuration(case.network.apply_disturbance(case.disturbance),
                                         case.initial_assignments)
        assert not checked.valid
        assert any(not valid for valid in checked.task_valid.values())


def test_internal_optimization_matches_stage3_reference_results():
    cases = stage3_benchmark_scenarios()
    statuses = [find_feasible_configuration(
        case.network.apply_disturbance(case.disturbance), case.initial_assignments).status
        for case in cases]
    assert statuses == ([FeasibilityStatus.FEASIBLE] * 3 +
                        [FeasibilityStatus.INFEASIBLE] +
                        [FeasibilityStatus.FEASIBLE] * 2)
    first = evaluate_indicators(cases, FirstFitReconfiguration())
    swap = evaluate_indicators(cases, PrioritySwapReconfiguration())
    assert [row.actual_success for row in first.scenarios] == [True, False, False, False, False, True]
    assert [row.actual_success for row in swap.scenarios] == [True, True, True, False, False, True]
    assert first.local_resource_replacement_coverage == swap.local_resource_replacement_coverage == .75
    assert first.task_link_bypass_coverage == swap.task_link_bypass_coverage == 1


def test_500_node_end_to_end_unknown_is_not_infeasible():
    case = generate_scale_scenarios(500, replicates=1)[0]
    for policy in (FirstFitReconfiguration(), PrioritySwapReconfiguration()):
        result = run_simulation(
            case.network, case.initial_assignments, case.disturbance, policy,
            horizon=case.horizon, max_reconfig_time=case.max_reconfig_time)
        assert validate_configuration(result.post_disturbance_network,
                                      result.final_assignments).consistent
        report = evaluate_indicators((case,), policy, feasibility_budget=0)
        assert report.unknown_count == 1
        assert report.p_pot_low == 0 and report.p_pot_upper == 1 and report.p_unk == 1
        assert report.mean_policy_compute_ms is not None


def test_scale_benchmark_reuses_search_and_baseline(monkeypatch):
    from ssw import scaling

    original_find = scaling.find_feasible_configuration
    original_run = scaling.run_simulation
    calls = {"feasibility": 0, "baseline": 0}

    def counted_find(*args, **kwargs):
        calls["feasibility"] += 1
        return original_find(*args, **kwargs)

    def counted_run(network, initial, disturbance, policy, **kwargs):
        if isinstance(policy, scaling._TimedPolicy) and type(policy.policy) is NoReconfiguration:
            calls["baseline"] += 1
        return original_run(network, initial, disturbance, policy, **kwargs)

    monkeypatch.setattr(scaling, "find_feasible_configuration", counted_find)
    monkeypatch.setattr(scaling, "run_simulation", counted_run)
    tracing_before = tracemalloc.is_tracing()
    result = run_scale_benchmark(scales=(20, 50), replicates=2,
                                 feasibility_budget=500)
    assert tracemalloc.is_tracing() == tracing_before
    assert calls == {"feasibility": 4, "baseline": 4}
    assert len(result.metrics) == 6
    assert all(row.peak_memory_mb >= 0 and row.mean_feasibility_ms >= 0
               and row.mean_policy_compute_ms is not None
               for row in result.metrics)


def test_scale_export_plots_and_fallback(tmp_path, monkeypatch):
    saved = run_and_save_scale_benchmark(
        scales=(20, 50), replicates=2, feasibility_budget=500,
        output_root=tmp_path)
    assert len(saved.files) == 4
    assert all(path.is_file() and path.stat().st_size for path in saved.files.values())
    assert len(saved.figures) == 4
    assert all(path.stat().st_size for path in saved.figures)
    meta = json.loads(saved.files["run_meta.json"].read_text(encoding="utf-8"))
    assert meta["mode"] == "scale_benchmark" and meta["scales"] == [20, 50]
    with saved.files["scale_benchmark.csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert rows[0]["mean_binding_churn"] == ""
    no_plot = run_and_save_scale_benchmark(
        scales=(20,), replicates=1, feasibility_budget=50,
        output_root=tmp_path / "no_plot", plot=False)
    assert not no_plot.figures and no_plot.warnings
    monkeypatch.setattr("ssw.reporting.importlib.util.find_spec", lambda name: None)
    missing = run_and_save_scale_benchmark(
        scales=(20,), replicates=1, feasibility_budget=50,
        output_root=tmp_path / "missing", plot=True)
    assert not missing.figures and "matplotlib" in missing.warnings[0]


def test_invalid_scale_input_leaves_no_output(tmp_path):
    output_root = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run_and_save_scale_benchmark(scales=(9,), output_root=output_root)
    assert not output_root.exists()
