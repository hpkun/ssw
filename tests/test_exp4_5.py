"""第四阶段终轮：同预算构型、秩相关、单因素响应与导出。"""

import csv
import importlib.util
import json
from collections import Counter
from dataclasses import replace

import pytest

from ssw.analysis import (run_indicator_correlation_analysis,
                          run_indicator_sensitivity_analysis,
                          spearman_correlation)
from ssw.architectures import (ARCHITECTURES, generate_architecture_network,
                               run_architecture_comparison_experiment,
                               verify_equal_budget)
from ssw.reporting import run_and_save_exp4_5
from ssw.validation import validate_configuration
from ssw.models import Network


@pytest.mark.parametrize("num_nodes", (100, 500))
def test_three_architectures_have_strict_equal_budgets_and_reproduce(num_nodes):
    generated = {name: generate_architecture_network(name, num_nodes, seed=42)
                 for name in ARCHITECTURES}
    summary = verify_equal_budget({name: pair[0] for name, pair in generated.items()})
    assert all(value == summary["concentrated"] for value in summary.values())
    assert summary["concentrated"] == {
        "nodes": num_nodes, "resources": 3 * num_nodes,
        "capacity_S": 14 * num_nodes // 10,
        "capacity_D": 20 * num_nodes // 10,
        "capacity_A": 14 * num_nodes // 10,
        "enabled_links": 42 * num_nodes // 10, "tasks": 2 * num_nodes // 10,
    }
    for name, (network, initial) in generated.items():
        assert validate_configuration(network, initial).valid
        assert (network, initial) == generate_architecture_network(name, num_nodes, seed=42)
        composition = {node.node_id: Counter() for node in network.nodes}
        for resource in network.resources:
            composition[resource.node_id][resource.function_type] += 1
        assert len({tuple(sorted(counter.items())) for counter in composition.values()}) >= 4
    dispersed, dispersed_initial = generated["dispersed"]
    cross, cross_initial = generated["cross_linked"]
    for node in dispersed.nodes:
        for kind in ("S", "D", "A"):
            assert sum(resource.capacity for resource in dispersed.resources
                       if resource.node_id == node.node_id
                       and resource.function_type == kind) <= 3
    assert dispersed.nodes == cross.nodes
    assert dispersed.resources == cross.resources
    assert dispersed_initial == cross_initial
    assert dispersed.tasks == cross.tasks


def test_structural_separation_and_budget_rejection():
    generated = {name: generate_architecture_network(name, 20)
                 for name in ARCHITECTURES}
    from ssw.indicators import _capacity_redundancy, _node_dispersion

    a2 = [_capacity_redundancy(pair[0]) for pair in generated.values()]
    a3 = [_node_dispersion(pair[0]) for pair in generated.values()]
    assert a2[0] == a2[1] == a2[2]
    assert a3[1] > a3[0] and a3[2] == a3[1]

    def cross_count(network):
        return sum((int(link.source[1:]) - 1) // 10 !=
                   (int(link.target[1:]) - 1) // 10 for link in network.links)

    assert cross_count(generated["cross_linked"][0]) > cross_count(generated["dispersed"][0])
    broken = generated["dispersed"][0]
    fewer_links = Network(broken.nodes, broken.resources, broken.links[:-1], broken.tasks)
    with pytest.raises(AssertionError):
        verify_equal_budget({"a": generated["concentrated"][0], "b": fewer_links})
    moved = Network((replace(broken.nodes[0], position=(999, 999)),) + broken.nodes[1:],
                    broken.resources, broken.links, broken.tasks)
    with pytest.raises(AssertionError):
        verify_equal_budget({"a": broken, "b": moved})
    with pytest.raises(ValueError):
        generate_architecture_network("dispersed", 21)
    with pytest.raises(ValueError):
        generate_architecture_network("dispersed", 20, seed=True)


def test_spearman_average_ranks_missing_pairs_and_zero_variance():
    assert spearman_correlation([1, 2, 3, 4], [2, 4, 6, 8]) == (1.0, 4)
    assert spearman_correlation([1, 2, 3, 4], [8, 6, 4, 2]) == (-1.0, 4)
    rho, count = spearman_correlation([1, 1, 2, 3], [1, 2, 2, 3])
    assert count == 4 and rho == pytest.approx(5 / 6)
    assert spearman_correlation([None, 1, 2, 3], [8, 1, 2, 3]) == (1.0, 3)
    assert spearman_correlation([None, 1, 2], [8, 1, 2]) == (None, 2)
    assert spearman_correlation([1, 1, 1], [1, 2, 3]) == (None, 3)
    with pytest.raises(ValueError):
        spearman_correlation([1], [1, 2])


def test_exp4_5_small_end_to_end_and_null_semantics():
    architecture = run_architecture_comparison_experiment(
        num_nodes=20, attack_modes=("random", "area_jamming"),
        replicates=2, multi_wave_replicates=2, feasibility_budget=0)
    assert len(architecture.single_wave) == 3 * 2 * 3
    assert len(architecture.multi_wave) == 3 * 3
    assert all(0 <= row.r_rec_mean <= 1 and row.r_rec_std >= 0
               for row in architecture.single_wave)
    assert all(row.feasible_count + row.infeasible_count + row.unknown_count == 2
               for row in architecture.single_wave)
    assert all(0 <= row.final_quality_mean <= 1 and row.persistence_sample_count_total >= 0
               for row in architecture.multi_wave)
    correlation = run_indicator_correlation_analysis(
        num_nodes=20, replicates=2, feasibility_budget=20)
    assert len(correlation.codes) == 20
    assert len(correlation.matrix) == 20
    assert len(correlation.conditions) >= 60
    for i in range(20):
        for j in range(20):
            assert correlation.matrix[i][j] == correlation.matrix[j][i]
            assert correlation.paired_counts[i][j] == correlation.paired_counts[j][i]
        if correlation.matrix[i][i] is not None:
            assert correlation.matrix[i][i] == pytest.approx(1.0)
    sensitivity = run_indicator_sensitivity_analysis(
        num_nodes=20, replicates=2, feasibility_budget=20)
    assert len(sensitivity.entries) == 5 * 20
    entries = {(row.factor, row.indicator_code): row for row in sensitivity.entries}
    assert entries["node_dispersion", "A2"].delta == 0
    assert entries["node_dispersion", "A3"].delta > 0
    for code in ("A1", "A2", "A3", "A4", "A5", "B5"):
        row = entries["deadline_and_delay", code]
        assert row.delta == 0 and row.response == "insensitive"
    assert len(sensitivity.attribution_cases) == 4
    assert all(case.key_metrics and case.source_condition
               for case in sensitivity.attribution_cases)
    strategy = next(case for case in sensitivity.attribution_cases
                    if case.category == "策略兑现短板")
    assert strategy.key_metrics["P_pot_low"] == 1
    assert strategy.key_metrics["FirstFit_P_act"] == 0
    assert strategy.key_metrics["PrioritySwap_P_act"] == 1


def test_architecture_experiment_reuses_baselines(monkeypatch):
    from ssw import architectures

    original_single = architectures._prepare_shared_scenarios
    original_multi = architectures._prepare_multi_wave_scenario
    calls = {"single": 0, "multi": 0}

    def counted_single(scenarios, budget):
        calls["single"] += 1
        assert len(scenarios) == 2
        return original_single(scenarios, budget)

    def counted_multi(scenario, budget):
        calls["multi"] += 1
        assert len(scenario.waves) == 3
        return original_multi(scenario, budget)

    monkeypatch.setattr(architectures, "_prepare_shared_scenarios", counted_single)
    monkeypatch.setattr(architectures, "_prepare_multi_wave_scenario", counted_multi)
    run_architecture_comparison_experiment(
        num_nodes=20, attack_modes=("random", "hub"),
        replicates=2, multi_wave_replicates=2, feasibility_budget=0)
    assert calls == {"single": 3 * 2, "multi": 3 * 2}


def test_exp45_exports_figures_and_fallback(tmp_path, monkeypatch):
    kwargs = dict(num_nodes=20, replicates=1, multi_wave_replicates=1,
                  analysis_nodes=20, analysis_replicates=2,
                  sensitivity_replicates=2, analysis_feasibility_budget=20,
                  output_root=tmp_path)
    saved = run_and_save_exp4_5(**kwargs)
    assert len(saved.files) == 11 and len(saved.figures) == 6
    assert all(path.is_file() and path.stat().st_size > 0
               for path in (*saved.files.values(), *saved.figures))
    meta = json.loads(saved.files["run_meta.json"].read_text(encoding="utf-8"))
    budget = json.loads(saved.files["architecture_budget_check.json"].read_text(encoding="utf-8"))
    assert meta["mode"] == "stage4_exp4_5" and meta["budget_verified"]
    assert budget["verified"] and len(budget["architectures"]) == 3
    with saved.files["indicator_correlation_20x20.csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20 and len(rows[0]) == 21
    with saved.files["indicator_sensitivity.csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 100
    no_plot = run_and_save_exp4_5(**{**kwargs, "output_root": tmp_path / "no_plot",
                                   "plot": False})
    assert not no_plot.figures and no_plot.warnings
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    missing = run_and_save_exp4_5(**{**kwargs, "output_root": tmp_path / "missing"})
    assert not missing.figures and "matplotlib" in missing.warnings[0]


def test_exp45_invalid_input_creates_no_output(tmp_path):
    root = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run_and_save_exp4_5(num_nodes=21, output_root=root)
    assert not root.exists()
