"""十项实验的快速模式、数据导出和 500 节点确定性验收。"""

import json
from pathlib import Path

import pytest

from ssw.thesis_experiments import run_thesis_experiments
from ssw.thesis_report import export_thesis_evaluation


@pytest.fixture(scope="module")
def quick_data():
    return run_thesis_experiments(quick=True, seed=42)


def test_quick_mode_runs_four_suites_and_all_ten_subexperiments(quick_data):
    assert {r["factor"] for r in quick_data.structural_rows} == {
        "容量冗余", "容量分散", "有向边配额"}
    assert {r["experiment"] for r in quick_data.condition_rows} >= {
        "1B", "2A", "2B", "2C", "3", "4A"}
    assert len(quick_data.correlation_rows) == 13
    assert all(r["range"] > 0 for r in quick_data.correlation_rows)
    assert len(quick_data.correlation_matrix) == 169
    assert any(r["profile"] == "随机500组" for r in quick_data.weight_rows)
    assert len([r for r in quick_data.weight_rows if r["profile"] == "随机扰动"]) == 1000
    assert quick_data.effect_rows
    assert {r["nodes"] for r in quick_data.performance_rows} == {30, 100, 500}
    assert {r["variant"] for r in quick_data.condition_rows
            if r["experiment"] == "3"} == {"G_base", "V1", "V2", "V12", "V3"}


def test_500_nodes_1500_resources_replay_exact_and_full_horizon(quick_data):
    assert quick_data.reproducible_500 is True
    assert quick_data.maximum_replay_deviation == 0
    rows = [r for r in quick_data.performance_rows if r["nodes"] == 500]
    assert len(rows) == 4
    assert all(r["resources"] == 1500 and r["tasks"] == 100
               and r["full_scenario_elapsed_ms"] > 0
               and r["peak_memory_mb"] > 0 for r in rows)
    assert any(r["nodes"] == 500 and r["experiment"] == "4A"
               for r in quick_data.condition_rows)


def test_quick_results_repeat_except_runtime_counters(quick_data):
    again = run_thesis_experiments(quick=True, seed=42)
    def stable(rows):
        return tuple((r["experiment"], r["condition"], r["variant"],
                      r["policy"], *(r[f"I{i}"] for i in range(1, 5)),
                      r["wp"], r["ws"]) for r in rows)
    assert stable(quick_data.condition_rows) == stable(again.condition_rows)
    assert stable(quick_data.replicate_rows) == stable(again.replicate_rows)


def test_complete_csv_json_png_svg_and_markdown_export(quick_data, tmp_path):
    exported = export_thesis_evaluation(quick_data, tmp_path / "thesis")
    assert len(exported.csv_paths) == 10
    assert len(exported.image_paths) == 16
    assert {p.suffix for p in exported.image_paths} == {".png", ".svg"}
    assert all(p.is_file() and p.stat().st_size > 0 for p in exported.image_paths)
    assert all(p.read_bytes().startswith(b"\xef\xbb\xbf") for p in exported.csv_paths)
    payload = json.loads(exported.json_path.read_text(encoding="utf-8"))
    assert payload["reproducible_500"] is True
    report = exported.report_path.read_text(encoding="utf-8")
    assert all(f"figures/fig{i:02d}_" in report for i in range(1, 9))
    assert "500 节点 / 1500 资源" in report


def test_missing_matplotlib_keeps_all_data_and_report(quick_data, tmp_path, monkeypatch):
    import ssw.thesis_report as report

    def unavailable(*_args, **_kwargs):
        raise ModuleNotFoundError("matplotlib")

    monkeypatch.setattr(report, "render_thesis_figures", unavailable)
    exported = export_thesis_evaluation(quick_data, tmp_path / "fallback")
    assert exported.image_paths == ()
    assert len(exported.csv_paths) == 10 and exported.json_path.exists()
    assert "matplotlib" in exported.report_path.read_text(encoding="utf-8")
