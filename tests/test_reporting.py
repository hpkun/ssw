"""结果导出全部写入 pytest 临时目录。"""

import csv
import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest

import ssw.reporting as reporting
from ssw.metrics import (affected_recovery_ratio, compare_runs,
                         evaluate_scenarios, reconfiguration_time)
from ssw.models import Disturbance
from ssw.policies import FirstFitReconfiguration
from ssw.scenarios import multi_disturbance_scenarios, small_scenario


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_single_save_collision_and_all_core_files(tmp_path, monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls):
            return datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(reporting, "datetime", FixedDateTime)
    scenario = small_scenario()
    policy = FirstFitReconfiguration()
    root = tmp_path / "results"
    first = reporting.run_and_save_scenario(scenario, policy, output_root=root,
                                             run_name="Case / A", plot=False)
    second = reporting.run_and_save_scenario(scenario, policy, output_root=root,
                                              run_name="Case / A", plot=False)
    assert first.output_dir.name.endswith("_Case_A")
    assert second.output_dir.name == first.output_dir.name + "_01"
    assert first.output_dir != second.output_dir
    assert set(first.files) == {"run_meta.json", "run.log", "summary.json",
                                "scenario_metrics.csv", "timelines.csv", "assignments_diff.csv"}
    assert all(path.is_file() and path.stat().st_size > 0 for path in first.files.values())
    assert first.summary is None and first.figures == ()
    assert not (first.output_dir / "figures").exists()
    record = first.records[0]
    meta = json.loads(first.files["run_meta.json"].read_text(encoding="utf-8"))
    assert meta["mode"] == "single" and meta["scenario_count"] == 1
    assert meta["policy_name"] == "FirstFitReconfiguration"
    assert meta["plot_enabled"] is False and meta["figures"] == []
    assert isinstance(meta["git_dirty"], (bool, type(None)))
    summary_data = json.loads(first.files["summary.json"].read_text(encoding="utf-8"))
    assert summary_data["summary"] is None
    assert summary_data["scenarios"][0]["disturbance"]["failed_resources"] == ["R_S1"]
    metric = read_csv(first.files["scenario_metrics.csv"])[0]
    assert metric["feasibility"] == record.feasibility_result.status.value
    assert int(metric["examined_states"]) == record.feasibility_result.examined
    assert float(metric["r_rec"]) == record.comparison.r_rec
    assert float(metric["r_no"]) == record.comparison.r_no
    assert float(metric["delta_r"]) == record.comparison.delta_r
    assert float(metric["affected_recovery_rho"]) == affected_recovery_ratio(record.reconfig_result)
    assert float(metric["reconfig_time_T_rec"]) == reconfiguration_time(record.reconfig_result)
    assert record.comparison == compare_runs(record.reconfig_result, record.baseline_result)
    log = first.files["run.log"].read_text(encoding="utf-8")
    assert all(token in log for token in ("受扰任务", "健康任务", "搜索候选数", "任务配置对照", "ΔR"))
    for name in ("scenario_metrics.csv", "timelines.csv", "assignments_diff.csv"):
        assert first.files[name].read_bytes().startswith(b"\xef\xbb\xbf")


def test_batch_summary_assignment_diff_and_horizon(tmp_path):
    scenarios = multi_disturbance_scenarios()
    policy = FirstFitReconfiguration()
    saved = reporting.run_and_save_batch(scenarios, policy, output_root=tmp_path,
                                          run_name="batch", plot=False)
    assert saved.summary == evaluate_scenarios(scenarios, policy)
    assert len(saved.records) == 4
    diff = read_csv(saved.files["assignments_diff.csv"])
    fourth = {row["task_id"]: row for row in diff if row["scenario_index"] == "4"}
    assert fourth["T1"]["change_status"] == "reconfigured"
    assert fourth["T2"]["change_status"] == "unassigned"
    assert fourth["T2"]["final_chain"] == "UNASSIGNED"
    assert fourth["T3"]["change_status"] == "kept"
    timeline = read_csv(saved.files["timelines.csv"])
    for index, scenario in enumerate(scenarios, 1):
        for mode in ("reconfig", "no_reconfig"):
            rows = [row for row in timeline
                    if row["scenario_index"] == str(index) and row["mode"] == mode]
            assert rows[-1]["event"] == "horizon"
            assert float(rows[-1]["time"]) == scenario.horizon
            assert rows[-1]["total_tasks"] == "3"
    assert len(read_csv(saved.files["scenario_metrics.csv"])) == 4
    structured = json.loads(saved.files["summary.json"].read_text(encoding="utf-8"))
    assert structured["summary"]["mean_delta_r"] == saved.summary.mean_delta_r
    assert structured["scenarios"][3]["assignments"][1]["change_status"] == "unassigned"
    assert "多场景汇总" in saved.files["run.log"].read_text(encoding="utf-8")


def test_batch_evaluates_each_scenario_once(tmp_path, monkeypatch):
    counts = {"feasibility": 0, "simulation": 0}
    original_search = reporting.find_feasible_configuration
    original_run = reporting.run_simulation

    def counted_search(*args, **kwargs):
        counts["feasibility"] += 1
        return original_search(*args, **kwargs)

    def counted_run(*args, **kwargs):
        counts["simulation"] += 1
        return original_run(*args, **kwargs)

    monkeypatch.setattr(reporting, "find_feasible_configuration", counted_search)
    monkeypatch.setattr(reporting, "run_simulation", counted_run)
    reporting.run_and_save_batch(multi_disturbance_scenarios(), FirstFitReconfiguration(),
                                 output_root=tmp_path, plot=False)
    assert counts == {"feasibility": 4, "simulation": 8}


def test_evaluation_errors_leave_no_output_directory(tmp_path):
    root = tmp_path / "unused"
    policy = FirstFitReconfiguration()
    with pytest.raises(ValueError, match="scenarios must not be empty"):
        reporting.run_and_save_batch((), policy, output_root=root, plot=False)
    assert not root.exists()
    scenario = multi_disturbance_scenarios()[0]
    unaffected = replace(scenario, disturbance=Disturbance(failed_resources=("D4",)))
    with pytest.raises(ValueError, match="no tasks were affected"):
        reporting.run_and_save_batch((scenario, unaffected), policy,
                                     output_root=root, plot=False)
    assert not root.exists()
    with pytest.raises(ValueError, match="unknown resource"):
        reporting.run_and_save_scenario(
            replace(scenario, disturbance=Disturbance(failed_resources=("missing",))),
            policy, output_root=root, plot=False,
        )
    assert not root.exists()


def test_plot_false_and_missing_matplotlib_fallback(tmp_path, monkeypatch):
    scenario = small_scenario()
    skipped = reporting.run_and_save_scenario(scenario, FirstFitReconfiguration(),
                                               output_root=tmp_path, plot=False)
    assert skipped.figures == () and skipped.warnings
    real_find_spec = reporting.importlib.util.find_spec
    monkeypatch.setattr(reporting.importlib.util, "find_spec",
                        lambda name: None if name == "matplotlib" else real_find_spec(name))
    missing = reporting.run_and_save_scenario(scenario, FirstFitReconfiguration(),
                                               output_root=tmp_path, plot=True)
    assert missing.figures == () and missing.warnings
    assert all(path.exists() for path in missing.files.values())
    meta = json.loads(missing.files["run_meta.json"].read_text(encoding="utf-8"))
    assert meta["plot_enabled"] is True and meta["matplotlib_available"] is False


def test_plot_files_and_unknown_interval(tmp_path):
    pytest.importorskip("matplotlib")
    saved = reporting.run_and_save_batch(
        multi_disturbance_scenarios(), FirstFitReconfiguration(),
        output_root=tmp_path, plot=True, feasibility_budget=1,
        max_timeline_plots=2,
    )
    assert saved.summary.p_unk > 0
    assert len(saved.figures) == 6
    assert all(path.is_file() and path.stat().st_size > 100 for path in saved.figures)
    assert {path.suffix for path in saved.figures} == {".png", ".svg"}
    assert any(path.name == "fig3_potential_vs_actual.png" for path in saved.figures)
    meta = json.loads(saved.files["run_meta.json"].read_text(encoding="utf-8"))
    assert len(meta["figures"]) == 6
    single = reporting.run_and_save_scenario(
        small_scenario(), FirstFitReconfiguration(), output_root=tmp_path, plot=True,
        formats=("png",),
    )
    assert len(single.figures) == 1
    assert single.figures[0].name == "fig1_q_timeline.png"
