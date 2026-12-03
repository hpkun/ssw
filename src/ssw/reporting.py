"""外层实验运行与结果落盘；核心计算模块保持无文件副作用。"""

import csv
import importlib.util
import json
import re
import subprocess
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Iterable

from .indicators import (INDICATOR_SPECS, IndicatorReport,
                         MultiWaveMetrics, _evaluate_indicators_impl,
                         _evaluate_multi_wave_with_prepared,
                         _prepare_multi_wave_scenario, _prepare_shared_scenarios)
from .feasibility import FeasibilityResult, FeasibilityStatus, find_feasible_configuration
from .metrics import (Comparison, MultiScenarioSummary, actual_reconfiguration_result,
                      affected_recovery_ratio, compare_runs, reconfiguration_time)
from .models import Assignment, Disturbance
from .policies import NoReconfiguration, ReconfigurationPolicy
from .scenarios import MultiWaveScenario, Scenario
from .scaling import ScaleBenchmarkResult, ScalePolicyMetrics, run_scale_benchmark
from .experiments import (AttackGradientResult, DelaySensitivityResult,
                          GradientCellStats, DelaySensitivityPoint,
                          run_attack_gradient_experiment,
                          run_delay_sensitivity_experiment)
from .architectures import (ArchitectureComparisonResult,
                            ArchitectureMultiWaveStats, ArchitectureSingleWaveStats,
                            run_architecture_comparison_experiment)
from .analysis import (IndicatorCorrelationResult, IndicatorSensitivityResult,
                       SensitivityEntry, run_indicator_correlation_analysis,
                       run_indicator_sensitivity_analysis)
from .simulation import EventKind, SimulationResult, run_simulation


@dataclass(frozen=True)
class ScenarioRecord:
    index: int
    name: str
    scenario: Scenario
    feasibility_result: FeasibilityResult
    reconfig_result: SimulationResult
    baseline_result: SimulationResult
    comparison: Comparison
    actual_success: bool
    affected_recovery: float
    reconfig_time: float | None
    affected_task_ids: tuple[str, ...]
    healthy_task_ids: tuple[str, ...]


@dataclass(frozen=True)
class SavedRun:
    output_dir: Path
    records: tuple[ScenarioRecord, ...]
    summary: MultiScenarioSummary | None
    files: dict[str, Path]
    figures: tuple[Path, ...]
    warnings: tuple[str, ...]


_METRIC_COLUMNS = (
    "scenario_index", "scenario_name", "nodes", "resources", "tasks",
    "disturbance_desc", "feasibility", "examined_states", "actual_success_Y",
    "affected_recovery_rho", "reconfig_time_T_rec", "r_rec", "r_no",
    "delta_r", "horizon", "max_reconfig_time",
)
_TIMELINE_COLUMNS = (
    "scenario_index", "scenario_name", "mode", "time", "event", "q_value",
    "satisfied_tasks", "total_tasks",
)
_DIFF_COLUMNS = (
    "scenario_index", "scenario_name", "task_id", "weight", "demand",
    "initial_chain", "disturbed_valid", "final_chain", "final_valid", "change_status",
)


def _evaluate_one(index: int, scenario: Scenario, policy: ReconfigurationPolicy,
                  budget: int) -> ScenarioRecord:
    disturbed = scenario.network.apply_disturbance(scenario.disturbance)
    feasibility = find_feasible_configuration(disturbed, scenario.initial_assignments, budget)
    kwargs = dict(disturbance_time=scenario.disturbance_time, horizon=scenario.horizon,
                  decision_delay=scenario.decision_delay,
                  transition_delay=scenario.transition_delay,
                  max_reconfig_time=scenario.max_reconfig_time,
                  transition_delay_model=scenario.transition_delay_model)
    rec = run_simulation(scenario.network, scenario.initial_assignments,
                         scenario.disturbance, policy, **kwargs)
    no = run_simulation(scenario.network, scenario.initial_assignments,
                        scenario.disturbance, NoReconfiguration(), **kwargs)
    initial_states = rec.samples[0].task_satisfaction
    disturbed_states = next(sample.task_satisfaction for sample in rec.samples
                            if sample.kind == EventKind.DISTURBANCE)
    affected = tuple(task.task_id for task in scenario.network.tasks
                     if initial_states[task.task_id] and not disturbed_states[task.task_id])
    healthy = tuple(task.task_id for task in scenario.network.tasks if task.task_id not in affected)
    if not affected:
        raise ValueError("no tasks were affected by the disturbance")
    return ScenarioRecord(
        index, scenario.name or f"scenario_{index}", scenario, feasibility, rec, no,
        compare_runs(rec, no), actual_reconfiguration_result(rec),
        affected_recovery_ratio(rec), reconfiguration_time(rec), affected, healthy,
    )


def _summarize(records: tuple[ScenarioRecord, ...]) -> MultiScenarioSummary:
    # 与 metrics.evaluate_scenarios 使用相同分母、fmean 与状态口径，不重复仿真。
    counts = {status: sum(r.feasibility_result.status == status for r in records)
              for status in FeasibilityStatus}
    total = len(records)
    feasible = counts[FeasibilityStatus.FEASIBLE]
    unknown = counts[FeasibilityStatus.UNKNOWN]
    times = [r.reconfig_time for r in records if r.reconfig_time is not None]
    return MultiScenarioSummary(
        total, feasible, counts[FeasibilityStatus.INFEASIBLE], unknown,
        feasible / total, (feasible + unknown) / total, unknown / total,
        sum(r.actual_success for r in records) / total,
        fmean(r.affected_recovery for r in records),
        fmean(times) if times else None,
        fmean(r.comparison.r_rec for r in records),
        fmean(r.comparison.r_no for r in records),
        fmean(r.comparison.delta_r for r in records),
    )


def _disturbance_data(disturbance: Disturbance) -> dict[str, object]:
    return {
        "failed_resources": list(disturbance.failed_resources),
        "failed_nodes": list(disturbance.failed_nodes),
        "failed_links": [list(pair) for pair in disturbance.failed_links],
    }


def _disturbance_desc(disturbance: Disturbance) -> str:
    parts = []
    if disturbance.failed_resources:
        parts.append("资源:" + ",".join(disturbance.failed_resources))
    if disturbance.failed_nodes:
        parts.append("节点:" + ",".join(disturbance.failed_nodes))
    if disturbance.failed_links:
        parts.append("链路:" + ",".join(f"{s}->{t}" for s, t in disturbance.failed_links))
    return "; ".join(parts) or "无"


def _chain(assignment: Assignment | None) -> str:
    return "->".join(assignment.resource_ids) if assignment is not None else "UNASSIGNED"


def _task_rows(record: ScenarioRecord) -> list[dict[str, object]]:
    original = {a.task_id: a for a in record.reconfig_result.initial_assignments}
    final = {a.task_id: a for a in record.reconfig_result.final_assignments}
    disturbed = next(s.task_satisfaction for s in record.reconfig_result.samples
                     if s.kind == EventKind.DISTURBANCE)
    final_states = record.reconfig_result.samples[-1].task_satisfaction
    rows = []
    for task in record.scenario.network.tasks:
        task_id = task.task_id
        after = final.get(task_id)
        if after is None:
            change = "unassigned"
        elif not final_states[task_id]:
            change = "failed"
        elif after != original[task_id]:
            change = "reconfigured"
        else:
            change = "kept"
        rows.append({
            "scenario_index": record.index, "scenario_name": record.name,
            "task_id": task_id, "weight": task.weight, "demand": task.demand,
            "initial_chain": _chain(original[task_id]),
            "disturbed_valid": bool(disturbed[task_id]),
            "final_chain": _chain(after), "final_valid": bool(final_states[task_id]),
            "change_status": change,
        })
    return rows


def _metric_row(record: ScenarioRecord) -> dict[str, object]:
    scenario = record.scenario
    return {
        "scenario_index": record.index, "scenario_name": record.name,
        "nodes": len(scenario.network.nodes), "resources": len(scenario.network.resources),
        "tasks": len(scenario.network.tasks),
        "disturbance_desc": _disturbance_desc(scenario.disturbance),
        "feasibility": record.feasibility_result.status.value,
        "examined_states": record.feasibility_result.examined,
        "actual_success_Y": record.actual_success,
        "affected_recovery_rho": record.affected_recovery,
        "reconfig_time_T_rec": record.reconfig_time,
        "r_rec": record.comparison.r_rec, "r_no": record.comparison.r_no,
        "delta_r": record.comparison.delta_r, "horizon": scenario.horizon,
        "max_reconfig_time": scenario.max_reconfig_time,
    }


def _timeline_rows(record: ScenarioRecord) -> list[dict[str, object]]:
    rows = []
    for mode, result in (("reconfig", record.reconfig_result),
                         ("no_reconfig", record.baseline_result)):
        for sample in result.samples:
            rows.append({
                "scenario_index": record.index, "scenario_name": record.name,
                "mode": mode, "time": sample.time, "event": sample.kind.value.lower(),
                "q_value": sample.q,
                "satisfied_tasks": sum(sample.task_satisfaction.values()),
                "total_tasks": len(result.network.tasks),
            })
        if result.samples[-1].time < result.horizon:
            last = result.samples[-1]
            rows.append({
                "scenario_index": record.index, "scenario_name": record.name,
                "mode": mode, "time": result.horizon, "event": "horizon",
                "q_value": last.q,
                "satisfied_tasks": sum(last.task_satisfaction.values()),
                "total_tasks": len(result.network.tasks),
            })
    return rows


def _write_csv(path: Path, columns: tuple[str, ...], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _git_info() -> tuple[str | None, bool | None]:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                capture_output=True, text=True, timeout=5, check=False)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    return (commit.stdout.strip() if commit.returncode == 0 else None,
            bool(dirty.stdout.strip()) if dirty.returncode == 0 else None)


def _create_run_dir(output_root: str | Path, run_name: str, stamp: str) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", run_name).strip("_") or "run"
    stem = f"{stamp}_{safe_name}"
    for number in range(1000):
        suffix = "" if number == 0 else f"_{number:02d}"
        path = root / f"{stem}{suffix}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError("could not create a unique output directory")


def _log_text(records: tuple[ScenarioRecord, ...], summary: MultiScenarioSummary | None,
              *, created_at: str, run_name: str, mode: str, policy_name: str,
              budget: int) -> str:
    lines = ["SSW 动态重构实验审计日志", f"创建时间: {created_at}",
             f"实验名称: {run_name} | 模式: {mode} | 策略: {policy_name}",
             f"场景数: {len(records)} | 可行性搜索预算: {budget}"]
    labels = {"kept": "保持健康", "reconfigured": "已重构",
              "unassigned": "解除绑定(未分配)", "failed": "仍失效"}
    for record in records:
        scenario = record.scenario
        result = record.reconfig_result
        decision = next((s.time for s in result.samples if s.kind == EventKind.DECISION), None)
        activation = next((s.time for s in result.samples if s.kind == EventKind.ACTIVATION), None)
        originals = {a.task_id: a for a in result.initial_assignments}
        decision_text = f"{decision:g}s" if decision is not None else "未发生"
        activation_text = f"{activation:g}s" if activation is not None else "未发生"
        transition_text = (f"{scenario.transition_delay:g}s" if scenario.transition_delay_model is None
                           else (f"{activation - decision:g}s；参数化假设模型（非实测装备延迟）"
                                 if activation is not None and decision is not None
                                 else "未生效；参数化假设模型（非实测装备延迟）"))
        lines.extend([
            "", f"[{record.index}] {record.name}",
            f"网络规模: {len(scenario.network.nodes)}节点 / "
            f"{len(scenario.network.resources)}资源 / {len(scenario.network.tasks)}任务",
            f"观察期 H={scenario.horizon:g}s | T_max={scenario.max_reconfig_time if scenario.max_reconfig_time is not None else '无'}",
            f"扰动时刻: {scenario.disturbance_time:g}s | {_disturbance_desc(scenario.disturbance)}",
            "受扰任务: " + (", ".join(f"{tid}({_chain(originals[tid])})"
                                     for tid in record.affected_task_ids) or "无"),
            "健康任务: " + (", ".join(record.healthy_task_ids) or "无"),
            f"理论可行性 F={record.feasibility_result.status.value} | "
            f"搜索候选数 examined={record.feasibility_result.examined}",
            f"决策完成: {decision_text} | "
            f"配置切换耗时: {transition_text} | "
            f"配置生效: {activation_text}",
            "任务配置对照:",
        ])
        for row in _task_rows(record):
            lines.append(f"  {row['task_id']}: {row['initial_chain']} -> {row['final_chain']} | "
                         f"扰动后有效={row['disturbed_valid']} | "
                         f"最终有效={row['final_valid']} | {labels[row['change_status']]}")
        lines.append(
            f"指标: Y={record.actual_success} | ρ_aff={record.affected_recovery:.6f} | "
            f"T_rec={record.reconfig_time if record.reconfig_time is not None else '-'} | "
            f"R_rec={record.comparison.r_rec:.6f} | R_no={record.comparison.r_no:.6f} | "
            f"ΔR={record.comparison.delta_r:.6f}"
        )
    if summary is not None:
        lines.extend([
            "", "多场景汇总:",
            f"K={summary.total_scenarios} | FEASIBLE={summary.feasible_count} | "
            f"INFEASIBLE={summary.infeasible_count} | UNKNOWN={summary.unknown_count}",
            f"P_pot=[{summary.p_pot_lower:.6f}, {summary.p_pot_upper:.6f}] | "
            f"P_unk={summary.p_unk:.6f} | P_act={summary.p_act:.6f} | "
            f"mean ρ_aff={summary.mean_affected_recovery:.6f}",
            f"mean T_rec={summary.mean_reconfig_time} | "
            f"mean R_rec={summary.mean_r_rec:.6f} | mean R_no={summary.mean_r_no:.6f} | "
            f"mean ΔR={summary.mean_delta_r:.6f}",
        ])
    return "\n".join(lines) + "\n"


def _save(records: tuple[ScenarioRecord, ...], summary: MultiScenarioSummary | None,
          *, output_root: str | Path, run_name: str, mode: str, policy: ReconfigurationPolicy,
          feasibility_budget: int, plot: bool, formats: tuple[str, ...],
          max_timeline_plots: int) -> SavedRun:
    now = datetime.now().astimezone()
    output_dir = _create_run_dir(output_root, run_name, now.strftime("%Y%m%d_%H%M%S"))
    warnings: list[str] = []
    figures: tuple[Path, ...] = ()
    available = importlib.util.find_spec("matplotlib") is not None
    if not plot:
        warnings.append("已跳过绘图（plot=False）。")
    elif not available:
        warnings.append("matplotlib 未安装，已跳过绘图；数据文件已保存。")
    else:
        from .plotting import render_figures
        try:
            figures = render_figures(records, summary, output_dir, formats,
                                     max_timeline_plots=max_timeline_plots)
        except ImportError:
            available = False
            warnings.append("matplotlib 无法导入，已跳过绘图；数据文件已保存。")

    created_at = now.isoformat(timespec="seconds")
    git_commit, git_dirty = _git_info()
    policy_name = type(policy).__name__
    meta = {
        "created_at": created_at, "run_name": run_name, "mode": mode,
        "policy_name": policy_name, "scenario_count": len(records),
        "feasibility_budget": feasibility_budget, "git_commit": git_commit,
        "git_dirty": git_dirty, "plot_enabled": plot,
        "matplotlib_available": available,
        "figures": [path.relative_to(output_dir).as_posix() for path in figures],
    }
    scenario_data = []
    for record in records:
        scenario_data.append({
            "scenario_index": record.index, "scenario_name": record.name,
            "disturbance": _disturbance_data(record.scenario.disturbance),
            "affected_task_ids": list(record.affected_task_ids),
            "healthy_task_ids": list(record.healthy_task_ids),
            "metrics": _metric_row(record),
            "assignments": _task_rows(record),
        })
    files = {name: output_dir / name for name in (
        "run_meta.json", "run.log", "summary.json", "scenario_metrics.csv",
        "timelines.csv", "assignments_diff.csv",
    )}
    files["run_meta.json"].write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    files["run.log"].write_text(
        _log_text(records, summary, created_at=created_at, run_name=run_name,
                  mode=mode, policy_name=policy_name, budget=feasibility_budget),
        encoding="utf-8",
    )
    files["summary.json"].write_text(
        json.dumps({"summary": asdict(summary) if summary is not None else None,
                    "scenarios": scenario_data}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(files["scenario_metrics.csv"], _METRIC_COLUMNS,
               (_metric_row(record) for record in records))
    _write_csv(files["timelines.csv"], _TIMELINE_COLUMNS,
               (row for record in records for row in _timeline_rows(record)))
    _write_csv(files["assignments_diff.csv"], _DIFF_COLUMNS,
               (row for record in records for row in _task_rows(record)))
    return SavedRun(output_dir, records, summary, files, figures, tuple(warnings))


def _validate_options(feasibility_budget: int, formats: tuple[str, ...],
                      max_timeline_plots: int) -> None:
    if feasibility_budget < 0:
        raise ValueError("feasibility_budget must be nonnegative")
    if not formats or any(fmt not in {"png", "svg"} for fmt in formats):
        raise ValueError("formats must contain png and/or svg")
    if max_timeline_plots < 1:
        raise ValueError("max_timeline_plots must be positive")


def run_and_save_scenario(
    scenario: Scenario, policy: ReconfigurationPolicy, *,
    output_root: str | Path = "outputs", run_name: str = "scenario",
    feasibility_budget: int = 100_000, plot: bool = True,
    formats: tuple[str, ...] = ("png", "svg"),
) -> SavedRun:
    """完成单场景评估后创建独立目录并导出结果。"""
    formats = tuple(formats)
    _validate_options(feasibility_budget, formats, 1)
    record = _evaluate_one(1, scenario, policy, feasibility_budget)
    return _save((record,), None, output_root=output_root, run_name=run_name,
                 mode="single", policy=policy, feasibility_budget=feasibility_budget,
                 plot=plot, formats=formats, max_timeline_plots=1)


def run_and_save_batch(
    scenarios: Iterable[Scenario], policy: ReconfigurationPolicy, *,
    output_root: str | Path = "outputs", run_name: str = "batch",
    feasibility_budget: int = 100_000, plot: bool = True,
    formats: tuple[str, ...] = ("png", "svg"), max_timeline_plots: int = 6,
) -> SavedRun:
    """先校验整批场景，后创建目录；每场景只运行一次评估。"""
    formats = tuple(formats)
    _validate_options(feasibility_budget, formats, max_timeline_plots)
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    records = tuple(_evaluate_one(index, scenario, policy, feasibility_budget)
                    for index, scenario in enumerate(scenarios, 1))
    summary = _summarize(records)
    return _save(records, summary, output_root=output_root, run_name=run_name,
                 mode="batch", policy=policy, feasibility_budget=feasibility_budget,
                 plot=plot, formats=formats, max_timeline_plots=max_timeline_plots)


@dataclass(frozen=True)
class SavedComparison:
    output_dir: Path
    policy_names: tuple[str, ...]
    reports: dict[str, IndicatorReport]
    files: dict[str, Path]
    figures: tuple[Path, ...]
    warnings: tuple[str, ...]


def _comparison_log(reports: dict[str, IndicatorReport], scenarios: tuple[Scenario, ...],
                    *, created_at: str, run_name: str) -> str:
    lines = ["SSW 阶段 3A 多策略指标对照", f"创建时间: {created_at}",
             f"实验名称: {run_name}", f"场景数: {len(scenarios)}",
             "场景: " + ", ".join(s.name for s in scenarios),
             "C4 为有效恢复条件平均耗时，须与 B1/B2 联读；D2 仅衡量配置保持。"]
    for spec in INDICATOR_SPECS:
        values = []
        for name, report in reports.items():
            value = getattr(report, spec.field_name)
            values.append(f"{name}={'N/A' if value is None else f'{value:.6f}'}")
        lines.append(f"{spec.code} {spec.l2_name} ({spec.symbol}, {spec.direction}): " + " | ".join(values))
    lines.append("潜在可行率附报: " + " | ".join(
        f"{name}: 上界={r.p_pot_upper:.6f}, 未知率={r.p_unk:.6f}"
        for name, r in reports.items()))
    lines.append("关键差异: " + " | ".join(
        f"{name}: 完整恢复={r.p_act:.3f}, 受扰恢复={r.mean_affected_recovery:.3f}, "
        f"净韧性增益={r.mean_delta_r:.3f}, 超时率={r.overtime_recovery_rate:.3f}"
        for name, r in reports.items()))
    return "\n".join(lines) + "\n"


def run_and_save_policy_comparison(
    scenarios: Iterable[Scenario],
    policies: Iterable[ReconfigurationPolicy] | dict[str, ReconfigurationPolicy], *,
    output_root: str | Path = "outputs", run_name: str = "stage3a_compare",
    feasibility_budget: int = 100_000, plot: bool = True,
    formats: tuple[str, ...] = ("png", "svg"),
) -> SavedComparison:
    """先评估全部策略，成功后输出 20 项指标及逐场景追溯数据。"""
    formats = tuple(formats)
    _validate_options(feasibility_budget, formats, 1)
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    pairs = tuple(policies.items()) if isinstance(policies, dict) else tuple(
        (type(policy).__name__, policy) for policy in policies)
    if not pairs or any(not isinstance(name, str) or not name or policy is None
                        for name, policy in pairs):
        raise ValueError("policies must contain named policy instances")
    names = tuple(name for name, _ in pairs)
    if len(set(names)) != len(names):
        raise ValueError("policy names must be unique")
    shared = _prepare_shared_scenarios(scenarios, feasibility_budget)
    reports = {name: _evaluate_indicators_impl(scenarios, policy, feasibility_budget,
                                               shared)
               for name, policy in pairs}
    now = datetime.now().astimezone()
    output_dir = _create_run_dir(output_root, run_name, now.strftime("%Y%m%d_%H%M%S"))
    warnings: list[str] = []
    figures: tuple[Path, ...] = ()
    available = importlib.util.find_spec("matplotlib") is not None
    if not plot:
        warnings.append("已跳过绘图（plot=False）。")
    elif not available:
        warnings.append("matplotlib 未安装，已跳过绘图；数据文件已保存。")
    else:
        from .plotting import render_policy_comparison_figures
        try:
            figures = render_policy_comparison_figures(reports, output_dir, formats)
        except ImportError:
            available = False
            warnings.append("matplotlib 无法导入，已跳过绘图；数据文件已保存。")
    created_at = now.isoformat(timespec="seconds")
    git_commit, git_dirty = _git_info()
    meta = {"created_at": created_at, "run_name": run_name, "mode": "comparison",
            "policy_names": names, "scenario_count": len(scenarios),
            "feasibility_budget": feasibility_budget, "git_commit": git_commit,
            "git_dirty": git_dirty, "plot_enabled": plot,
            "matplotlib_available": available,
            "figures": [p.relative_to(output_dir).as_posix() for p in figures]}
    files = {name: output_dir / name for name in (
        "run_meta.json", "run.log", "indicators_20.json", "indicators_20.csv",
        "policy_scenario_metrics.csv")}
    files["run_meta.json"].write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    files["run.log"].write_text(_comparison_log(
        reports, scenarios, created_at=created_at, run_name=run_name), encoding="utf-8")
    files["indicators_20.json"].write_text(json.dumps(
        {"reports": {name: asdict(report) for name, report in reports.items()}},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ("code", "l1_dimension", "l2_name", "symbol", "direction", "note") + names
    _write_csv(files["indicators_20.csv"], columns, (
        {**{key: getattr(spec, key) for key in columns[:6]},
         "note": (spec.note + "; " + "; ".join(
             f"{name}: p_pot_upper={report.p_pot_upper:.6f}, p_unk={report.p_unk:.6f}"
             for name, report in reports.items()) if spec.code == "A1" else spec.note),
         **{name: getattr(report, spec.field_name) if getattr(report, spec.field_name) is not None
            else "" for name, report in reports.items()}}
        for spec in INDICATOR_SPECS))
    detail_columns = ("policy_name",) + tuple(asdict(next(iter(reports.values())).scenarios[0]))
    _write_csv(files["policy_scenario_metrics.csv"], detail_columns, (
        {"policy_name": name, **{key: ("" if value is None else value)
                                  for key, value in asdict(record).items()}}
        for name, report in reports.items() for record in report.scenarios))
    return SavedComparison(output_dir, names, reports, files, figures, tuple(warnings))


@dataclass(frozen=True)
class SavedMultiWaveComparison:
    output_dir: Path
    policy_names: tuple[str, ...]
    reports: dict[str, tuple[MultiWaveMetrics, ...]]
    files: dict[str, Path]
    figures: tuple[Path, ...]
    warnings: tuple[str, ...]


_MULTI_METRIC_COLUMNS = tuple(field.name for field in fields(MultiWaveMetrics)
                              if field.name not in {"waves", "reconfig_result", "baseline_result"})
_MULTI_WAVE_COLUMNS = (
    "policy_name", "scenario_name", "wave_index", "time", "disturbance",
    "pre_q", "post_disturbance_q", "newly_affected_task_ids", "unsatisfied_task_ids",
    "preempted_previous_wave", "plan_status", "decision_time", "activation_time",
    "cancelled_time", "wave_affected_recovery", "wave_full_recovery",
    "wave_reconfig_time", "post_wave_feasibility", "examined",
)
_MULTI_TIMELINE_COLUMNS = (
    "policy_name", "scenario_name", "mode", "time", "event", "q_value",
    "satisfied_tasks", "total_tasks",
)


def _multi_metric_row(metric: MultiWaveMetrics) -> dict[str, object]:
    return {name: getattr(metric, name) for name in _MULTI_METRIC_COLUMNS}


def _multi_wave_row(metric: MultiWaveMetrics, wave) -> dict[str, object]:
    return {
        "policy_name": metric.policy_name, "scenario_name": metric.scenario_name,
        "wave_index": wave.wave_index, "time": wave.time,
        "disturbance": _disturbance_desc(wave.disturbance),
        "pre_q": wave.pre_q, "post_disturbance_q": wave.post_disturbance_q,
        "newly_affected_task_ids": ";".join(wave.newly_affected_task_ids),
        "unsatisfied_task_ids": ";".join(wave.unsatisfied_task_ids),
        "preempted_previous_wave": wave.preempted_previous_wave,
        "plan_status": wave.plan_status, "decision_time": wave.decision_time,
        "activation_time": wave.activation_time, "cancelled_time": wave.cancelled_time,
        "wave_affected_recovery": wave.wave_affected_recovery,
        "wave_full_recovery": wave.wave_full_recovery,
        "wave_reconfig_time": wave.wave_reconfig_time,
        "post_wave_feasibility": wave.post_wave_feasibility.value,
        "examined": wave.examined,
    }


def _multi_timeline_rows(metric: MultiWaveMetrics) -> list[dict[str, object]]:
    rows = []
    for mode, result in (("reconfig", metric.reconfig_result),
                         ("no_reconfig", metric.baseline_result)):
        for sample in result.samples:
            rows.append({
                "policy_name": metric.policy_name, "scenario_name": metric.scenario_name,
                "mode": mode, "time": sample.time, "event": sample.kind.value.lower(),
                "q_value": sample.q,
                "satisfied_tasks": sum(sample.task_satisfaction.values()),
                "total_tasks": len(result.network.tasks),
            })
        if result.samples[-1].time < result.horizon:
            last = result.samples[-1]
            rows.append({
                "policy_name": metric.policy_name, "scenario_name": metric.scenario_name,
                "mode": mode, "time": result.horizon, "event": "horizon",
                "q_value": last.q,
                "satisfied_tasks": sum(last.task_satisfaction.values()),
                "total_tasks": len(result.network.tasks),
            })
    return rows


def _multi_log(reports: dict[str, tuple[MultiWaveMetrics, ...]],
               *, created_at: str, run_name: str) -> str:
    lines = ["SSW 阶段 3B 连续扰动审计日志", f"创建时间: {created_at}",
             f"实验名称: {run_name}", "S_persist 无跨波有效转移时记 N/A。"]
    for name, metrics in reports.items():
        lines.extend(["", f"策略: {name}"])
        for metric in metrics:
            persistence = ("N/A" if metric.reconfig_persistence_ratio is None
                           else f"{metric.reconfig_persistence_ratio:.6f}")
            lines.append(
                f"  {metric.scenario_name}: R_rec={metric.r_rec:.6f}, "
                f"R_no={metric.r_no:.6f}, ΔR={metric.delta_r:+.6f}, "
                f"Q_final={metric.final_quality:.6f}, Q_min={metric.min_quality:.6f}, "
                f"N_cancel={metric.cancelled_plan_count}, "
                f"S_persist={persistence}(n={metric.persistence_sample_count})")
            for wave in metric.waves:
                ratio = ("N/A" if wave.wave_affected_recovery is None
                         else f"{wave.wave_affected_recovery:.6f}")
                lines.append(
                    f"    W{wave.wave_index}@{wave.time:g}s "
                    f"{_disturbance_desc(wave.disturbance)} | "
                    f"N_k={wave.newly_affected_task_ids} U_k={wave.unsatisfied_task_ids} | "
                    f"F_w={wave.post_wave_feasibility.value} | "
                    f"状态={wave.plan_status} | 取消前波={wave.preempted_previous_wave} | "
                    f"ρ_k={ratio} | T_k={wave.wave_reconfig_time if wave.wave_reconfig_time is not None else 'N/A'}")
    return "\n".join(lines) + "\n"


def run_and_save_multi_wave_comparison(
    scenarios: Iterable[MultiWaveScenario],
    policies: Iterable[ReconfigurationPolicy] | dict[str, ReconfigurationPolicy], *,
    output_root: str | Path = "outputs", run_name: str = "stage3b_multi_wave",
    feasibility_budget: int = 100_000, plot: bool = True,
    formats: tuple[str, ...] = ("png", "svg"),
) -> SavedMultiWaveComparison:
    """先完成全部场景与策略评估，再创建对照输出目录。"""
    formats = tuple(formats)
    if type(feasibility_budget) is not int:
        raise ValueError("feasibility_budget must be an integer")
    _validate_options(feasibility_budget, formats, 1)
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    pairs = tuple(policies.items()) if isinstance(policies, dict) else tuple(
        (type(policy).__name__, policy) for policy in policies)
    if (not pairs or any(not isinstance(name, str) or not name or policy is None
                         for name, policy in pairs)
            or len({name for name, _ in pairs}) != len(pairs)):
        raise ValueError("policies must have unique nonempty names")
    prepared = tuple(_prepare_multi_wave_scenario(scenario, feasibility_budget)
                     for scenario in scenarios)
    reports = {name: tuple(_evaluate_multi_wave_with_prepared(scenario, policy, shared)
                           for scenario, shared in zip(scenarios, prepared))
               for name, policy in pairs}
    now = datetime.now().astimezone()
    output_dir = _create_run_dir(output_root, run_name, now.strftime("%Y%m%d_%H%M%S"))
    warnings: list[str] = []
    figures: tuple[Path, ...] = ()
    available = importlib.util.find_spec("matplotlib") is not None
    if not plot:
        warnings.append("已跳过绘图（plot=False）。")
    elif not available:
        warnings.append("matplotlib 未安装，已跳过绘图；数据文件已保存。")
    else:
        from .plotting import render_multi_wave_figures
        try:
            figures = render_multi_wave_figures(reports, output_dir, formats)
        except ImportError:
            available = False
            warnings.append("matplotlib 无法导入，已跳过绘图；数据文件已保存。")
    created_at = now.isoformat(timespec="seconds")
    git_commit, git_dirty = _git_info()
    meta = {"created_at": created_at, "run_name": run_name, "mode": "multi_wave",
            "policy_names": tuple(reports), "scenario_count": len(scenarios),
            "feasibility_budget": feasibility_budget, "git_commit": git_commit,
            "git_dirty": git_dirty, "plot_enabled": plot,
            "matplotlib_available": available,
            "figures": [path.relative_to(output_dir).as_posix() for path in figures]}
    files = {name: output_dir / name for name in (
        "run_meta.json", "run.log", "multi_wave_summary.json",
        "multi_wave_metrics.csv", "multi_wave_waves.csv",
        "multi_wave_timelines.csv")}
    files["run_meta.json"].write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    files["run.log"].write_text(_multi_log(reports, created_at=created_at,
                                            run_name=run_name), encoding="utf-8")
    files["multi_wave_summary.json"].write_text(json.dumps(
        {"reports": {name: [{"metrics": _multi_metric_row(metric),
                             "waves": [asdict(wave) for wave in metric.waves]}
                            for metric in metrics]
                     for name, metrics in reports.items()}},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(files["multi_wave_metrics.csv"], _MULTI_METRIC_COLUMNS,
               ({key: "" if value is None else value
                 for key, value in _multi_metric_row(metric).items()}
                for metrics in reports.values() for metric in metrics))
    _write_csv(files["multi_wave_waves.csv"], _MULTI_WAVE_COLUMNS,
               ({key: "" if value is None else value
                 for key, value in _multi_wave_row(metric, wave).items()}
                for metrics in reports.values() for metric in metrics for wave in metric.waves))
    _write_csv(files["multi_wave_timelines.csv"], _MULTI_TIMELINE_COLUMNS,
               (row for metrics in reports.values() for metric in metrics
                for row in _multi_timeline_rows(metric)))
    return SavedMultiWaveComparison(output_dir, tuple(reports), reports, files,
                                    figures, tuple(warnings))


@dataclass(frozen=True)
class SavedScaleBenchmark:
    output_dir: Path
    result: ScaleBenchmarkResult
    files: dict[str, Path]
    figures: tuple[Path, ...]
    warnings: tuple[str, ...]


_SCALE_COLUMNS = tuple(field.name for field in fields(ScalePolicyMetrics))


def run_and_save_scale_benchmark(
    scales: Iterable[int] = (20, 50, 100, 250, 500),
    policies: Iterable[ReconfigurationPolicy] | None = None, *,
    replicates: int = 10, disturbance_ratio: float = 0.10,
    feasibility_budget: int = 2_000, seed: int = 42,
    output_root: str | Path = "outputs", run_name: str = "stage4_scale",
    plot: bool = True, formats: tuple[str, ...] = ("png", "svg"),
) -> SavedScaleBenchmark:
    """完成五档内存/耗时实测后，再导出审计结果。"""
    formats = tuple(formats)
    _validate_options(feasibility_budget, formats, 1)
    result = run_scale_benchmark(
        scales, policies, replicates=replicates,
        disturbance_ratio=disturbance_ratio,
        feasibility_budget=feasibility_budget, seed=seed)
    now = datetime.now().astimezone()
    output_dir = _create_run_dir(output_root, run_name, now.strftime("%Y%m%d_%H%M%S"))
    warnings: list[str] = []
    figures: tuple[Path, ...] = ()
    available = importlib.util.find_spec("matplotlib") is not None
    if not plot:
        warnings.append("已跳过绘图（plot=False）。")
    elif not available:
        warnings.append("matplotlib 未安装，已跳过绘图；数据文件已保存。")
    else:
        from .plotting import render_scale_figures
        try:
            figures = render_scale_figures(result, output_dir, formats)
        except ImportError:
            available = False
            warnings.append("matplotlib 无法导入，已跳过绘图；数据文件已保存。")
    created_at = now.isoformat(timespec="seconds")
    git_commit, git_dirty = _git_info()
    meta = {"created_at": created_at, "run_name": run_name,
            "mode": "scale_benchmark", "scales": result.scales,
            "replicates": result.replicates,
            "disturbance_ratio": result.disturbance_ratio,
            "feasibility_budget": result.feasibility_budget,
            "seed": result.seed, "policy_names": result.policy_names,
            "git_commit": git_commit, "git_dirty": git_dirty,
            "plot_enabled": plot, "matplotlib_available": available,
            "figures": [path.relative_to(output_dir).as_posix() for path in figures]}
    files = {name: output_dir / name for name in (
        "run_meta.json", "run.log", "scale_benchmark.json", "scale_benchmark.csv")}
    files["run_meta.json"].write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    log = ["SSW 第四阶段第 1 轮规模摸底实测", f"创建时间: {created_at}",
           f"规模: {result.scales} | 每档扰动数: {result.replicates} | "
           f"可行性预算: {result.feasibility_budget}",
           "UNKNOWN 计入 P_unk；性能与内存为本次运行实测，不代表普遍上界。"]
    for row in result.metrics:
        cpu = "N/A" if row.mean_policy_compute_ms is None else f"{row.mean_policy_compute_ms:.3f}ms"
        log.append(
            f"{row.num_nodes}节点/{row.num_resources}资源/{row.num_links}连边/"
            f"{row.num_tasks}任务 | {row.policy_name} | "
            f"T_cpu={cpu} | T_feas={row.mean_feasibility_ms:.3f}ms | "
            f"批量耗时={row.batch_elapsed_s:.3f}s | 峰值内存={row.peak_memory_mb:.3f}MB | "
            f"P_unk={row.p_unk:.3f}, P_pot=[{row.p_pot_low:.3f},{row.p_pot_upper:.3f}] | "
            f"P_act={row.p_act:.3f}, ρ_aff={row.mean_affected_recovery:.3f}, "
            f"R_rec={row.mean_r_rec:.3f}, ΔR={row.mean_delta_r:+.3f}")
    files["run.log"].write_text("\n".join(log) + "\n", encoding="utf-8")
    files["scale_benchmark.json"].write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    _write_csv(files["scale_benchmark.csv"], _SCALE_COLUMNS,
               ({name: "" if getattr(row, name) is None else getattr(row, name)
                 for name in _SCALE_COLUMNS} for row in result.metrics))
    return SavedScaleBenchmark(output_dir, result, files, figures, tuple(warnings))


@dataclass(frozen=True)
class SavedExp3Results:
    output_dir: Path
    attack_gradient: AttackGradientResult
    delay_sensitivity: DelaySensitivityResult
    files: dict[str, Path]
    figures: tuple[Path, ...]
    warnings: tuple[str, ...]


def run_and_save_exp3(
    *, num_nodes: int = 100, replicates: int = 20, seed: int = 42,
    modes: tuple[str, ...] = ("random", "hub", "function_D", "area_jamming"),
    intensities: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40),
    attack_mode: str = "hub", intensity: float = 0.15,
    slot_penalties: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50),
    distance_penalty: float = 0.02, base_delay: float = 1.0,
    decision_delay: float = 1.0, policies: Iterable[ReconfigurationPolicy] | None = None,
    output_root: str | Path = "outputs", run_name: str = "stage4_exp3",
    plot: bool = True, formats: tuple[str, ...] = ("png", "svg"),
) -> SavedExp3Results:
    """完成实验 3.1/3.2 后落盘；参数化假设模型（非实测装备延迟）。"""
    formats = tuple(formats)
    _validate_options(0, formats, 1)
    policies = tuple(policies) if policies is not None else None
    gradient = run_attack_gradient_experiment(
        num_nodes=num_nodes, modes=modes, intensities=intensities,
        replicates=replicates, policies=policies, seed=seed)
    delay = run_delay_sensitivity_experiment(
        num_nodes=num_nodes, attack_mode=attack_mode, intensity=intensity,
        replicates=replicates, slot_penalties=slot_penalties,
        distance_penalty=distance_penalty, base_delay=base_delay,
        decision_delay=decision_delay, policies=policies, seed=seed)
    now = datetime.now().astimezone()
    output_dir = _create_run_dir(output_root, run_name, now.strftime("%Y%m%d_%H%M%S"))
    warnings: list[str] = []
    figures: tuple[Path, ...] = ()
    available = importlib.util.find_spec("matplotlib") is not None
    if not plot:
        warnings.append("已跳过绘图（plot=False）。")
    elif not available:
        warnings.append("matplotlib 未安装，已跳过绘图；数据文件已保存。")
    else:
        from .plotting import render_exp3_figures
        try:
            figures = render_exp3_figures(gradient, delay, output_dir, formats)
        except ImportError:
            available = False
            warnings.append("matplotlib 无法导入，已跳过绘图；数据文件已保存。")
    created_at = now.isoformat(timespec="seconds")
    git_commit, git_dirty = _git_info()
    meta = {
        "created_at": created_at, "run_name": run_name, "mode": "stage4_exp3",
        "num_nodes": num_nodes, "num_resources": gradient.num_resources,
        "num_tasks": gradient.num_tasks, "replicates": replicates,
        "attack_modes": gradient.modes, "attack_intensities": gradient.intensities,
        "gradient_horizon": gradient.horizon,
        "gradient_max_reconfig_time": gradient.max_reconfig_time,
        "delay_attack_mode": delay.attack_mode, "delay_attack_intensity": delay.intensity,
        "delay_assumption": "参数化假设模型（非实测装备延迟）",
        "base_delay": delay.base_delay, "decision_delay": delay.decision_delay,
        "slot_penalties": delay.slot_penalties,
        "distance_penalty": delay.distance_penalty,
        "max_reconfig_time": delay.max_reconfig_time,
        "delay_horizon": delay.horizon,
        "policy_names": gradient.policy_names,
        "git_commit": git_commit, "git_dirty": git_dirty,
        "plot_enabled": plot, "matplotlib_available": available,
        "figures": [path.relative_to(output_dir).as_posix() for path in figures],
    }
    files = {name: output_dir / name for name in (
        "run_meta.json", "run.log", "attack_gradient.json", "attack_gradient.csv",
        "delay_sensitivity.json", "delay_sensitivity.csv")}
    files["run_meta.json"].write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["SSW 第四阶段实验组 3 审计日志", f"创建时间: {created_at}",
             f"网络: {num_nodes}节点 / {gradient.num_resources}资源 / {gradient.num_tasks}任务",
             f"重复: {replicates}轮；同单元三策略共用扰动与无重构基线。",
             "切换时延为参数化假设模型（非实测装备延迟）。",
             "标准差为重复样本的总体标准差；无有效样本记 N/A。", "", "实验 3.1 攻击梯度:"]

    def metric_text(row, names: tuple[str, ...]) -> str:
        parts = []
        for name in names:
            mean, std = getattr(row, f"{name}_mean"), getattr(row, f"{name}_std")
            parts.append(f"{name}=" + ("N/A" if mean is None else f"{mean:.3f}±{std:.3f}"))
        return ", ".join(parts)

    for cell in gradient.cells:
        lines.append(
            f"{cell.attack_mode} f={cell.intensity:.2f} {cell.policy_name}: "
            + metric_text(cell, ("r_rec", "delta_r", "affected_recovery", "p_act",
                                 "p_eff", "reconfig_time", "overtime_rate",
                                 "binding_churn", "policy_compute_ms")))
    lines.extend(["", "实验 3.2 时延敏感性（参数化假设模型，非实测装备延迟）:"])
    for point in delay.points:
        lines.append(
            f"{point.profile_label} {point.policy_name}: "
            + metric_text(point, ("r_rec", "delta_r", "affected_recovery", "p_act",
                                  "reconfig_time", "overtime_rate", "binding_churn")))
    files["run.log"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    files["attack_gradient.json"].write_text(
        json.dumps(asdict(gradient), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    files["delay_sensitivity.json"].write_text(
        json.dumps(asdict(delay), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    _write_csv(files["attack_gradient.csv"],
               tuple(field.name for field in fields(GradientCellStats)),
               ({key: "" if value is None else value for key, value in asdict(cell).items()}
                for cell in gradient.cells))
    _write_csv(files["delay_sensitivity.csv"],
               tuple(field.name for field in fields(DelaySensitivityPoint)),
               ({key: "" if value is None else value for key, value in asdict(point).items()}
                for point in delay.points))
    return SavedExp3Results(output_dir, gradient, delay, files, figures, tuple(warnings))


@dataclass(frozen=True)
class SavedExp45Results:
    output_dir: Path
    architecture: ArchitectureComparisonResult
    correlation: IndicatorCorrelationResult
    sensitivity: IndicatorSensitivityResult
    files: dict[str, Path]
    figures: tuple[Path, ...]
    warnings: tuple[str, ...]


def run_and_save_exp4_5(
    *, num_nodes: int = 100, replicates: int = 15,
    multi_wave_replicates: int = 10, analysis_nodes: int = 30,
    analysis_replicates: int = 6, sensitivity_replicates: int = 8,
    analysis_feasibility_budget: int = 500, seed: int = 42,
    output_root: str | Path = "outputs", run_name: str = "stage4_exp4_5",
    plot: bool = True, formats: tuple[str, ...] = ("png", "svg"),
) -> SavedExp45Results:
    """全部计算成功后才创建目录；空值在 CSV 留空，在 JSON 保持 null。"""
    formats = tuple(formats)
    _validate_options(0, formats, 1)
    architecture = run_architecture_comparison_experiment(
        num_nodes=num_nodes, replicates=replicates,
        multi_wave_replicates=multi_wave_replicates, seed=seed)
    correlation = run_indicator_correlation_analysis(
        num_nodes=analysis_nodes, replicates=analysis_replicates,
        feasibility_budget=analysis_feasibility_budget, seed=seed)
    sensitivity = run_indicator_sensitivity_analysis(
        num_nodes=analysis_nodes, replicates=sensitivity_replicates,
        feasibility_budget=analysis_feasibility_budget, seed=seed)
    now = datetime.now().astimezone()
    output_dir = _create_run_dir(output_root, run_name, now.strftime("%Y%m%d_%H%M%S"))
    warnings: list[str] = []
    figures: tuple[Path, ...] = ()
    available = importlib.util.find_spec("matplotlib") is not None
    if not plot:
        warnings.append("已跳过绘图（plot=False）。")
    elif not available:
        warnings.append("matplotlib 未安装，已跳过绘图；数据文件已保存。")
    else:
        from .plotting import render_exp45_figures
        try:
            figures = render_exp45_figures(architecture, correlation,
                                           sensitivity, output_dir, formats)
        except ImportError:
            available = False
            warnings.append("matplotlib 无法导入，已跳过绘图；数据文件已保存。")
    created_at = now.isoformat(timespec="seconds")
    git_commit, git_dirty = _git_info()
    meta = {
        "created_at": created_at, "run_name": run_name, "mode": "stage4_exp4_5",
        "num_nodes": num_nodes, "replicates": replicates,
        "multi_wave_replicates": multi_wave_replicates,
        "analysis_nodes": analysis_nodes,
        "analysis_replicates": analysis_replicates,
        "sensitivity_replicates": sensitivity_replicates,
        "analysis_feasibility_budget": analysis_feasibility_budget,
        "architecture_feasibility_budget": architecture.feasibility_budget,
        "budget_verified": True, "architectures": architecture.architectures,
        "attack_modes": architecture.attack_modes,
        "policy_names": architecture.policy_names,
        "git_commit": git_commit, "git_dirty": git_dirty,
        "plot_enabled": plot, "matplotlib_available": available,
        "figures": [path.relative_to(output_dir).as_posix() for path in figures],
    }
    files = {name: output_dir / name for name in (
        "run_meta.json", "run.log", "architecture_budget_check.json",
        "architecture_single_wave.csv", "architecture_single_wave.json",
        "architecture_multi_wave.csv", "architecture_multi_wave.json",
        "indicator_correlation_20x20.csv", "indicator_correlation.json",
        "indicator_sensitivity.csv", "indicator_sensitivity.json")}
    files["run_meta.json"].write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files["architecture_budget_check.json"].write_text(
        json.dumps({"verified": True, "architectures": architecture.budget_check},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files["architecture_single_wave.json"].write_text(
        json.dumps([asdict(row) for row in architecture.single_wave],
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files["architecture_multi_wave.json"].write_text(
        json.dumps([asdict(row) for row in architecture.multi_wave],
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files["indicator_correlation.json"].write_text(
        json.dumps(asdict(correlation), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    files["indicator_sensitivity.json"].write_text(
        json.dumps(asdict(sensitivity), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    _write_csv(files["architecture_single_wave.csv"],
               tuple(field.name for field in fields(ArchitectureSingleWaveStats)),
               ({key: "" if value is None else value for key, value in asdict(row).items()}
                for row in architecture.single_wave))
    _write_csv(files["architecture_multi_wave.csv"],
               tuple(field.name for field in fields(ArchitectureMultiWaveStats)),
               ({key: "" if value is None else value for key, value in asdict(row).items()}
                for row in architecture.multi_wave))
    _write_csv(files["indicator_correlation_20x20.csv"],
               ("indicator",) + correlation.codes,
               ({"indicator": code,
                 **{other: "" if rho is None else rho
                    for other, rho in zip(correlation.codes, row)}}
                for code, row in zip(correlation.codes, correlation.matrix)))
    _write_csv(files["indicator_sensitivity.csv"],
               tuple(field.name for field in fields(SensitivityEntry)),
               ({key: "" if value is None else value for key, value in asdict(row).items()}
                for row in sensitivity.entries))

    def display(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.3f}"

    log = ["SSW 第四阶段实验组 4/5 审计日志", f"创建时间: {created_at}",
           "三构型五项预算硬校验: 通过（节点 ID/坐标、资源数、S/D/A 容量、启用边数、任务集合）",
           "结构潜力 A2~A5 基于初始网络；UNKNOWN 不冒充不可行。",
           "相关性零方差或有效配对不足三对记 N/A；时延为参数化假设模型（非实测装备延迟）。",
           "", "预算核验表:"]
    for name, summary in architecture.budget_check.items():
        log.append(f"{name}: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
    log.extend(["", "结构潜力:"])
    for row in architecture.structural:
        log.append(f"{row.architecture}: A2={row.capacity_redundancy:.3f}, "
                   f"A3={row.node_dispersion:.3f}, "
                   f"A4={row.local_resource_replacement_coverage:.3f}, "
                   f"A5={display(row.task_link_bypass_coverage)}")
    log.extend(["", "单波次客观对比（均值；标准差见 CSV/JSON）:"])
    for row in architecture.single_wave:
        log.append(f"{row.architecture}/{row.attack_mode}/{row.policy_name}: "
                   f"R_rec={display(row.r_rec_mean)}±{display(row.r_rec_std)}, "
                   f"ρ_aff={display(row.affected_recovery_mean)}±"
                   f"{display(row.affected_recovery_std)}, "
                   f"P_act={display(row.p_act_mean)}, "
                   f"F={row.feasible_count}/{row.infeasible_count}/{row.unknown_count}")
    log.extend(["", "三波连续打击客观对比:"])
    for row in architecture.multi_wave:
        log.append(f"{row.architecture}/{row.policy_name}: "
                   f"R_rec={display(row.r_rec_mean)}±{display(row.r_rec_std)}, "
                   f"Q_final={display(row.final_quality_mean)}, "
                   f"Q_min={display(row.min_quality_mean)}, "
                   f"S_persist={display(row.reconfig_persistence_ratio_mean)}"
                   f"(n={row.persistence_sample_count_total})")
    log.extend(["", "强相关指标对（|ρ_s|≥0.85）:"])
    log.extend(f"{pair.left}/{pair.right}: ρ_s={pair.rho:+.3f}, n={pair.paired_count}"
               for pair in correlation.strong_pairs)
    log.extend(["", "单因素响应数量（sensitive / insensitive / N/A）:"])
    for factor in sensitivity.factor_names:
        counts = {label: sum(entry.factor == factor and entry.response == label
                             for entry in sensitivity.entries)
                  for label in ("sensitive", "insensitive", "N/A")}
        log.append(f"{factor}: {counts}")
    log.extend(["", "短板归因（均由实际指标计算）:"])
    for case in sensitivity.attribution_cases:
        log.append(f"{case.category} | {case.source_condition} | "
                   f"{case.key_metrics} | {case.optimization_direction}")
    files["run.log"].write_text("\n".join(log) + "\n", encoding="utf-8")
    return SavedExp45Results(output_dir, architecture, correlation, sensitivity,
                             files, figures, tuple(warnings))
