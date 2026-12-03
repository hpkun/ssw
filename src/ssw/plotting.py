"""仅在调用时导入 matplotlib 的无界面结果绘图。"""

from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .metrics import MultiScenarioSummary
    from .reporting import ScenarioRecord
    from .simulation import SimulationResult
    from .indicators import IndicatorReport
    from .indicators import MultiWaveMetrics
    from .scaling import ScaleBenchmarkResult
    from .experiments import AttackGradientResult, DelaySensitivityResult
    from .architectures import ArchitectureComparisonResult
    from .analysis import IndicatorCorrelationResult, IndicatorSensitivityResult


def _new_figure(width: float, height: float) -> "Figure":
    # Figure + Agg 不创建 GUI 窗口；字体回退兼顾 Windows 与 Linux。
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _timeline_points(result: "SimulationResult") -> tuple[list[float], list[float]]:
    times = [sample.time for sample in result.samples]
    values = [sample.q for sample in result.samples]
    if times[-1] < result.horizon:
        times.append(result.horizon)
        values.append(values[-1])
    return times, values


def _q_at(result: "SimulationResult", time: float) -> float:
    value = result.samples[0].q
    for sample in result.samples:
        if sample.time > time:
            break
        value = sample.q
    return value


def _draw_timeline(axis, record: "ScenarioRecord") -> None:
    from .simulation import EventKind

    rec, no = record.reconfig_result, record.baseline_result
    rec_times, rec_values = _timeline_points(rec)
    no_times, no_values = _timeline_points(no)
    axis.step(rec_times, rec_values, where="post", color="#1768ac",
              linewidth=2, label="有重构")
    axis.step(no_times, no_values, where="post", color="#b34a3c",
              linestyle="--", linewidth=2, label="不重构")
    breaks = sorted({0.0, rec.horizon} | {s.time for s in rec.samples}
                    | {s.time for s in no.samples})
    axis.fill_between(breaks, [_q_at(no, t) for t in breaks],
                      [_q_at(rec, t) for t in breaks], step="post",
                      color="#82b1d8", alpha=0.32, label="功能差值")
    axis.axvline(rec.disturbance_time, color="#444444", linestyle=":",
                 linewidth=1.4, label="扰动")
    activation = next((s.time for s in rec.samples if s.kind == EventKind.ACTIVATION), None)
    if activation is not None:
        axis.axvline(activation, color="#16805d", linestyle="-.",
                     linewidth=1.4, label="配置生效")
    if rec.max_reconfig_time is not None:
        axis.axvline(rec.disturbance_time + rec.max_reconfig_time,
                     color="#7b4b9a", linestyle="--", linewidth=1.3,
                     label="时限")
    axis.text(0.03, 0.96, f"ΔR = {record.comparison.delta_r:+.3f}",
              transform=axis.transAxes, va="top", fontsize=10)
    axis.set(xlim=(0, rec.horizon), ylim=(-0.03, 1.08),
             xlabel="时间 (s)", ylabel="任务功能满足度 Q(t)", title=record.name)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower right", fontsize=8)


def _save_figure(figure: "Figure", directory: Path, stem: str,
                 formats: tuple[str, ...]) -> tuple[Path, ...]:
    paths = []
    for fmt in formats:
        path = directory / f"{stem}.{fmt}"
        figure.savefig(path, dpi=300 if fmt == "png" else None,
                       format=fmt, bbox_inches="tight")
        paths.append(path)
    return tuple(paths)


def _timeline_figure(records: tuple["ScenarioRecord", ...], is_batch: bool,
                     max_timeline_plots: int) -> "Figure":
    shown = records[:max_timeline_plots] if is_batch else records
    columns = min(2, len(shown)) if is_batch else 1
    rows = ceil(len(shown) / columns)
    figure = _new_figure(7.5 * columns, 4.7 * rows + (0.5 if is_batch else 0))
    axes = figure.subplots(rows, columns, squeeze=False)
    for index, record in enumerate(shown):
        _draw_timeline(axes[index // columns][index % columns], record)
    for index in range(len(shown), rows * columns):
        axes[index // columns][index % columns].set_visible(False)
    if is_batch:
        extra = f"（显示前 {len(shown)} / {len(records)} 个场景）" if len(shown) < len(records) else ""
        figure.suptitle("多场景效能演化与韧性对比" + extra, fontsize=15)
    return figure


def _resilience_figure(records: tuple["ScenarioRecord", ...]) -> "Figure":
    figure = _new_figure(max(8, len(records) * 2.2), 5.5)
    axis = figure.subplots()
    centers = list(range(len(records)))
    left = [x - 0.19 for x in centers]
    right = [x + 0.19 for x in centers]
    axis.bar(left, [r.comparison.r_no for r in records], width=0.36,
             color="#b34a3c", label="不重构 R_no")
    axis.bar(right, [r.comparison.r_rec for r in records], width=0.36,
             color="#1768ac", label="有重构 R_rec")
    for x, record in zip(centers, records):
        status = record.feasibility_result.status.value[0]
        axis.text(x, max(record.comparison.r_no, record.comparison.r_rec) + 0.035,
                  f"ΔR={record.comparison.delta_r:+.3f}\nF/Y={status}/{int(record.actual_success)}",
                  ha="center", va="bottom", fontsize=9)
    axis.set_xticks(centers, [r.name for r in records], rotation=25, ha="right")
    axis.set(ylabel="韧性 R", ylim=(0, 1.22), title="多场景韧性对比")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper left")
    return figure


def _potential_figure(summary: "MultiScenarioSummary") -> "Figure":
    figure = _new_figure(8, 5.4)
    axis = figure.subplots()
    axis.bar(0, summary.p_pot_lower, width=0.62, color="#1768ac",
             label="潜在可行率下界")
    if summary.p_unk > 0:
        axis.bar(0, summary.p_pot_upper - summary.p_pot_lower,
                 bottom=summary.p_pot_lower, width=0.62, color="#dce8f2",
                 edgecolor="#1768ac", hatch="///", label="未知区间")
        axis.text(0, summary.p_pot_upper + 0.035, f"P_unk={summary.p_unk:.3f}",
                  ha="center", fontsize=10)
    axis.bar(1, summary.p_act, width=0.62, color="#16805d", label="完整实际恢复率")
    axis.bar(2, summary.mean_affected_recovery, width=0.62,
             color="#d99530", label="平均受扰恢复比例")
    for x, value in ((0, summary.p_pot_lower), (1, summary.p_act),
                     (2, summary.mean_affected_recovery)):
        axis.text(x, value + 0.018, f"{value:.3f}", ha="center", fontsize=10)
    axis.set_xticks([0, 1, 2], ["P_pot", "P_act", "mean ρ_aff"])
    axis.set(ylabel="比例", ylim=(0, 1.13), title="重构潜力与实际表现")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper right")
    return figure


def render_figures(
    records: tuple["ScenarioRecord", ...], summary: "MultiScenarioSummary | None",
    output_dir: Path, formats: tuple[str, ...], *, max_timeline_plots: int = 6,
) -> tuple[Path, ...]:
    """按需导入 matplotlib 并保存阶跃图；缺失时向调用方抛出 ImportError。"""
    # 在创建 figures/ 前触发可选依赖导入。
    timeline = _timeline_figure(records, summary is not None, max_timeline_plots)
    directory = output_dir / "figures"
    directory.mkdir()
    paths = list(_save_figure(
        timeline, directory,
        "fig1_q_timeline_grid" if summary is not None else "fig1_q_timeline", formats,
    ))
    if summary is not None:
        paths.extend(_save_figure(_resilience_figure(records), directory,
                                  "fig2_scenario_resilience", formats))
        paths.extend(_save_figure(_potential_figure(summary), directory,
                                  "fig3_potential_vs_actual", formats))
    return tuple(paths)


def _grouped_metrics(axis, reports: dict[str, "IndicatorReport"],
                     fields: tuple[str, ...], labels: tuple[str, ...], title: str) -> None:
    names = tuple(reports)
    width = 0.78 / len(names)
    palette = ("#b34a3c", "#1768ac", "#16805d", "#d99530", "#7b4b9a")
    for pidx, name in enumerate(names):
        labeled = False
        for midx, field in enumerate(fields):
            x = midx - 0.39 + width * (pidx + 0.5)
            value = getattr(reports[name], field)
            if value is None:
                axis.text(x, 0.02, "N/A", ha="center", va="bottom",
                          rotation=90, fontsize=8, color="#555555")
            else:
                axis.bar(x, value, width=width * 0.9, color=palette[pidx % len(palette)],
                         label=name if not labeled else None)
                labeled = True
    axis.set_xticks(range(len(labels)), labels)
    axis.set(xlim=(-0.5, len(labels) - 0.5), ylim=(0, 1.08),
             ylabel="比例 / 无量纲数值", title=title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper right", fontsize=8)


def render_policy_comparison_figures(
    reports: dict[str, "IndicatorReport"], output_dir: Path,
    formats: tuple[str, ...],
) -> tuple[Path, ...]:
    """按同量纲分组绘制策略指标；秒和毫秒只列于图注。"""
    figure4 = _new_figure(12, 5.8)
    _grouped_metrics(
        figure4.subplots(), reports,
        ("p_act", "p_eff", "mean_affected_recovery",
         "proven_feasible_realization_rate", "mean_r_rec", "mean_delta_r"),
        ("B1 P_act", "B2 P_eff", "B3 ρ_aff", "B4 η_feas", "C1 R_rec", "C2 ΔR"),
        "策略恢复与韧性表现")
    figure5 = _new_figure(15, 6.6)
    left, right = figure5.subplots(1, 2)
    _grouped_metrics(left, reports,
                     ("mean_delta_r", "resilience_loss_recovery_ratio"),
                     ("C2 ΔR", "C3 γ_R"), "恢复收益")
    _grouped_metrics(right, reports,
                     ("mean_binding_churn", "mean_healthy_preservation",
                      "mean_post_max_utilization", "mean_post_capacity_margin"),
                     ("D1 C_churn", "D2 S_keep", "D3 U_max", "D4 M_rem"),
                     "重构代价与期末资源状态")
    def fmt(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.3f}"
    timing = " | ".join(
        f"{name}: C4={fmt(report.mean_reconfig_time)} s, "
        f"D5={fmt(report.mean_policy_compute_ms)} ms"
        for name, report in reports.items())
    figure5.suptitle("时间指标独立列示 — " + timing, fontsize=10)
    directory = output_dir / "figures"
    directory.mkdir()
    return (_save_figure(figure4, directory, "fig4_policy_comparison", formats)
            + _save_figure(figure5, directory, "fig5_gain_vs_cost", formats))


def render_multi_wave_figures(
    reports: dict[str, tuple["MultiWaveMetrics", ...]], output_dir: Path,
    formats: tuple[str, ...],
) -> tuple[Path, ...]:
    """绘制多波效能阶跃轨迹与全过程韧性；不对不同量纲做归一化。"""
    from statistics import fmean

    from .simulation import EventKind

    palette = ("#b34a3c", "#1768ac", "#16805d", "#d99530", "#7b4b9a")
    names = tuple(reports)
    scenario_count = len(next(iter(reports.values())))
    timeline = _new_figure(16, 10)
    axes = timeline.subplots(2, 2, squeeze=False)
    for index in range(4):
        axis = axes[index // 2][index % 2]
        if index >= scenario_count:
            axis.set_visible(False)
            continue
        first = reports[names[0]][index]
        for wave in first.reconfig_result.waves:
            axis.axvline(wave.time, color="#777777", linestyle="--", alpha=0.65)
        for wave_index, wave in enumerate(first.reconfig_result.waves, 1):
            axis.text(wave.time, 1.025, f"W{wave_index}", ha="left", va="bottom",
                      fontsize=8, color="#555555")
        for pidx, name in enumerate(names):
            metric = reports[name][index]
            result = metric.reconfig_result
            times, values = _timeline_points(result)
            color = palette[pidx % len(palette)]
            axis.step(times, values, where="post", color=color, linewidth=1.8,
                      label=name)
            for sample in result.samples:
                if sample.kind == EventKind.CANCELLED:
                    axis.plot(sample.time, sample.q, marker="x", color=color,
                              markersize=10, markeredgewidth=2)
        axis.set(xlim=(0, first.reconfig_result.horizon), ylim=(-0.03, 1.09),
                 xlabel="时间 (s)", ylabel="Q(t)", title=first.scenario_name)
        axis.grid(alpha=0.2)
        axis.legend(loc="lower right", fontsize=8)
    timeline.suptitle("连续多波扰动下的任务效能；× 表示在途方案取消", fontsize=14)

    resilience = _new_figure(16, 7.5)
    left, right = resilience.subplots(1, 2)
    centers = list(range(scenario_count))
    width = 0.78 / len(names)
    for pidx, name in enumerate(names):
        positions = [x - 0.39 + width * (pidx + 0.5) for x in centers]
        color = palette[pidx % len(palette)]
        left.bar(positions, [m.r_rec for m in reports[name]], width=width * 0.9,
                 color=color, label=name)
        right.bar(positions, [m.delta_r for m in reports[name]], width=width * 0.9,
                  color=color, label=name)
    labels = [m.scenario_name for m in reports[names[0]]]
    for axis, title, ylabel in ((left, "全过程韧性", "R_rec"),
                                (right, "净韧性增益", "ΔR")):
        axis.set_xticks(centers, labels, rotation=18, ha="right")
        axis.set(title=title, ylabel=ylabel)
        axis.axhline(0, color="#444444", linewidth=1)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=8)
    deltas = [metric.delta_r for metrics in reports.values() for metric in metrics]
    right.set_ylim(min(0, min(deltas)) - 0.04, max(0, max(deltas)) + 0.08)

    def fmt(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.3f}"

    captions = []
    for name, metrics in reports.items():
        sample_count = sum(metric.persistence_sample_count for metric in metrics)
        persist = (sum(metric.reconfig_persistence_ratio * metric.persistence_sample_count
                       for metric in metrics if metric.reconfig_persistence_ratio is not None)
                   / sample_count if sample_count else None)
        cpu = [metric.mean_wave_compute_ms for metric in metrics
               if metric.mean_wave_compute_ms is not None]
        captions.append(
            f"{name}: Q_final={fmean(m.final_quality for m in metrics):.3f}, "
            f"Q_min={fmean(m.min_quality for m in metrics):.3f}, "
            f"N_cancel={sum(m.cancelled_plan_count for m in metrics)}, "
            f"S_persist={fmt(persist)}(n={sample_count}), "
            f"T_cpu={fmt(fmean(cpu) if cpu else None)} ms")
    resilience.suptitle("多波次策略对照\n" + "\n".join(captions), fontsize=9)
    directory = output_dir / "figures"
    directory.mkdir()
    return (_save_figure(timeline, directory, "fig6_multi_wave_timelines", formats)
            + _save_figure(resilience, directory, "fig7_multi_wave_resilience", formats))


def render_scale_figures(
    result: "ScaleBenchmarkResult", output_dir: Path, formats: tuple[str, ...],
) -> tuple[Path, ...]:
    """分别展示求解耗时、内存/可行性边界和同量纲恢复能力。"""
    palette = ("#b34a3c", "#1768ac", "#16805d", "#d99530", "#7b4b9a")
    by_policy = {name: tuple(row for row in result.metrics if row.policy_name == name)
                 for name in result.policy_names}
    reference = by_policy[result.policy_names[0]]
    sizes = [row.num_nodes for row in reference]

    figure8 = _new_figure(18, 5.8)
    cpu_axis, memory_axis, potential_axis = figure8.subplots(1, 3)
    for index, (name, rows) in enumerate(by_policy.items()):
        points = [(row.num_nodes, row.mean_policy_compute_ms) for row in rows
                  if row.mean_policy_compute_ms is not None]
        if points:
            cpu_axis.plot([x for x, _ in points], [y for _, y in points],
                          marker="o", color=palette[index % len(palette)], label=name)
    cpu_axis.set(xlabel="节点数 |V|", ylabel="T_cpu (ms)", title="策略平均求解耗时")
    cpu_axis.grid(alpha=0.25)
    cpu_axis.legend(fontsize=8)

    memory_axis.plot(sizes, [row.peak_memory_mb for row in reference], marker="s",
                     color="#7b4b9a", label="峰值内存")
    for row in reference:
        memory_axis.annotate(f"F={row.mean_feasibility_ms:.1f}ms",
                             (row.num_nodes, row.peak_memory_mb),
                             xytext=(0, 8), textcoords="offset points", ha="center",
                             fontsize=8)
    memory_axis.set(xlabel="节点数 |V|", ylabel="峰值内存 (MB)",
                    title="内存与平均可行性搜索耗时")
    memory_axis.grid(alpha=0.25)
    memory_axis.legend(fontsize=8)

    low = [row.p_pot_low for row in reference]
    high = [row.p_pot_upper for row in reference]
    potential_axis.plot(sizes, low, marker="o", color="#1768ac", label="P_pot 下界")
    potential_axis.plot(sizes, high, marker="o", color="#16805d", label="P_pot 上界")
    potential_axis.fill_between(sizes, low, high, color="#a9c9df", alpha=0.38,
                                label="UNKNOWN 区间")
    potential_axis.plot(sizes, [row.p_unk for row in reference], marker="^",
                        linestyle="--", color="#b34a3c", label="P_unk")
    potential_axis.set(xlabel="节点数 |V|", ylabel="比例", ylim=(-0.03, 1.05),
                       title="预算内潜在可行性")
    potential_axis.grid(alpha=0.25)
    potential_axis.legend(fontsize=8)
    figure8.suptitle("参数化异构网络规模性能实测", fontsize=14)

    figure9 = _new_figure(13, 5.8)
    resilience_axis, recovery_axis = figure9.subplots(1, 2)
    for index, (name, rows) in enumerate(by_policy.items()):
        color = palette[index % len(palette)]
        xs = [row.num_nodes for row in rows]
        resilience_axis.plot(xs, [row.mean_r_rec for row in rows], marker="o",
                             color=color, label=name)
        recovery_axis.plot(xs, [row.mean_affected_recovery for row in rows], marker="o",
                           color=color, label=f"{name} ρ_aff")
        recovery_axis.plot(xs, [row.mean_delta_r for row in rows], marker="s",
                           linestyle="--", color=color, label=f"{name} ΔR")
    resilience_axis.set(xlabel="节点数 |V|", ylabel="mean R_rec",
                        ylim=(-0.03, 1.05), title="平均动态韧性")
    resilience_axis.grid(alpha=0.25)
    resilience_axis.legend(fontsize=8)
    recovery_axis.axhline(0, color="#444444", linewidth=1)
    recovery_axis.set(xlabel="节点数 |V|", ylabel="比例 / 净增益",
                      title="受扰恢复比例与净韧性增益")
    recovery_axis.grid(alpha=0.25)
    recovery_axis.legend(fontsize=7)
    figure9.suptitle("参数化异构网络规模能力对比", fontsize=14)
    directory = output_dir / "figures"
    directory.mkdir()
    return (_save_figure(figure8, directory, "fig8_scale_performance", formats)
            + _save_figure(figure9, directory, "fig9_scale_capability", formats))


def render_exp3_figures(
    gradient: "AttackGradientResult", delay: "DelaySensitivityResult",
    output_dir: Path, formats: tuple[str, ...],
) -> tuple[Path, ...]:
    """实验组 3 的攻击梯度及参数化切换时延假设模型图。"""
    palette = ("#b34a3c", "#1768ac", "#16805d", "#d99530", "#7b4b9a")
    figures = []
    for metric, stem, ylabel, title in (
        ("r_rec", "fig10_attack_gradient_resilience", "mean R_rec", "动态韧性"),
        ("affected_recovery", "fig11_attack_gradient_recovery", "mean ρ_aff", "受扰恢复比例"),
    ):
        rows = max(2, ceil(len(gradient.modes) / 2))
        figure = _new_figure(15, 5.2 * rows)
        axes = tuple(figure.subplots(rows, 2).flat)
        for axis, mode in zip(axes, gradient.modes):
            for index, policy in enumerate(gradient.policy_names):
                points = sorted((cell for cell in gradient.cells
                                 if cell.attack_mode == mode and cell.policy_name == policy
                                 and getattr(cell, f"{metric}_mean") is not None),
                                key=lambda cell: cell.intensity)
                if not points:
                    continue
                xs = [cell.intensity for cell in points]
                ys = [getattr(cell, f"{metric}_mean") for cell in points]
                spread = [getattr(cell, f"{metric}_std") for cell in points]
                color = palette[index % len(palette)]
                axis.plot(xs, ys, marker="o", linewidth=1.8, color=color,
                          label=policy)
                axis.fill_between(xs, [max(0, y - s) for y, s in zip(ys, spread)],
                                  [min(1, y + s) for y, s in zip(ys, spread)],
                                  color=color, alpha=0.16)
            axis.set(xlabel="毁伤强度 f", ylabel=ylabel, ylim=(-0.02, 1.02),
                     title=mode)
            axis.grid(alpha=0.25)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
        for axis in axes[len(gradient.modes):]:
            axis.set_visible(False)
        figure.suptitle(f"四类攻击模式的{title}梯度：均值 ± 总体标准差", fontsize=14)
        figures.append((figure, stem))

    figure12 = _new_figure(18, 6.2)
    axes = figure12.subplots(1, 3)
    labels = list(dict.fromkeys(point.profile_label for point in delay.points))
    for index, policy in enumerate(delay.policy_names):
        points = [next(point for point in delay.points
                       if point.profile_label == label and point.policy_name == policy)
                  for label in labels]
        color = palette[index % len(palette)]
        for axis, field, marker in zip(
            axes, ("r_rec_mean", "reconfig_time_mean", "overtime_rate_mean"),
            ("o", "s", "^"),
        ):
            valid = [(position, getattr(point, field)) for position, point in enumerate(points)
                     if getattr(point, field) is not None]
            if valid:
                axis.plot([position for position, _ in valid],
                          [value for _, value in valid], color=color,
                          marker=marker, linewidth=1.8, label=policy)
    for axis, title, ylabel in zip(
        axes, ("平均动态韧性", "有效恢复耗时", "超时恢复率"),
        ("mean R_rec", "mean T_rec (s)", "P_late"),
    ):
        axis.set_xticks(range(len(labels)), labels, rotation=28, ha="right")
        axis.set(xlabel="时延配置档位", ylabel=ylabel, title=title)
        axis.grid(alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
    axes[0].set_ylim(-0.02, 1.02)
    axes[2].set_ylim(-0.02, 1.02)
    figure12.suptitle("参数化切换时延假设模型（非实测装备延迟）", fontsize=14)
    figures.append((figure12, "fig12_delay_sensitivity"))
    directory = output_dir / "figures"
    directory.mkdir()
    return tuple(path for figure, stem in figures
                 for path in _save_figure(figure, directory, stem, formats))


def render_exp45_figures(
    architecture: "ArchitectureComparisonResult",
    correlation: "IndicatorCorrelationResult",
    sensitivity: "IndicatorSensitivityResult",
    output_dir: Path, formats: tuple[str, ...],
) -> tuple[Path, ...]:
    """同预算构型、20×20 秩相关与原始单因素变化量。"""
    palette = ("#b34a3c", "#1768ac", "#16805d", "#d99530", "#7b4b9a")
    names = architecture.architectures
    labels = architecture.attack_modes
    selected_policy = ("FirstFitReconfiguration" if
                       "FirstFitReconfiguration" in architecture.policy_names
                       else architecture.policy_names[0])
    figure13 = _new_figure(16, 11)
    upper_left, upper_right, lower_left, lower_right = figure13.subplots(2, 2).flat

    def grouped(axis, categories, series, ylabel, title, *, upper=1.05):
        width = 0.78 / len(series)
        for index, (name, values) in enumerate(series):
            labeled = False
            for position, value in enumerate(values):
                x = position - 0.39 + width * (index + 0.5)
                if value is None:
                    axis.text(x, 0.025, "N/A", rotation=90, ha="center", va="bottom",
                              fontsize=7, color=palette[index % len(palette)])
                    continue
                axis.bar(x, value, width=width * .9,
                         color=palette[index % len(palette)],
                         label=name if not labeled else None)
                labeled = True
        axis.set_xticks(range(len(categories)), categories, rotation=20, ha="right")
        axis.set(ylabel=ylabel, title=title, ylim=(0, upper))
        axis.grid(axis="y", alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)

    rows = {(row.architecture, row.attack_mode, row.policy_name): row
            for row in architecture.single_wave}
    grouped(upper_left, labels,
            [(name, [rows[name, mode, selected_policy].r_rec_mean for mode in labels])
             for name in names], "mean R_rec",
            f"单波次动态韧性（{selected_policy}）")
    grouped(upper_right, labels,
            [(name, [rows[name, mode, selected_policy].affected_recovery_mean
                     for mode in labels]) for name in names], "mean ρ_aff",
            f"受扰恢复比例（{selected_policy}）")
    structural = {row.architecture: row for row in architecture.structural}
    structural_fields = ("capacity_redundancy", "node_dispersion",
                         "local_resource_replacement_coverage",
                         "task_link_bypass_coverage")
    grouped(lower_left, ("A2", "A3", "A4", "A5"),
            [(name, [getattr(structural[name], field) for field in structural_fields])
             for name in names], "结构潜力", "固有结构指标（初始网络）")
    multi = {(row.architecture, row.policy_name): row
             for row in architecture.multi_wave}
    multi_fields = ("r_rec_mean", "final_quality_mean", "min_quality_mean",
                    "reconfig_persistence_ratio_mean")
    grouped(lower_right, ("R_rec", "Q_final", "Q_min", "S_persist"),
            [(name, [getattr(multi[name, selected_policy], field)
                     for field in multi_fields]) for name in names], "比例",
            f"三波连续打击（{selected_policy}；N/A 为无样本）")
    figure13.suptitle("严格同预算体系构型对照：节点/资源/容量/连边/任务一致", fontsize=14)

    codes = correlation.codes
    figure14 = _new_figure(14, 12.5)
    axis14 = figure14.subplots()
    import matplotlib

    cmap = matplotlib.colormaps["coolwarm"].with_extremes(bad="#e5e5e5")
    values14 = [[float("nan") if value is None else value for value in row]
                for row in correlation.matrix]
    image14 = axis14.imshow(values14, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    axis14.set_xticks(range(20), codes, rotation=90)
    axis14.set_yticks(range(20), codes)
    for row_index, row in enumerate(correlation.matrix):
        for col_index, value in enumerate(row):
            axis14.text(col_index, row_index, "-" if value is None else f"{value:.2f}",
                        ha="center", va="center", fontsize=6.2,
                        color="white" if value is not None and abs(value) > .7 else "black")
    figure14.colorbar(image14, ax=axis14, label="Spearman ρ_s", fraction=.045)
    axis14.set_title("20 项指标 Spearman 秩相关（灰色：零方差/配对不足）")

    factors = sensitivity.factor_names
    by_key = {(entry.factor, entry.indicator_code): entry
              for entry in sensitivity.entries}
    figure15 = _new_figure(13, 11.5)
    axis15 = figure15.subplots()
    raw = [[by_key[factor, code].delta for factor in factors] for code in codes]
    scale = max((abs(value) for row in raw for value in row if value is not None),
                default=1.0) or 1.0
    values15 = [[float("nan") if value is None else value for value in row]
                for row in raw]
    image15 = axis15.imshow(values15, cmap=cmap, vmin=-scale, vmax=scale,
                            aspect="auto")
    axis15.set_xticks(range(len(factors)), factors, rotation=25, ha="right")
    axis15.set_yticks(range(20),
                     [f"{code} ({'s' if code == 'C4' else 'ms'})"
                      if code in {"C4", "D5"} else code for code in codes])
    for row_index, row in enumerate(raw):
        for col_index, value in enumerate(row):
            axis15.text(col_index, row_index, "-" if value is None else f"{value:+.2f}",
                        ha="center", va="center", fontsize=7,
                        color="white" if value is not None and abs(value) > .55 * scale
                        else "black")
    figure15.colorbar(image15, ax=axis15, label="原始变化量 Δ (high − low)",
                      fraction=.045)
    axis15.set_title("20 项指标 × 5 单因素响应；灰色为 N/A")
    directory = output_dir / "figures"
    directory.mkdir()
    return tuple(path for figure, stem in (
        (figure13, "fig13_architecture_comparison"),
        (figure14, "fig14_indicator_correlation_heatmap"),
        (figure15, "fig15_indicator_sensitivity"))
        for path in _save_figure(figure, directory, stem, formats))
