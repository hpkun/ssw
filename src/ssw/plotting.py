"""仅在调用时导入 matplotlib 的无界面结果绘图。"""

from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .metrics import MultiScenarioSummary
    from .reporting import ScenarioRecord
    from .simulation import SimulationResult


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
