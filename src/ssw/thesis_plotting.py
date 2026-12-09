"""四级综合评估的独立学术图表导出（仅调用时导入 matplotlib）。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from .thesis_experiments import ThesisExperimentsResult

FIGURE_NAMES = (
    "fig01_structural_gradients_and_ablation",
    "fig02_indicator_correlation_heatmap",
    "fig03_weight_and_operator_sensitivity",
    "fig04_trajectories_s1_s2_s3",
    "fig05_policy_intensity_and_deadline_sweeps",
    "fig06_equal_budget_architecture_4d",
    "fig07_architecture_policy_coupling_matrix",
    "fig08_scale_500n_and_software_performance",
)
COLORS = {"blue": "#1f4e79", "teal": "#1b786c", "amber": "#d97724",
          "red": "#b83b3b", "purple": "#6b4c9a", "gray": "#7f8c8d",
          "pale": "#d9e1e8"}
POLICY_SHORT = {"NoReconfiguration": "不重构(No)",
                "FirstFitReconfiguration": "首次适配(FF)",
                "PrioritySwapReconfiguration": "优先腾挪(PS)",
                "SpatialNearestReconfiguration": "空间近邻(SN)"}
POLICY_COLORS = dict(zip(POLICY_SHORT, (COLORS["gray"], COLORS["amber"],
                                        COLORS["purple"], COLORS["teal"])))


def _new_figure(width: float, height: float) -> "Figure":
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    figure = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def _axis(ax, title: str, tag: str, *, grid: bool = True):
    ax.set_title(f"({tag}) {title}", loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.set_facecolor("white")
    if grid:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", linewidth=.6, alpha=.30)
        ax.set_axisbelow(True)


def _fig01(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(13.8, 8.8)
    axes = fig.subplots(2, 2)
    factors = ("容量冗余", "容量分散", "有向边配额")
    for ax, factor, tag in zip((axes[0, 0], axes[0, 1], axes[1, 0]), factors, "abc"):
        rows = sorted((r for r in data.structural_rows if r["factor"] == factor),
                      key=lambda r: r["level"])
        for code, color in (("X11", COLORS["blue"]), ("X12", COLORS["teal"]),
                            ("X13", COLORS["amber"]), ("X14", COLORS["purple"]),
                            ("I1", COLORS["red"])):
            ax.plot([r["level"] for r in rows], [r[code] for r in rows],
                    marker="o", markersize=3.5, linewidth=1.4,
                    color=color, label=code)
        ax.set(xlabel=factor + "梯度", ylabel="结构指标", ylim=(0, 1.06))
        _axis(ax, factor + "单因素响应", tag)
        ax.legend(loc="upper right", ncol=3, fontsize=7, framealpha=.85)
    ax = axes[1, 1]
    rows = [r for r in data.condition_rows if r["experiment"] == "1B" and
            r["policy"] == "SpatialNearestReconfiguration"]
    cuts = sorted(set(r["intensity"] for r in rows))
    for code, marker, color in (("ON", "o", COLORS["blue"]),
                                ("OFF", "s", COLORS["amber"])):
        chosen = {r["intensity"]: r for r in rows if r["variant"] == code}
        if chosen:
            ax.plot(cuts, [chosen[x]["X21"] for x in cuts], marker=marker,
                    color=color, linewidth=1.5, label=f"Coverage {code} · X21")
            ax.plot(cuts, [chosen[x]["wp"] for x in cuts], marker=marker,
                    color=color, linestyle="--", linewidth=1.2,
                    label=f"Coverage {code} · WP")
    ax.set(xlabel="扇区执行平台耗损边界 y_cut / km", ylabel="指标", ylim=(0, 1.06))
    _axis(ax, "空间覆盖 ON/OFF 消融", "d")
    ax.legend(loc="upper right", fontsize=7, framealpha=.85)
    return fig


def _fig02(data: "ThesisExperimentsResult") -> "Figure":
    import matplotlib
    fig = _new_figure(14.4, 6.4)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1.4, 1)})
    codes = tuple(r["indicator"] for r in data.correlation_rows)
    lookup = {(r["x"], r["y"]): r["pearson"] for r in data.correlation_matrix}
    matrix = [[lookup[x, y] if lookup[x, y] is not None else float("nan")
               for y in codes] for x in codes]
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#e6e8eb")
    im = left.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, aspect="equal")
    left.set_xticks(range(13), codes, rotation=45, ha="right", fontsize=7)
    left.set_yticks(range(13), codes, fontsize=7)
    for i in range(13):
        for j in range(13):
            value = matrix[i][j]
            left.text(j, i, "—" if value != value else f"{value:.2f}",
                      ha="center", va="center", fontsize=5.2,
                      color="white" if value == value and abs(value) >= .65 else "#263238")
    left.set_xticks([x-.5 for x in range(1,13)], minor=True)
    left.set_yticks([x-.5 for x in range(1,13)], minor=True)
    left.grid(which="minor", color="white", linewidth=.65)
    left.tick_params(which="minor", bottom=False, left=False)
    _axis(left, "13 项二级指标 Pearson 相关", "a", grid=False)
    fig.colorbar(im, ax=left, shrink=.75, label="相关系数")
    ranges = [r["range"] for r in data.correlation_rows]
    right.barh(range(13), ranges, color=COLORS["teal"])
    right.set_yticks(range(13), codes)
    right.invert_yaxis()
    right.set(xlabel="样本极差", xlim=(0, max(ranges) * 1.16 if any(ranges) else 1))
    _axis(right, "指标区分度与极差", "b")
    for i, value in enumerate(ranges):
        right.text(value+.01, i, f"{value:.2f}", va="center", fontsize=7)
    return fig


def _fig03(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(13.8, 5.8)
    left, right = fig.subplots(1, 2)
    profiles = [r for r in data.weight_rows if r["dataset"] == "构型" and
                r["profile"] not in ("随机扰动", "随机500组")]
    names = sorted(set(r["alternative"] for r in profiles))
    labels = list(dict.fromkeys(r["profile"] for r in profiles))
    palette = (COLORS["gray"], COLORS["blue"], COLORS["amber"],
               COLORS["teal"], COLORS["purple"])
    for i, name in enumerate(names):
        values = {r["profile"]: r for r in profiles if r["alternative"] == name}
        left.bar([j+(i-2)*.15 for j in range(len(labels))],
                 [values[label]["wp"] for label in labels], width=.14,
                 color=palette[i % len(palette)], label=name)
    left.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    left.set(ylabel="WP 综合指数", ylim=(0, 1.06))
    _axis(left, "五类偏好权重下的构型得分", "a")
    left.legend(loc="upper right", ncol=3, fontsize=7, framealpha=.85)
    random_rows = [r for r in data.weight_rows if r["dataset"] == "构型" and
                   r["profile"] == "随机扰动"]
    right.hist([r["wp_top_gap"] for r in random_rows], bins=24,
               color=COLORS["blue"], edgecolor="white", alpha=.85)
    summary = next(r for r in data.weight_rows if r["dataset"] == "构型" and
                   r["profile"] == "随机500组")
    right.text(.98, .96, f"500 组有界权重\nTop-1 一致率 {summary['top1_hit_rate']:.2f}\n"
               f"成对偏序稳定率 {summary['pairwise_stability']:.2f}\n"
               f"平均 Kendall τ {summary['kendall_tau']:.2f}",
               ha="right", va="top", transform=right.transAxes, fontsize=8,
               bbox=dict(facecolor="white", edgecolor=COLORS["pale"], alpha=.9))
    right.set(xlabel="WP 最优与次优方案得分差", ylabel="随机权重次数")
    _axis(right, "WP / WS 算子排序稳健性", "b")
    return fig


def _fig04(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(15.2, 4.8)
    axes = fig.subplots(1, 3)
    choices = (("2A", "r40", "S1 区域压制"),
               ("2B", "k10", "S2 定向打击"),
               ("2C", "dt2", "S3 三波复合打击"))
    for ax, (experiment, condition, title), tag in zip(axes, choices, "abc"):
        rows = [r for r in data.trajectories if r["experiment"] == experiment
                and r["condition"] == condition]
        for row in rows:
            points = row["samples"]
            times = [p["time"] for p in points] + [row["horizon"]]
            values = [p["q"] for p in points] + [points[-1]["q"]]
            ax.step(times, values, where="post", linewidth=1.7,
                    color=POLICY_COLORS[row["policy"]],
                    label=POLICY_SHORT[row["policy"]])
            for point in points:
                if point["kind"] == "ACTIVATION":
                    ax.scatter(point["time"], point["q"], s=14,
                               color=POLICY_COLORS[row["policy"]], zorder=4)
                elif point["kind"] == "CANCELLED":
                    ax.scatter(point["time"], point["q"], s=30, marker="x",
                               color=COLORS["red"], zorder=5)
        if rows:
            for time in rows[0]["disturbance_times"]:
                ax.axvline(time, color=COLORS["red"], linestyle="--", linewidth=.8)
            ax.axvline(rows[0]["disturbance_times"][-1]+rows[0]["deadline_s"],
                       color=COLORS["gray"], linestyle=":", linewidth=.9)
        ax.set(xlabel="仿真时间 / s", ylabel="Q(t)", ylim=(0, 1.08))
        _axis(ax, title, tag)
        if tag == "a":
            ax.legend(loc="lower right", fontsize=7, framealpha=.85)
    return fig


def _fig05(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(14.6, 9.6)
    axes = fig.subplots(2, 2)
    definitions = (("2A", "r", "圆形压制半径 / km", "a"),
                   ("2B", "k", "定向毁伤节点数", "b"),
                   ("2A", "T", "恢复时限 / s", "c"),
                   ("2C", "dt", "波次间隔 / s", "d"))
    for ax, (experiment, prefix, title, tag) in zip(axes.flat, definitions):
        rows = [r for r in data.condition_rows if r["experiment"] == experiment
                and r["variant"] == "mission" and
                r["condition"].startswith(prefix) and
                r["condition"][len(prefix):].replace(".", "", 1).isdigit()]
        for policy in POLICY_SHORT:
            selected = sorted((r for r in rows if r["policy"] == policy),
                              key=lambda r: float(r["condition"][len(prefix):]))
            if not selected:
                continue
            xs = [float(r["condition"][len(prefix):]) for r in selected]
            ax.plot(xs, [r["wp"] for r in selected], color=POLICY_COLORS[policy],
                    marker="o", linewidth=1.5, label=POLICY_SHORT[policy]+" WP")
            ax.plot(xs, [r["X21"] for r in selected], color=POLICY_COLORS[policy],
                    marker="s", linestyle="--", linewidth=1.0,
                    label=POLICY_SHORT[policy]+" X21")
        ax.set(xlabel=title, ylabel="综合指数 / 按时恢复率", ylim=(0, 1.06))
        _axis(ax, title + "敏感性", tag)
        ax.legend(loc="upper right", ncol=2, fontsize=6.5, framealpha=.85)
    return fig


def _fig06(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(13.4, 5.7)
    left, right = fig.subplots(1, 2)
    names = ("G_base", "V1", "V2", "V12", "V3")
    rows = {(r["variant"]): r for r in data.condition_rows
            if r["experiment"] == "3" and r["condition"] == "S2" and
            r["policy"] == "SpatialNearestReconfiguration"}
    matrix = [[rows[name][f"I{i}"] for i in range(1, 5)] for name in names]
    im = left.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    left.set_xticks(range(4), ["结构 I1", "恢复 I2", "韧性 I3", "效费 I4"])
    left.set_yticks(range(5), names)
    for i in range(5):
        for j in range(4):
            left.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center",
                      fontsize=8, color="white" if matrix[i][j] > .65 else "#263238")
    _axis(left, "定向打击下五构型四维指数", "a", grid=False)
    fig.colorbar(im, ax=left, shrink=.8)
    gains = [r for r in data.effect_rows if r["policy"] == "SpatialNearestReconfiguration"
             and r["variant"] in ("V1", "V2", "V12", "V3")]
    conditions = list(dict.fromkeys(r["condition"] for r in gains))
    for i, name in enumerate(("V1", "V2", "V12", "V3")):
        chosen = {r["condition"]: r for r in gains if r["variant"] == name}
        right.bar([x+(i-1.5)*.19 for x in range(len(conditions))],
                  [chosen[c]["architecture_gain_wp"] for c in conditions],
                  width=.18, color=(COLORS["blue"], COLORS["amber"],
                                    COLORS["teal"], COLORS["purple"])[i], label=name)
    right.axhline(0, color="#333333", linewidth=.9)
    right.set_xticks(range(len(conditions)), conditions, rotation=25, ha="right")
    right.set(ylabel="相对 G_base 的 WP 净增益")
    _axis(right, "同预算正交归因净增益", "b")
    right.legend(loc="upper right", ncol=2, fontsize=7)
    return fig


def _fig07(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(10.8, 6.4)
    ax = fig.subplots()
    names = ("G_base", "V1", "V2", "V12", "V3")
    active = tuple(name for name in list(POLICY_SHORT)[1:] if any(
        r["policy"] == name and r["experiment"] == "3" for r in data.condition_rows))
    lookup = {(r["variant"], r["policy"]): r["wp"] for r in data.condition_rows
              if r["experiment"] == "3" and r["condition"] == "S2"}
    matrix = [[lookup[name, policy] for policy in active] for name in names]
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(5), names)
    ax.set_xticks(range(len(active)), [POLICY_SHORT[p] for p in active])
    for i in range(5):
        for j in range(len(active)):
            val = matrix[i][j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=10,
                    color="white" if val > .65 else "#263238")
    _axis(ax, "五构型 × 三主动策略的综合能力耦合矩阵（S2）", "a", grid=False)
    fig.colorbar(im, ax=ax, shrink=.8, label="WP 综合指数")
    return fig


def _fig08(data: "ThesisExperimentsResult") -> "Figure":
    fig = _new_figure(14.6, 9.0)
    axes = fig.subplots(2, 2)
    scale = [r for r in data.condition_rows if r["experiment"] == "4A" and
             r["variant"] == "V12" and r["condition"] == "S2"]
    ax = axes[0, 0]
    for policy in POLICY_SHORT:
        rows = sorted((r for r in scale if r["policy"] == policy),
                      key=lambda r: r["nodes"])
        if rows:
            ax.plot([r["nodes"] for r in rows], [r["wp"] for r in rows],
                    marker="o", color=POLICY_COLORS[policy], label=POLICY_SHORT[policy])
    ax.set(xlabel="节点数 N（资源数 = 3N）", ylabel="WP 综合指数", ylim=(0, 1.06))
    _axis(ax, "30–500 节点能力规模梯度", "a")
    ax.legend(loc="upper right", fontsize=7)
    perf = data.performance_rows
    definitions = (("planning_p95_ms", "策略规划 P95 / ms", "b"),
                   ("full_scenario_elapsed_ms", "单场景全流程 / ms", "c"),
                   ("peak_memory_mb", "评估峰值内存 / MB", "d"))
    for ax, (field, label, tag) in zip((axes[0, 1], axes[1, 0], axes[1, 1]),
                                        definitions):
        for policy in POLICY_SHORT:
            rows = sorted((r for r in perf if r["policy"] == policy and
                           r[field] is not None), key=lambda r: r["nodes"])
            if rows:
                ax.plot([r["nodes"] for r in rows], [r[field] for r in rows],
                        marker="o", color=POLICY_COLORS[policy],
                        label=POLICY_SHORT[policy])
        ax.set(xlabel="节点数 N", ylabel=label)
        _axis(ax, label + "扩展", tag)
        ax.legend(loc="upper left", fontsize=7)
    return fig


def render_thesis_figures(data: "ThesisExperimentsResult", directory: Path
                          ) -> tuple[Path, ...]:
    """缺失 matplotlib 时让调用方捕获 ImportError 并保留数据报告。"""
    directory.mkdir(parents=True, exist_ok=True)
    builders = (_fig01, _fig02, _fig03, _fig04, _fig05, _fig06, _fig07, _fig08)
    paths = []
    for name, build in zip(FIGURE_NAMES, builders):
        fig = build(data)
        for suffix in ("png", "svg"):
            path = directory / f"{name}.{suffix}"
            fig.savefig(path, dpi=300, facecolor="white")
            paths.append(path)
        fig.clear()
    return tuple(paths)
