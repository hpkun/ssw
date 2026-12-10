"""第四阶段补充实验的 13 张论文图，输出 300 DPI PNG 与 SVG。"""

from __future__ import annotations

from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

from .air_combat import generate_fixed_radius_jamming
from .design_loop import build_air_combat_design_variants
from .thesis_plotting import COLORS, POLICY_COLORS, POLICY_SHORT, _axis, _new_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from .thesis_stage4 import Stage4Result


FIGURE_NAMES = tuple(f"fig{i:02d}_{name}" for i, name in enumerate((
    "replicate_identity_audit", "independent_topology_wp_intervals",
    "paired_effect_forest", "paired_network_seed_scatter",
    "strategy_recovery_heatmaps", "capacity_edge_stress_heatmaps",
    "difficulty_recovery_gradients", "feasibility_evidence_decomposition",
    "stress_damage_vs_gain", "paired_event_trajectories",
    "five_hundred_node_paired_seeds", "independent_topology_four_dimensions",
    "paired_airspace_network_and_jamming",
), start=9))


def _summary(data: "Stage4Result", cohort: str, condition: str, variant: str,
             policy: str, *, edge: int = 5, reserve: float = 0.0):
    return next((r for r in data.summary_rows if r["cohort"] == cohort
                 and r["condition"] == condition and r["variant"] == variant
                 and r["policy"] == policy and r["edge_quota"] == edge
                 and r["reserve_cut"] == reserve), None)


def _fig09(data: "Stage4Result") -> "Figure":
    fig = _new_figure(11, 4.5)
    a, b = fig.subplots(1, 2)
    rows = data.audit_rows
    ks = [r["k"] for r in rows]
    a.bar([k-.65 for k in ks], [r["nominal_replicates"] for r in rows],
          width=1.3, color=COLORS["pale"], label="名义重复数")
    a.bar([k+.65 for k in ks], [r["unique_attack_sets"] for r in rows],
          width=1.3, color=COLORS["blue"], label="不同受损集合数")
    a.set(xlabel="定向失效节点数 k", ylabel="计数", xticks=ks)
    _axis(a, "固定拓扑重复输入审计", "a")
    a.legend(fontsize=8)
    b.plot(ks, [r["mean_affected_tasks"] for r in rows], marker="o",
           color=COLORS["red"], linewidth=1.8)
    b.set(xlabel="定向失效节点数 k", ylabel="初始失效任务数", xticks=ks,
          ylim=(0, max(r["mean_affected_tasks"] for r in rows)*1.2))
    _axis(b, "直接任务冲击与攻击强度", "b")
    return fig


def _fig10(data: "Stage4Result") -> "Figure":
    fig = _new_figure(13, 4.9)
    axes = fig.subplots(1, 2)
    variants = ("G_base", "V1", "V2", "V12", "V3")
    for ax, condition, tag in zip(axes, ("S1_area_r40", "S2_targeted_k10pct"), "ab"):
        rows = [_summary(data, "independent_topology", condition, v,
                         "SpatialNearestReconfiguration") for v in variants]
        ax.bar(range(5), [r["wp_mean"] for r in rows],
               color=[COLORS["gray"], COLORS["amber"], COLORS["blue"],
                      COLORS["teal"], COLORS["purple"]], width=.65)
        ax.errorbar(range(5), [r["wp_mean"] for r in rows],
                    yerr=[[r["wp_mean"]-r["wp_ci_low"] for r in rows],
                          [r["wp_ci_high"]-r["wp_mean"] for r in rows]],
                    fmt="none", ecolor="#263238", capsize=3, linewidth=1)
        ax.set(xticks=range(5), xticklabels=variants, ylabel="WP 综合指数",
               ylim=(0, 1.03))
        _axis(ax, f"{condition[:2]} · 独立网络均值及 95% bootstrap 区间", tag)
    return fig


def _fig11(data: "Stage4Result") -> "Figure":
    fig = _new_figure(12.5, 7.2)
    ax = fig.subplots()
    rows = [r for r in data.paired_rows if r["metric"] == "wp"]
    labels = [f"{r['network_n']}N {r['condition'][:2]}  {r['comparison']}" for r in rows]
    y = list(range(len(rows)))
    colors = [COLORS["teal"] if r["ci_low"] > 0 else COLORS["amber"]
              for r in rows]
    for i, row in enumerate(rows):
        ax.plot([row["ci_low"], row["ci_high"]], [i, i],
                color=colors[i], linewidth=2.5)
        ax.scatter(row["mean_difference"], i, color=colors[i], s=36, zorder=3)
    ax.axvline(0, color=COLORS["red"], linestyle="--", linewidth=1)
    ax.set(yticks=y, yticklabels=labels, xlabel="配对 WP 差值及 95% bootstrap 区间")
    ax.invert_yaxis()
    _axis(ax, "构型、策略与协同升级的配对效应", "a")
    return fig


def _fig12(data: "Stage4Result") -> "Figure":
    fig = _new_figure(11.7, 5.1)
    axes = fig.subplots(1, 2)
    for ax, condition, tag in zip(axes, ("S1_area_r40", "S2_targeted_k10pct"), "ab"):
        subset = [r for r in data.ensemble_rows if r["condition"] == condition
                  and r["policy"] == "SpatialNearestReconfiguration"]
        indexed = {(r["topology_seed"], r["variant"]): r["wp"] for r in subset}
        seeds = sorted({r["topology_seed"] for r in subset})
        xs = [indexed[s, "G_base"] for s in seeds]
        ys = [indexed[s, "V12"] for s in seeds]
        ax.scatter(xs, ys, color=COLORS["teal"], alpha=.75, s=36)
        for x, y in zip(xs, ys):
            ax.plot([x, x], [x, y], color=COLORS["pale"], linewidth=.9)
        left, right = min((*xs, *ys))-.03, max((*xs, *ys))+.03
        ax.plot([left, right], [left, right], color=COLORS["red"],
                linestyle="--", linewidth=1, label="无差异")
        ax.set(xlabel="G_base + SN 的 WP", ylabel="V12 + SN 的 WP",
               xlim=(left, right), ylim=(left, right))
        _axis(ax, f"{condition[:2]} · 同一种子成对比较", tag)
        ax.legend(fontsize=8)
    return fig


def _fig13(data: "Stage4Result") -> "Figure":
    import matplotlib
    fig = _new_figure(12.7, 4.8)
    axes = fig.subplots(1, 2)
    policies = ("NoReconfiguration", "FirstFitReconfiguration",
                "PrioritySwapReconfiguration", "SpatialNearestReconfiguration")
    variants = ("G_base", "V1", "V2", "V12", "V3")
    for ax, condition, tag in zip(axes, ("S1_area_r40", "S2_targeted_k10pct"), "ab"):
        matrix = [[_summary(data, "independent_topology", condition, v, p)["timely_mean"]
                   for p in policies] for v in variants]
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap=matplotlib.colormaps["YlGnBu"],
                       aspect="auto")
        ax.set(yticks=range(5), yticklabels=variants,
               xticks=range(4), xticklabels=("No", "FF", "PS", "SN"))
        for i in range(5):
            for j in range(4):
                ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if matrix[i][j] > .65 else "#263238")
        _axis(ax, f"{condition[:2]} · 受扰事件按时恢复率", tag, grid=False)
        fig.colorbar(im, ax=ax, shrink=.72)
    return fig


def _fig14(data: "Stage4Result") -> "Figure":
    import matplotlib
    fig = _new_figure(13.2, 4.4)
    axes = fig.subplots(1, 3)
    for ax, k, tag in zip(axes, (4, 10, 18), "abc"):
        matrix = [[_summary(data, "difficulty_grid", f"k{k}", "mission",
                            "SpatialNearestReconfiguration", edge=e,
                            reserve=r)["wp_mean"] for r in (0.0, .5, 1.0)]
                  for e in (3, 5, 7)]
        im = ax.imshow(matrix, vmin=0, vmax=1,
                       cmap=matplotlib.colormaps["viridis"], aspect="auto")
        ax.set(xticks=range(3), xticklabels=("0", "50%", "100%"),
               yticks=range(3), yticklabels=("3", "5", "7"),
               xlabel="初始未用高容量资源降级比例", ylabel="每节点启用出边数")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if matrix[i][j] < .5 else "#263238")
        _axis(ax, f"k={k} · 空间近邻 WP", tag, grid=False)
        fig.colorbar(im, ax=ax, shrink=.72)
    return fig


def _fig15(data: "Stage4Result") -> "Figure":
    fig = _new_figure(13.2, 4.7)
    axes = fig.subplots(1, 3)
    for ax, reserve, tag in zip(axes, (0.0, .5, 1.0), "abc"):
        for edge in (3, 5, 7):
            for policy, marker, style in (("FirstFitReconfiguration", "s", "--"),
                                           ("SpatialNearestReconfiguration", "o", "-")):
                values = [_summary(data, "difficulty_grid", f"k{k}", "mission",
                                   policy, edge=edge, reserve=reserve)["timely_mean"]
                          for k in (4, 10, 18)]
                ax.plot((4, 10, 18), values, marker=marker, linestyle=style,
                        color={3: COLORS["blue"], 5: COLORS["amber"],
                               7: COLORS["teal"]}[edge], linewidth=1.5,
                        label=f"{edge}边 · {'FF' if marker == 's' else 'SN'}")
        ax.set(xlabel="失效节点数 k", ylabel="按时恢复率 X21",
               ylim=(-.04, 1.04), xticks=(4, 10, 18))
        _axis(ax, f"备用高容量资源降级 {reserve:.0%}", tag)
        if tag == "a":
            ax.legend(ncol=2, fontsize=7, loc="lower left")
    return fig


def _fig16(data: "Stage4Result") -> "Figure":
    fig = _new_figure(11.3, 4.7)
    a, b = fig.subplots(1, 2)
    labels = [f"{cond[:2]} {v}" for cond in ("S1_area_r40", "S2_targeted_k10pct")
              for v in ("G_base", "V12")]
    groups = [[r for r in data.evidence_rows
               if r["condition"].startswith(label[:2]) and r["variant"] == label.split()[1]]
              for label in labels]
    bottom = [0]*len(labels)
    for status, color in (("FEASIBLE", COLORS["teal"]),
                          ("INFEASIBLE", COLORS["red"]),
                          ("UNKNOWN", COLORS["gray"])):
        values = [sum(r["fused_status"] == status for r in group) for group in groups]
        a.bar(range(len(labels)), values, bottom=bottom, color=color, label=status)
        bottom = [x+y for x, y in zip(bottom, values)]
    a.set(xticks=range(len(labels)), xticklabels=labels, ylabel="独立网络样本数",
          ylim=(0, max(bottom)*1.35))
    _axis(a, "冻结可行性证据分解", "a")
    a.legend(fontsize=7, ncol=3, loc="upper center", frameon=False)
    raw = [sum(r["search_status"] == "UNKNOWN" for r in group) for group in groups]
    fused = [sum(r["fused_status"] == "UNKNOWN" for r in group) for group in groups]
    b.bar([i-.18 for i in range(4)], raw, width=.35,
          color=COLORS["amber"], label="原预算搜索 UNKNOWN")
    b.bar([i+.18 for i in range(4)], fused, width=.35,
          color=COLORS["blue"], label="融合后 UNKNOWN")
    b.set(xticks=range(4), xticklabels=labels, ylabel="未决样本数")
    _axis(b, "必要条件与完整见证的证据增益", "b")
    b.legend(fontsize=7)
    return fig


def _fig17(data: "Stage4Result") -> "Figure":
    fig = _new_figure(12.5, 4.8)
    axes = fig.subplots(1, 3)
    for ax, k, tag in zip(axes, (4, 10, 18), "abc"):
        for reserve, marker in ((0.0, "o"), (.5, "s"), (1.0, "^")):
            rows = [r for r in data.stress_rows if r["intensity"] == k
                    and r["reserve_cut"] == reserve
                    and r["policy"] == "SpatialNearestReconfiguration"]
            ax.scatter([r["q_after_damage"] for r in rows],
                       [r["delta_r"] for r in rows], marker=marker,
                       color={0.0: COLORS["teal"], .5: COLORS["amber"],
                              1.0: COLORS["red"]}[reserve],
                       s=26, alpha=.58, label=f"降级 {reserve:.0%}")
        ax.axhline(0, color=COLORS["gray"], linestyle="--", linewidth=.8)
        ax.set(xlabel="扰动后即时 Q", ylabel="带符号 ΔR")
        _axis(ax, f"k={k} · 初始冲击与全过程净收益", tag)
        if tag == "a":
            ax.legend(fontsize=7)
    return fig


def _fig18(data: "Stage4Result") -> "Figure":
    fig = _new_figure(12.7, 4.9)
    axes = fig.subplots(1, 2)
    for ax, condition, tag in zip(axes, ("S1_area_r40", "S2_targeted_k10pct"), "ab"):
        rows = [r for r in data.trajectory_rows if r["network_n"] == 100
                and r["condition"] == condition]
        for policy in POLICY_SHORT:
            points = sorted((r for r in rows if r["policy"] == policy),
                            key=lambda r: (r["time"],
                                           0 if r["kind"] == "INITIAL" else 1))
            if not points:
                continue
            ax.step([r["time"] for r in points]+[12.0],
                    [r["q"] for r in points]+[points[-1]["q"]],
                    where="post", linewidth=1.6, color=POLICY_COLORS[policy],
                    label=POLICY_SHORT[policy])
        ax.axvline(4.6, color=COLORS["red"], linestyle=":", linewidth=1,
                   label="恢复时限 4.6 s")
        ax.set(xlabel="仿真时间 / s", ylabel="任务满足度 Q(t)",
               xlim=(0, 12), ylim=(-.04, 1.04))
        _axis(ax, f"{condition[:2]} · 独立网络示例动态轨迹", tag)
        ax.legend(fontsize=7, loc="lower right")
    return fig


def _fig19(data: "Stage4Result") -> "Figure":
    fig = _new_figure(11.7, 4.7)
    axes = fig.subplots(1, 2)
    for ax, condition, tag in zip(axes, ("S1_area_r40", "S2_targeted_k10pct"), "ab"):
        rows = [r for r in data.scale_rows if r["condition"] == condition
                and r["policy"] == "SpatialNearestReconfiguration"]
        indexed = {(r["topology_seed"], r["variant"]): r["wp"] for r in rows}
        seeds = sorted({r["topology_seed"] for r in rows})
        for i, seed in enumerate(seeds):
            ax.plot((0, 1), (indexed[seed, "G_base"], indexed[seed, "V12"]),
                    marker="o", markersize=4, linewidth=1,
                    color=COLORS["teal"] if indexed[seed, "V12"] >= indexed[seed, "G_base"]
                    else COLORS["red"], alpha=.7)
        ax.set(xticks=(0, 1), xticklabels=("G_base", "V12"),
               ylabel="500 节点 WP", xlim=(-.15, 1.15), ylim=(0, 1.03))
        _axis(ax, f"{condition[:2]} · 每条线为同种子网络", tag)
    return fig


def _fig20(data: "Stage4Result") -> "Figure":
    fig = _new_figure(12.7, 4.8)
    axes = fig.subplots(1, 2)
    variants = ("G_base", "V1", "V2", "V12", "V3")
    colors = (COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["purple"])
    for ax, condition, tag in zip(axes, ("S1_area_r40", "S2_targeted_k10pct"), "ab"):
        subset = [r for r in data.ensemble_rows if r["condition"] == condition
                  and r["policy"] == "SpatialNearestReconfiguration"]
        for i in range(4):
            values = [sum(r[f"I{i+1}"] for r in subset if r["variant"] == v) /
                      sum(r["variant"] == v for r in subset) for v in variants]
            ax.plot(range(5), values, marker="o", color=colors[i],
                    linewidth=1.7, label=f"I{i+1}")
        ax.set(xticks=range(5), xticklabels=variants,
               xlabel="同预算网络构型", ylabel="一级能力子指数", ylim=(0, 1.03))
        _axis(ax, f"{condition[:2]} · 四维能力画像", tag)
        ax.legend(ncol=4, fontsize=7)
    return fig


def _fig21(data: "Stage4Result") -> "Figure":
    from matplotlib.patches import Circle

    seed = data.parameters["network_seeds_100"][0]
    variants = build_air_combat_design_variants(100, seed_net=seed)
    rng = Random(seed + 90_000)
    center = (rng.uniform(115.0, 155.0), rng.uniform(25.0, 175.0))
    fig = _new_figure(12.3, 5.2)
    axes = fig.subplots(1, 2)
    role_colors = {"AEW_C2": COLORS["blue"], "MANNED_MULTI": COLORS["teal"],
                   "UAV_SENSOR": COLORS["amber"], "UAV_EDGE_C2": COLORS["purple"],
                   "UAV_STRIKE": COLORS["red"]}
    for ax, name, tag in zip(axes, ("G_base", "V12"), "ab"):
        bundle = variants[name]
        nodes = {node.node_id: node for node in bundle.network.nodes}
        damaged = set(generate_fixed_radius_jamming(
            bundle.network, center, 40.0).disturbance.failed_links)
        for link in bundle.network.links:
            if not link.enabled:
                continue
            start, end = nodes[link.source].position, nodes[link.target].position
            ax.plot((start[0], end[0]), (start[1], end[1]),
                    color=COLORS["red"] if (link.source, link.target) in damaged
                    else COLORS["pale"], linewidth=.55,
                    alpha=.25 if (link.source, link.target) in damaged else .28,
                    zorder=1)
        for role, color in role_colors.items():
            chosen = [node for node in bundle.network.nodes
                      if bundle.node_roles[node.node_id] == role]
            ax.scatter([node.position[0] for node in chosen],
                       [node.position[1] for node in chosen],
                       s=18, color=color, label=role, zorder=3)
        targets = [task.target_position for task in bundle.network.tasks
                   if task.target_position is not None]
        ax.scatter([point[0] for point in targets],
                   [point[1] for point in targets], marker="x", s=20,
                   color="#263238", linewidth=.8, label="任务目标", zorder=4)
        ax.add_patch(Circle(center, 40.0, fill=False, edgecolor=COLORS["red"],
                            linestyle="--", linewidth=1.1, zorder=5))
        ax.set(xlim=(0, 205), ylim=(0, 205), aspect="equal",
               xlabel="空域 x / km", ylabel="空域 y / km")
        _axis(ax, f"{name} · 相同几何与 40 km 压制区", tag)
    axes[1].legend(ncol=2, fontsize=6, loc="lower left", framealpha=.92)
    return fig


_BUILDERS = (_fig09, _fig10, _fig11, _fig12, _fig13, _fig14,
             _fig15, _fig16, _fig17, _fig18, _fig19, _fig20, _fig21)


def render_stage4_figures(data: "Stage4Result", directory: str | Path) -> tuple[Path, ...]:
    """仅在调用时加载 matplotlib；每图导出位图和矢量版。"""
    import matplotlib  # noqa: F401 - 用于显式触发可选依赖检查
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    output = []
    for name, builder in zip(FIGURE_NAMES, _BUILDERS):
        figure = builder(data)
        png = destination / f"{name}.png"
        svg = destination / f"{name}.svg"
        figure.savefig(png, dpi=300, facecolor="white")
        figure.savefig(svg, facecolor="white")
        output.extend((png, svg))
        figure.clear()
    return tuple(output)
