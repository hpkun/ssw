"""从已导出 CSV/JSON 独立重绘第四章图 1—图 14。"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from bisect import bisect_right
from collections import defaultdict
from math import log1p
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .runner import _ci95
from .storage import MAX_DATASET_BYTES, read_snapshot_archive


COLORS = {"M0": "#60656B", "RA": "#4477AA", "Greedy": "#EE6677",
          "GA": "#228833", "ACO": "#AA3377"}
KINDS = {"S": ("#4477AA", "^"), "D": ("#EE6677", "s"),
         "I": ("#228833", "D"), "T": ("#AA3377", "o")}
RELATION_COLORS = {"TS": "#AA4499", "SD": "#4477AA", "DS": "#66CCEE",
                   "DI": "#228833", "IT": "#CCBB44", "SS": "#999933",
                   "DD": "#BBBBBB"}
_EXPORT_SVG = True  # 直接调用绘图辅助函数兼容旧接口；plot_all 默认仅导出 PNG。


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei",
                                                       "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "savefig.dpi": 300, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _read(path: Path) -> list[dict]:
    if not path.exists() and not path.with_suffix(path.suffix + ".gz").exists():
        return []
    stream_path = path if path.exists() else path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if stream_path.suffix == ".gz" else open
    with opener(stream_path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict, key: str) -> float | None:
    value = row.get(key)
    return float(value) if value not in (None, "", "nan") else None


def _mean_ci(values: list[float]) -> tuple[float, float]:
    center, _, low, high = _ci95(values)
    return center, high - center


def _save(fig, directory: Path, name: str, caption: str,
          manifest: list[dict]) -> None:
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    if _EXPORT_SVG:
        fig.savefig(directory / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    manifest.append({"figure": name, "caption": caption,
                     "source": "exported CSV/JSON",
                     "format": ["PNG 300 DPI", "SVG"] if _EXPORT_SVG else ["PNG 300 DPI"]})
    total = sum(path.stat().st_size for path in directory.parent.rglob("*")
                if path.is_file())
    if total > MAX_DATASET_BYTES:
        raise RuntimeError(f"dataset and figures exceed 50 MB ({total} bytes)")


def _network_axes(ax, snapshot: dict, *, edges: bool = False,
                  highlight: list[str] | None = None, faults: set[str] | None = None,
                  legend: bool = True) -> None:
    nodes = {node["node_id"]: node for node in snapshot["nodes"]}
    if edges:
        initial = set(snapshot["E0"])
        for edge in snapshot["allowed_edges"]:
            if edge["edge_id"] not in initial:
                continue
            a, b = nodes[edge["source"]]["position"], nodes[edge["target"]]["position"]
            ax.plot((a[0], b[0]), (a[1], b[1]),
                    color=RELATION_COLORS[edge["relation"]],
                    lw=.35, alpha=.24, zorder=1)
    if highlight:
        for loop_id in highlight:
            if not loop_id:
                continue
            parts = loop_id.split(":")[1:]
            for source, target in zip(parts, parts[1:]):
                if source not in nodes or target not in nodes:
                    continue
                a, b = nodes[source]["position"], nodes[target]["position"]
                ax.annotate("", xy=b, xytext=a,
                            arrowprops=dict(arrowstyle="->", color="#D55E00",
                                            lw=1.1, alpha=.75), zorder=3)
    for kind, (color, marker) in KINDS.items():
        items = [node for node in nodes.values() if node["node_type"] == kind]
        ax.scatter([node["position"][0] for node in items],
                   [node["position"][1] for node in items],
                   s=25 if kind != "T" else 40, c=color, marker=marker,
                   linewidths=.45, edgecolors="white", label=kind, zorder=4)
    if faults:
        bad = [nodes[nid] for nid in faults if nid in nodes]
        ax.scatter([node["position"][0] for node in bad],
                   [node["position"][1] for node in bad],
                   s=95, marker="x", color="black", linewidths=1.4, label="Failed",
                   zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / relative distance")
    ax.set_ylabel("y / relative distance")
    if legend:
        ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=8)


def _figure_network(snapshot: dict, out: Path, manifest: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.5), layout="constrained")
    nodes = {node["node_id"]: node for node in snapshot["nodes"]}
    groups = defaultdict(list)
    for nid, group in snapshot["groups"].items():
        groups[group].append(nodes[nid])
    palette = plt.get_cmap("tab20")
    for index, (group, items) in enumerate(groups.items()):
        kind = items[0]["node_type"]
        ax.scatter([node["position"][0] for node in items],
                   [node["position"][1] for node in items],
                   s=30 if kind != "T" else 42,
                   color=palette(index), marker=KINDS[kind][1],
                   edgecolors="white", linewidths=.5,
                   label=f"{group} ({len(items)})")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / relative distance")
    ax.set_ylabel("y / relative distance")
    ax.set_title("Fig. 1  Spatial deployment of the SDIT case network")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
              fontsize=7, title="Equipment groups")
    _save(fig, out, "fig01_spatial_deployment", "节点空间部署及角色分组", manifest)

    fig, ax = plt.subplots(figsize=(8, 6.4), layout="constrained")
    _network_axes(ax, snapshot, edges=True,
                  highlight=list(snapshot["X0"].values()))
    ax.set_title("Fig. 2  Initial directed topology and active combat loops")
    node_legend = ax.get_legend()
    if node_legend is not None:
        ax.add_artist(node_legend)
    relation_handles = [Line2D([0], [0], color=color, lw=1.2, label=kind)
                        for kind, color in RELATION_COLORS.items()]
    relation_handles.append(Line2D([0], [0], color="#D55E00", lw=2,
                                   label="Active loops"))
    ax.legend(handles=relation_handles, loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, fontsize=8, title="Edge relations")
    _save(fig, out, "fig02_sdit_topology", "初始有向拓扑与作战循环", manifest)


def _figure_candidates(rows: list[dict], out: Path, manifest: list[dict], seed: int) -> None:
    selected = [row for row in rows if row["seed"] == str(seed)
                and row["phase"] == "main"]
    if not selected:
        return
    targets = sorted({row["target_id"] for row in selected})
    types = [f"CL{i}" for i in range(1, 8)]
    lookup = {(row["target_id"], row["loop_type"]): int(row["candidate_count"])
              for row in selected}
    matrix = [[lookup.get((tid, kind), 0) for kind in types] for tid in targets]
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    image = ax.imshow([[log1p(value) for value in row] for row in matrix],
                      aspect="auto", cmap="viridis")
    ax.set_xticks(range(7), types)
    ax.set_yticks(range(len(targets)), targets)
    ax.set_xlabel("Combat-loop template")
    ax.set_ylabel("Target")
    ax.set_title("Fig. 3  Candidate-loop counts by target and template")
    fig.colorbar(image, ax=ax, label="ln(1 + count)")
    _save(fig, out, "fig03_candidate_heatmap", "目标—候选循环数量热力图", manifest)

    totals = [sum(lookup.get((tid, kind), 0) for tid in targets) for kind in types]
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    bars = ax.bar(types, totals, color="#4477AA")
    ax.bar_label(bars, labels=[f"{value:,}" for value in totals], padding=2,
                 fontsize=8, rotation=35)
    ax.set_yscale("log")
    ax.set_ylim(top=max(totals) * 2.5)
    ax.set_ylabel("Number of candidate loops (log scale)")
    ax.set_title("Fig. 4  Candidate loops across seven templates")
    _save(fig, out, "fig04_loop_types", "七类候选循环数量", manifest)


def _figure_damage(rows: list[dict], out: Path, manifest: list[dict]) -> None:
    for prefix, levels, number, caption in (
        ("A", ("A10", "A20", "A30"), 5, "资源故障强度与任务效能"),
        ("C", ("C05", "C10", "C15"), 6, "信息边故障强度与任务效能")):
        data = [row for row in rows if row["phase"] == "main"]
        if not all(any(row["scenario"] == level for row in data) for level in levels):
            continue
        values = [[_number(row, "Pd_over_P0") for row in data
                   if row["scenario"] == level] for level in levels]
        values = [[x for x in group if x is not None] for group in values]
        points = [_mean_ci(group) for group in values]
        fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
        ax.errorbar([int(level[1:]) for level in levels],
                    [pair[0] for pair in points], yerr=[pair[1] for pair in points],
                    color="#4477AA", marker="o", capsize=4, lw=1.8)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Fault fraction / %")
        ax.set_ylabel("Disturbed-to-initial effectiveness $P_d/P_0$")
        ax.set_title(f"Fig. {number}  {caption}")
        ax.grid(axis="y", color="#E5E5E5", lw=.5)
        _save(fig, out, f"fig{number:02d}_{prefix.lower()}_damage", caption, manifest)


def _figure_topology_comparison(snapshot: dict, run_snapshots: dict,
                                out: Path, manifest: list[dict], seed: int) -> None:
    runs = {key: value for key, value in run_snapshots.items()
            if key.startswith(f"main:{seed}:B:")}
    if not runs:
        return
    selected = {name: next((value for key, value in sorted(runs.items())
                            if f":{name}:" in key), None)
                for name in ("RA", "Greedy", "GA", "ACO")}
    damaged = next(iter(runs.values()))
    failed = {fault["object_id"] for fault in damaged["faults"]
              if fault["fault_type"] == "NODE_FAILURE"}
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.2), layout="constrained")
    for ax, name in zip(axes, ("Damaged", "RA", "Greedy", "GA", "ACO")):
        item = selected.get(name)
        highlight = (list(item["final_X"].values()) if item else
                     list(snapshot["X0"].values()))
        _network_axes(ax, snapshot, edges=True, highlight=highlight,
                      faults=failed, legend=False)
        ax.set_title(name)
        ax.tick_params(labelsize=7)
    handles = [Line2D([0], [0], color=value[0], marker=value[1], linestyle="",
                      label=kind) for kind, value in KINDS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    _save(fig, out, "fig07_topology_comparison", "受损网络与四种方案拓扑对比", manifest)


def _sample_step(points: list[tuple[float, float]],
                 times: list[float], origin: float = 1.0) -> list[float]:
    """同一时刻的多个故障保持导出顺序，以最后一个故障后的状态为准。"""
    ordered = sorted(points, key=lambda item: item[0])
    xs, ys = zip(*ordered)
    return [ys[max(0, bisect_right(xs, origin + time) - 1)] for time in times]


def _figure_recovery(rows: list[dict], summary: list[dict], out: Path,
                     manifest: list[dict], horizon: float) -> None:
    trajectories = defaultdict(list)
    for row in rows:
        if row["phase"] == "main":
            trajectories[row["run_id"]].append((float(row["time"]), float(row["P"])))
    descriptors = {row["run_id"]: row for row in summary if row["phase"] == "main"}
    if not trajectories:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    times = [i * .5 for i in range(int(horizon * 2) + 1)]
    for ax, scenario in zip(axes.flat, ("A20", "B", "C10", "D")):
        for algorithm in COLORS:
            per_seed = defaultdict(list)
            for run_id, points in trajectories.items():
                desc = descriptors.get(run_id)
                if not desc or desc["scenario"] != scenario or desc["algorithm"] != algorithm:
                    continue
                values = _sample_step(points, times)
                per_seed[desc["seed"]].append(values)
            if not per_seed:
                continue
            network_curves = [[mean(v[i] for v in repeats) for i in range(len(times))]
                              for repeats in per_seed.values()]
            center = [mean(curve[i] for curve in network_curves)
                      for i in range(len(times))]
            radius = [_mean_ci([curve[i] for curve in network_curves])[1]
                      for i in range(len(times))]
            ax.step(times, center, where="post", color=COLORS[algorithm],
                    lw=1.35, label=algorithm)
            ax.fill_between(times, [a - b for a, b in zip(center, radius)],
                            [a + b for a, b in zip(center, radius)],
                            step="post", color=COLORS[algorithm], alpha=.12)
        ax.set_title(scenario)
        ax.set_xlabel("Time since disturbance")
        ax.set_ylabel("Network effectiveness $P(t)$")
        ax.grid(axis="y", color="#E5E5E5", lw=.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .93))
    _save(fig, out, "fig08_recovery_curves", "四类故障的阶梯恢复曲线与95%区间", manifest)


def _figure_algorithms(rows: list[dict], convergence: list[dict], out: Path,
                       manifest: list[dict]) -> None:
    observed = [row for row in rows if row["phase"] == "main"
                and row["algorithm"] in COLORS]
    if not observed:
        return
    methods = ("RA", "Greedy", "GA", "ACO")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    for ax, field in zip(axes.flat, ("Er", "Et", "Cr", "Q")):
        eligible = (observed if field == "Cr" else
                    [row for row in observed if row["status"] in
                     ("VALID", "NO_RECOVERY", "WINDOW_LIMITED")])
        values = []
        for method in methods:
            by_network = defaultdict(list)
            for row in eligible:
                number = _number(row, field)
                if row["algorithm"] == method and number is not None:
                    by_network[row["seed"], row["scenario"]].append(number)
            values.append([mean(group) for group in by_network.values()])
        present = [(method, sample) for method, sample in zip(methods, values)
                   if sample]
        if present and all(len(sample) == 1 for _, sample in present):
            # 单网络试跑只给出观测点，不能画成暗示分布的箱线图。
            ax.scatter([method for method, _ in present],
                       [sample[0] for _, sample in present],
                       color=[COLORS[method] for method, _ in present], s=42)
            ax.text(.98, .98, "n=1 per condition; exploratory",
                    ha="right", va="top", transform=ax.transAxes, fontsize=8)
        elif present:
            labels, samples = zip(*present)
            box = ax.boxplot(samples, tick_labels=labels, patch_artist=True,
                             showfliers=False)
            for patch, method in zip(box["boxes"], labels):
                patch.set_facecolor(COLORS[method])
                patch.set_alpha(.7)
        else:
            ax.text(.5, .5, "No eligible samples", ha="center", va="center",
                    transform=ax.transAxes)
        ax.set_title(field)
        ax.grid(axis="y", color="#E5E5E5", lw=.5)
    _save(fig, out, "fig09_metrics_boxplots", "四算法有效性、时效性、成本与综合分箱线图", manifest)

    curves = defaultdict(list)
    for row in convergence:
        if row["algorithm"] in methods:
            curves[row["algorithm"], row["run_id"]].append(
                (int(row["evaluations"]), float(row["best_P"])))
    if curves:
        fig, ax = plt.subplots(figsize=(7, 4.7), layout="constrained")
        for method in methods:
            series = [sorted(points) for (name, _), points in curves.items()
                      if name == method]
            if not series:
                continue
            maximum = max(points[-1][0] for points in series)
            grid = list(range(1, maximum + 1, max(1, maximum // 100)))
            centers = []
            for x in grid:
                vals = [points[max(0, bisect_right([p[0] for p in points], x) - 1)][1]
                        for points in series]
                centers.append(mean(vals))
            ax.step(grid, centers, where="post", color=COLORS[method], label=method)
        ax.set_xlabel("Objective-function evaluations")
        ax.set_ylabel("Best network effectiveness $P$")
        ax.set_title("Fig. 10  Search convergence under a common evaluation budget")
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#E5E5E5", lw=.5)
        _save(fig, out, "fig10_convergence", "同评价预算的目标效能收敛曲线", manifest)

    components = ("C_activation", "C_assignment", "C_link")
    if any(_number(row, "Cr") is not None for row in observed):
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        bottom = [0.0] * len(methods)
        for field, color in zip(components, ("#4477AA", "#EE6677", "#228833")):
            heights = [mean([_number(row, field) or 0 for row in observed
                             if row["algorithm"] == method] or [0]) for method in methods]
            ax.bar(methods, heights, bottom=bottom, label=field, color=color)
            bottom = [a + b for a, b in zip(bottom, heights)]
        ax.set_ylabel("Configuration cost")
        ax.set_title("Fig. 11  Components of active reconstruction cost")
        ax.legend(frameon=False, fontsize=8)
        _save(fig, out, "fig11_cost_components", "三类主动配置成本构成", manifest)


def _figure_scale_capacity(rows: list[dict], out: Path,
                           manifest: list[dict]) -> None:
    methods = ("RA", "Greedy", "GA", "ACO")
    for field, number, caption in (("Tcpu", 12, "网络规模与算法运行时间"),
                                   ("Q", 13, "网络规模与综合评价值")):
        fig, ax = plt.subplots(figsize=(7, 4.7), layout="constrained")
        plotted = False
        for method in methods:
            xs, ys, es = [], [], []
            for size in (68, 136, 204):
                by_network = defaultdict(list)
                for row in rows:
                    value = _number(row, field)
                    if (row["phase"] == f"scale_{size}"
                            and row["algorithm"] == method and value is not None):
                        by_network[row["seed"]].append(value)
                selected = [mean(group) for group in by_network.values()]
                if selected:
                    center, error = _mean_ci(selected)
                    xs.append(size)
                    ys.append(center)
                    es.append(error)
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=COLORS[method], marker="o",
                            capsize=3, label=method)
                plotted = True
        if plotted:
            ax.set_xticks((68, 136, 204))
            ax.set_xlabel("Network nodes")
            ax.set_ylabel("CPU time / s" if field == "Tcpu" else "Composite score $Q$")
            ax.set_title(f"Fig. {number}  {caption}")
            ax.legend(frameon=False)
            ax.grid(axis="y", color="#E5E5E5", lw=.5)
            _save(fig, out, f"fig{number:02d}_scale_{field.lower()}", caption, manifest)
        else:
            plt.close(fig)
    capacity_all = [row for row in rows if row["phase"].startswith("capacity_")
                    and row["algorithm"] in methods]
    if capacity_all:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), layout="constrained")
        for ax, field in zip(axes, ("Er", "Cr", "Q")):
            capacity = (capacity_all if field == "Cr" else
                        [row for row in capacity_all if row["status"] in
                         ("VALID", "NO_RECOVERY", "WINDOW_LIMITED")])
            paired_values = {method: {} for method in methods}
            for method in methods:
                by_group = {}
                for group in ("base", "higher"):
                    by_seed = defaultdict(list)
                    for row in capacity:
                        value = _number(row, field)
                        if (row["phase"] == f"capacity_{group}"
                                and row["algorithm"] == method and value is not None):
                            by_seed[row["seed"]].append(value)
                    by_group[group] = {seed: mean(values)
                                       for seed, values in by_seed.items()}
                common = set(by_group["base"]) & set(by_group["higher"])
                for group in ("base", "higher"):
                    paired_values[method][group] = [by_group[group][seed]
                                                    for seed in sorted(common)]
            has_paired = any(paired_values[method]["base"] for method in methods)
            for j, group in enumerate(("base", "higher")):
                x = [i + (-.18 if j == 0 else .18) for i in range(4)]
                labeled = False
                for position, method in zip(x, methods):
                    sample = paired_values[method][group]
                    if sample:
                        center, sd, low, high = _ci95(sample)
                        ax.bar(position, center, width=.34,
                               yerr=high - center, capsize=2,
                               label=group if not labeled else None,
                               color="#4477AA" if j == 0 else "#EE6677")
                        ax.annotate(f"n={len(sample)}\nsd={sd:.3g}",
                                    (position, center), xytext=(0, 4),
                                    textcoords="offset points", fontsize=5,
                                    ha="center", rotation=90)
                        labeled = True
            if not has_paired:
                ax.text(.5, .5, "No eligible paired samples",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_ylim(0, 1)
            ax.set_xticks(range(4), methods, rotation=25)
            ax.set_title(field)
            ax.grid(axis="y", color="#E5E5E5", lw=.5)
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False)
                break
        _save(fig, out, "fig14_capacity_sensitivity", "资源并发容量对有效性、成本与综合评分的影响", manifest)


def _figure_condition_comparisons(rows: list[dict], out: Path,
                                  manifest: list[dict]) -> None:
    """以独立网络种子为统计单位绘制场景均值和配对容量差值。"""
    methods = ("M0", "RA", "Greedy", "GA", "ACO")
    scenarios = ("A10", "A20", "A30", "B", "C05", "C10", "C15", "D")
    if any(row["phase"] == "main" for row in rows):
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True,
                                 layout="constrained")
        for ax, field in zip(axes, ("Q", "Er", "Cr")):
            for index, method in enumerate(methods):
                xs, ys, errors = [], [], []
                for position, scenario in enumerate(scenarios):
                    by_seed = defaultdict(list)
                    for row in rows:
                        value = _number(row, field)
                        if (row["phase"] == "main" and row["scenario"] == scenario
                                and row["algorithm"] == method and value is not None):
                            by_seed[row["seed"]].append(value)
                    sample = [mean(group) for group in by_seed.values()]
                    if sample:
                        center, _, low, high = _ci95(sample)
                        x = position + (index - 2) * .12
                        xs.append(x)
                        ys.append(center)
                        errors.append(high - center)
                        ax.annotate(f"n={len(sample)}", (x, center), xytext=(0, 5),
                                    textcoords="offset points", fontsize=5,
                                    ha="center", rotation=90)
                if xs:
                    ax.errorbar(xs, ys, yerr=errors, color=COLORS[method],
                                marker="o", ms=3, capsize=2, label=method)
            ax.set_ylabel(field)
            ax.grid(axis="y", color="#E5E5E5", lw=.5)
        axes[-1].set_xticks(range(len(scenarios)), scenarios)
        axes[0].legend(ncol=5, frameon=False)
        _save(fig, out, "fig15_scenario_condition_comparison",
              "场景条件下 Q、Er 与 Cr 的独立网络均值及95%区间", manifest)

    capacity = [row for row in rows if row["phase"] in
                ("capacity_base", "capacity_higher")]
    if not capacity:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    plotted = False
    for ax, field in zip(axes, ("Q", "Er", "Cr")):
        for index, method in enumerate(methods):
            by_phase = {}
            for phase in ("capacity_base", "capacity_higher"):
                by_seed = defaultdict(list)
                for row in capacity:
                    value = _number(row, field)
                    if (row["phase"] == phase and row["algorithm"] == method
                            and value is not None):
                        by_seed[row["seed"]].append(value)
                by_phase[phase] = {seed: mean(group)
                                   for seed, group in by_seed.items()}
            common = sorted(set(by_phase["capacity_base"]) &
                            set(by_phase["capacity_higher"]))
            if not common:
                continue
            differences = [by_phase["capacity_higher"][seed] -
                           by_phase["capacity_base"][seed] for seed in common]
            center, sd, low, high = _ci95(differences)
            ax.errorbar(index, center, yerr=high - center,
                        color=COLORS[method], marker="o", capsize=3)
            ax.annotate(f"n={len(common)}; sd={sd:.3g}", (index, center),
                        xytext=(0, 7), textcoords="offset points", fontsize=6,
                        rotation=90, ha="center")
            plotted = True
        ax.axhline(0, color="#999999", lw=.8)
        ax.set_xticks(range(len(methods)), methods, rotation=30)
        ax.set_ylabel(f"Δ {field} (higher − base)")
        ax.grid(axis="y", color="#E5E5E5", lw=.5)
    if plotted:
        _save(fig, out, "fig16_capacity_paired_differences",
              "同种子容量提升的 Q、Er 与 Cr 配对差值及95%区间", manifest)
    else:
        plt.close(fig)


def plot_all(data_dir: Path, *, svg: bool = False) -> list[dict]:
    global _EXPORT_SVG
    _style()
    out = data_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    network_snapshots = read_snapshot_archive(data_dir)
    if network_snapshots is None:
        raise FileNotFoundError(f"missing network snapshots in {data_dir}")
    params = json.loads((data_dir / "parameters.json").read_text(encoding="utf-8"))
    network_items = network_snapshots["networks"]
    primary = sorted(key for key in network_items if key.isdecimal())
    if network_items and not primary:
        raise ValueError(f"no primary network seed in {data_dir}; "
                         f"available keys: {sorted(network_items)}")
    _EXPORT_SVG = svg
    if network_items:
        seed = int(primary[0])
        snapshot = network_items[str(seed)]
        _figure_network(snapshot, out, manifest)
        _figure_candidates(_read(data_dir / "candidate_loop_stats.csv"),
                           out, manifest, seed)
        _figure_topology_comparison(snapshot, network_snapshots["runs"],
                                    out, manifest, seed)
    _figure_damage(_read(data_dir / "scenario_summary.csv"), out, manifest)
    algorithms = _read(data_dir / "algorithm_summary.csv")
    _figure_recovery(_read(data_dir / "recovery_timeline.csv"), algorithms,
                     out, manifest, float(params["horizon"]))
    _figure_algorithms(algorithms, _read(data_dir / "convergence.csv"),
                       out, manifest)
    _figure_scale_capacity(algorithms, out, manifest)
    _figure_condition_comparisons(algorithms, out, manifest)
    for entry in manifest:
        entry["dataset_status"] = params.get("dataset_status", "UNSPECIFIED")
        entry["network_count"] = len(network_items)
    (out / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _EXPORT_SVG = True
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--svg", action="store_true", help="also export vector SVG")
    args = parser.parse_args()
    figures = plot_all(args.data_dir, svg=args.svg)
    print(f"Generated {len(figures)} figures in {args.data_dir / 'figures'}")


if __name__ == "__main__":
    main()
