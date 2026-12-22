"""固定 32 节点实验的六张 300 DPI 结果图。"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .environment import load_evaluation_config
from .reconstruction.strategies import NAMES


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_batch(directory: Path, *, svg: bool = False) -> tuple[Path, ...]:
    """图表仅读取已导出的 CSV；默认不额外写矢量副本。"""
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    tables = directory / "tables"
    dimensions_spec = load_evaluation_config(directory / "evaluation_config_snapshot.json")["dimensions"]
    saved = []
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name: str) -> None:
        path = output / f"{name}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        if svg:
            fig.savefig(output / f"{name}.svg", bbox_inches="tight")
        saved.append(path)
        plt.close(fig)

    info = _read(tables / "sample_info.csv")
    labels = {row["sample_id"]: row for row in info}
    timeline = _read(tables / "recovery_timeline.csv")
    chosen = next((row for row in info if row["scenario"] == "D_FAILURE"), info[0])
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in NAMES:
        key = f"{chosen['seed']}:{chosen['scenario']}:{name}"
        points = [row for row in timeline if row["sample_id"] == key]
        if points:
            ax.step([float(row["time_s"]) for row in points],
                    [float(row["P"]) for row in points], where="post", label=name)
    ax.set(xlabel="Time (s)", ylabel="Network effectiveness P(t)",
           title=f"Seed {chosen['seed']}, {chosen['scenario']}")
    ax.legend(ncol=3, fontsize=7, frameon=False)
    save(fig, "fig01_recovery_curve")

    dimensions = _read(tables / "dimension_scores.csv")
    by_name = defaultdict(list)
    for row in dimensions:
        by_name[labels[row["sample_id"]]["strategy"]].append(row)
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(dimensions_spec)
    for index, strategy in enumerate(NAMES):
        sample = by_name[strategy]
        if sample and strategy != "M0":
            groups = [[float(row[name]) for row in sample] for name in names]
            ax.errorbar(names, [mean(group) for group in groups],
                        yerr=[stdev(group) if len(group)>1 else 0 for group in groups],
                        marker="o", capsize=2, label=f"{strategy} (n={len(sample)})")
    ax.set(ylabel="Dimension score", ylim=(0, 1))
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig02_dimension_scores")

    scores = _read(tables / "evaluation_result.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    score_by_strategy = defaultdict(list)
    for row in scores:
        score_by_strategy[labels[row["sample_id"]]["strategy"]].append(float(row["Q_star"]))
    ax.bar(NAMES, [mean(score_by_strategy[name]) for name in NAMES],
           yerr=[stdev(score_by_strategy[name]) if len(score_by_strategy[name])>1
                 else 0 for name in NAMES], capsize=3)
    ax.set(ylabel="Gated comprehensive score Q*", ylim=(0, 1))
    save(fig, "fig03_comprehensive_score")

    normalized = _read(tables / "indicator_normalized.csv")
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), layout="constrained")
    for ax, (dimension, indicators) in zip(axes, dimensions_spec.items()):
        for strategy in NAMES:
            if strategy == "M0":
                continue  # 基准不参与重构评分；原始 P(t) 仍在图 1 展示。
            sample = [row for row in normalized
                      if labels[row["sample_id"]]["strategy"] == strategy]
            values = [mean(float(row[indicator]) for row in sample
                           if row[indicator] != "") if any(row[indicator] != ""
                                                          for row in sample) else float("nan")
                      for indicator in indicators]
            dispersion = [stdev([float(row[indicator]) for row in sample
                                 if row[indicator] != ""])
                          if sum(row[indicator] != "" for row in sample)>1 else 0
                          for indicator in indicators]
            ax.errorbar(indicators, values, yerr=dispersion, marker="o",
                        capsize=2, label=strategy)
        ax.set(ylabel=dimension, ylim=(0, 1))
    axes[0].legend(ncol=5, fontsize=7, frameon=False)
    save(fig, "fig04_indicator_comparison")

    costs = _read(tables / "cost_log.csv")
    cost_lookup = defaultdict(list)
    for row in costs:
        cost_lookup[labels[row["sample_id"]]["strategy"], row["cost_type"]].append(
            float(row["amount"]))
    fig, ax = plt.subplots(figsize=(8, 4))
    base = [0.0] * len(NAMES)
    for kind in ("C_act", "C_bind", "C_link"):
        heights = [mean(cost_lookup[name, kind]) for name in NAMES]
        spread = [stdev(cost_lookup[name, kind]) if len(cost_lookup[name, kind])>1
                  else 0 for name in NAMES]
        ax.bar(NAMES, heights, bottom=base, yerr=spread, capsize=2, label=kind)
        base = [a + b for a, b in zip(base, heights)]
    ax.set(ylabel="Mean active configuration cost")
    ax.legend(frameon=False)
    save(fig, "fig05_cost_composition")

    loads = _read(tables / "resource_load.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    positions, data = [], []
    for index, strategy in enumerate(NAMES):
        for offset, kind in enumerate("SDI"):
            sample = [float(row["utilization"]) for row in loads
                      if row["kind"] == kind and row["available"].lower() == "true"
                      and labels[row["sample_id"]]["strategy"] == strategy]
            positions.append(index*4+offset)
            data.append(sample)
    ax.boxplot(data, positions=positions, widths=.6, showfliers=False)
    ax.set(xticks=[index*4+1 for index in range(len(NAMES))],
           xticklabels=NAMES, ylabel="Resource utilization",
           xlabel="Strategy (S, D, I from left to right)")
    save(fig, "fig06_resource_load")
    return tuple(saved)
