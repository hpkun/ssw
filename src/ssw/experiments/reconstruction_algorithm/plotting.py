"""Rebuild paper-style figures using only exported experiment files."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_patching(output: Path) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    runs = _rows(output / "run_summary.csv")
    convergence = _rows(output / "convergence.csv")
    fronts = json.loads((output / "pareto_fronts.json").read_text(encoding="utf-8"))
    case = json.loads((output / "case.json").read_text(encoding="utf-8"))
    scenario = json.loads((output / "scenario.json").read_text(encoding="utf-8"))
    representatives = json.loads((output / "representative_solutions.json").read_text(
        encoding="utf-8")) if (output / "representative_solutions.json").exists() else {}
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    manifest = {}

    def save(fig, name: str) -> None:
        png = figures / f"{name}.png"
        svg = figures / f"{name}.svg"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        fig.savefig(svg, bbox_inches="tight")
        plt.close(fig)
        manifest[name] = str(png.relative_to(output))

    for metric, name in (("HV", "fig01_hv_convergence"),
                         ("IGD", "fig02_igd_convergence")):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        grouped = defaultdict(list)
        for row in convergence:
            if row["algorithm"] in ("G", "P", "TM", "A2", "A3"):
                grouped[(row["algorithm"], int(row["generation"]))].append(
                    float(row[metric]))
        for algorithm in ("G", "P", "TM", "A2", "A3"):
            points = sorted((generation, mean(values))
                            for (label, generation), values in grouped.items()
                            if label == algorithm)
            if points:
                ax.plot([x for x, _ in points], [y for _, y in points],
                        label=algorithm)
        ax.set(xlabel="Generation", ylabel=metric,
               title=f"{metric} convergence with a common empirical front")
        ax.grid(alpha=.25)
        ax.legend()
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = [label for label in ("G", "P", "TM", "A2", "A3")
              if any(row["algorithm"] == label for row in runs)]
    for ax, metric in zip(axes, ("HV", "IGD")):
        values = [[float(row[metric]) for row in runs if row["algorithm"] == label]
                  for label in labels]
        ax.boxplot(values, tick_labels=labels)
        ax.set(ylabel=metric, title=f"Final {metric}")
        ax.grid(axis="y", alpha=.25)
    save(fig, "fig03_final_front_quality")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    radius_labels = (("TM_R1", 1), ("TM", 2), ("TM_R3", 3), ("TM_R4", 4))
    for ax, metric in zip(axes, ("TRR", "ARC", "ATD")):
        points = [(radius, mean(float(row[metric]) for row in runs
                                if row["algorithm"] == label))
                  for label, radius in radius_labels
                  if any(row["algorithm"] == label for row in runs)]
        if points:
            ax.plot([x for x, _ in points], [y for _, y in points], marker="o")
        ax.set(xlabel="Repair radius R", ylabel=metric, title=metric)
        ax.grid(alpha=.25)
    save(fig, "fig04_radius_sensitivity")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    tm = [row for row in fronts.values() if row["algorithm"] == "TM"]
    if tm:
        first = min(tm, key=lambda row: row["repeat"])
        solutions = first["solutions"]
        scatter = ax.scatter([item["RC"] for item in solutions],
                             [item["TD"] for item in solutions],
                             c=[item["TR"] for item in solutions],
                             cmap="viridis", s=45)
        fig.colorbar(scatter, ax=ax, label="Recovered task priority")
    ax.set(xlabel="Resource cost RC", ylabel="Path delay TD",
           title="Approximate TM Pareto solutions")
    ax.grid(alpha=.25)
    save(fig, "fig05_pareto_solutions")

    if representatives:
        selected = representatives["lowest_cost"]
        nodes = {node["node_id"]: node for node in case["nodes"]}
        edges = {edge["edge_id"]: edge for edge in case["allowed_edges"]}
        used = set(selected["used_nodes"]) | set(scenario["failed_nodes"])
        used.update(tid for tid in scenario["affected"])
        fig, ax = plt.subplots(figsize=(8, 6))
        for eid in selected["used_edges"]:
            edge = edges[eid]
            source, target = nodes[edge["source"]], nodes[edge["target"]]
            ax.plot((source["position"][0], target["position"][0]),
                    (source["position"][1], target["position"][1]),
                    color="#8aa4b8", linewidth=.9, zorder=1)
        colors = {"S": "#2b8cbe", "D": "#8856a7", "I": "#e6550d", "T": "#31a354"}
        for nid in sorted(used):
            node = nodes[nid]
            x, y = node["position"]
            failed = nid in scenario["failed_nodes"]
            ax.scatter(x, y, c="red" if failed else colors[node["node_type"]],
                       marker="x" if failed else "o", s=55, zorder=2)
            ax.text(x + 2, y + 2, nid, fontsize=7)
        ax.set(xlabel="x (relative units)", ylabel="y (relative units)",
               title="Lowest-cost local patch and failed resources")
        ax.set_aspect("equal", adjustable="datalim")
        save(fig, "fig06_local_structure")
    (figures / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
